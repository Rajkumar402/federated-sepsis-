"""Federated training runner using Flower FedAvg across simulated ICU hospitals.

Supports three core configurations (plus optional FOMAML meta-learning):
  1. Standard Federated (`fed_standard`): Temporal Transformer only, FedAvg.
  2. Federated + KG (`fed_kg`): Temporal Transformer + Medical KG + Cross-Attention, FedAvg.
  3. Federated + KG + MAML (`fed_kg_maml`): adds optional First-Order MAML local adaptation.

Backends:
  - `inprocess` (default): executes the exact same `SepsisHospitalClient` objects
    and sample-weighted FedAvg aggregation in one process — zero Ray setup issues on
    Windows/CPU, fast, deterministic, and logs both global and per-hospital metrics.
  - `flwr`: executes `flwr.simulation.start_simulation` with `LoggingFedAvg`.

Examples:
    python train_fed.py --mode fed_standard --rounds 10
    python train_fed.py --mode fed_kg --rounds 10
    python train_fed.py --mode fed_kg --maml --rounds 10 --run-name fed_kg_maml
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from config import DATA_PROCESSED_DIR, KG_NODE_NAMES, NUM_FEATURES, RESULTS_DIR
from federated.client import HAS_FLWR, SepsisHospitalClient, estimate_dp_epsilon
from federated.server import LoggingFedAvg, weighted_average_metrics
from federated.utils import (
    combine_meta,
    combine_splits,
    evaluate_model,
    get_device,
    get_model_parameters,
    load_all_hospitals,
    make_criterion,
    make_loader,
    predict_loader,
    save_run_artifacts,
    set_model_parameters,
    set_seed,
)
from kg.build_kg import build_random_ablation_kg, load_or_build_kg
from models.fusion import build_model
from models.meta_learning import adapt_model_local


def fedavg_aggregate(
    client_updates: List[Tuple[List[np.ndarray], int]],
) -> List[np.ndarray]:
    """Exact sample-weighted FedAvg parameter aggregation."""
    total_examples = sum(n for _, n in client_updates)
    num_layers = len(client_updates[0][0])
    aggregated: List[np.ndarray] = []
    for layer_idx in range(num_layers):
        layer_sum = sum(
            params[layer_idx].astype(np.float64) * (n / total_examples)
            for params, n in client_updates
        )
        aggregated.append(layer_sum.astype(np.float32))
    return aggregated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train federated sepsis early-warning model.")
    parser.add_argument("--data-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--mode",
        choices=("fed_standard", "fed_kg", "fed_kg_maml"),
        default="fed_kg",
        help="Preset configuration matching the evaluation comparison table.",
    )
    parser.add_argument("--maml", action="store_true", help="Enable FOMAML local adaptation.")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--backend", choices=("inprocess", "flwr"), default="inprocess")

    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pos-weight-mode", choices=("none", "sqrt", "full"), default="none")
    parser.add_argument(
        "--select-metric",
        choices=("auprc", "auroc"),
        default="auroc",
        help="Validation metric for checkpointing ('auroc' is far less noisy on small minority-class val sets).",
    )
    parser.add_argument(
        "--obs-mask",
        choices=("auto", "on", "off"),
        default="auto",
        help="Concatenate binary observation masks (80 channels) to capture informative missingness.",
    )
    parser.add_argument(
        "--lr-schedule",
        choices=("cosine", "constant"),
        default="cosine",
        help="Cosine-decay client learning rate across federated rounds to reduce late-round overfitting.",
    )
    parser.add_argument(
        "--fedprox-mu",
        type=float,
        default=0.0,
        help="FedProx proximal coefficient mu (e.g. 0.01) to limit client drift under non-IID shifts.",
    )
    parser.add_argument(
        "--delta-t",
        choices=("auto", "on", "off"),
        default="off",
        help="Append causal time-since-last-observation channels (+40 channels).",
    )
    parser.add_argument(
        "--kg-ablation",
        choices=("curated", "random"),
        default="curated",
        help="Use 'random' to test whether clinical KG edges outperform randomized topology.",
    )
    parser.add_argument(
        "--dp-noise-mult",
        type=float,
        default=0.0,
        help="Client-level Gaussian DP noise multiplier sigma (0 disables DP).",
    )
    parser.add_argument(
        "--dp-max-grad-norm",
        type=float,
        default=1.0,
        help="L2 clipping bound C for client weight update deltas when DP is enabled.",
    )

    parser.add_argument("--maml-inner-lr", type=float, default=1e-2)
    parser.add_argument("--maml-inner-steps", type=int, default=1)
    parser.add_argument("--maml-eval-steps", type=int, default=3)

    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--kg-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)

    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _make_model_kwargs(args: argparse.Namespace, use_kg: bool, input_dim: int = NUM_FEATURES) -> Dict:
    kwargs = {
        "input_dim": input_dim,
        "num_clinical_features": NUM_FEATURES,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "transformer_layers": args.transformer_layers,
        "kg_layers": args.kg_layers,
        "dropout": args.dropout,
    }
    if not use_kg:
        kwargs.pop("kg_layers", None)
        kwargs.pop("num_clinical_features", None)
    return kwargs


def _round_lr(base_lr: float, rnd: int, total_rounds: int, schedule: str) -> float:
    if schedule == "constant" or total_rounds <= 1:
        return base_lr
    min_lr = base_lr * 0.15
    progress = (rnd - 1) / max(total_rounds - 1, 1)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _run_inprocess(
    clients: List[SepsisHospitalClient],
    global_model: torch.nn.Module,
    val_loader,
    criterion,
    args: argparse.Namespace,
    log_path: Path,
) -> List[np.ndarray]:
    global_params = get_model_parameters(global_model)
    best_params = [p.copy() for p in global_params]
    best_score = -1.0

    log_path.write_text("", encoding="utf-8")
    for rnd in range(1, args.rounds + 1):
        round_lr = _round_lr(args.lr, rnd, args.rounds, args.lr_schedule)
        fit_updates: List[Tuple[List[np.ndarray], int]] = []
        fit_metrics: List[Tuple[int, Dict[str, float]]] = []
        per_hospital_logs: Dict[str, Dict[str, float]] = {}

        for client in clients:
            updated_params, n_train, m_out = client.fit(
                global_params,
                {
                    "server_round": rnd,
                    "local_epochs": args.local_epochs,
                    "lr": round_lr,
                    "fedprox_mu": args.fedprox_mu,
                    "dp_noise_mult": args.dp_noise_mult,
                    "dp_max_grad_norm": args.dp_max_grad_norm,
                },
            )
            fit_updates.append((updated_params, n_train))
            fit_metrics.append((n_train, m_out))
            per_hospital_logs[f"hospital_{client.hospital_id}"] = m_out

        # Sample-weighted FedAvg aggregation (strictly weights only; no raw data)
        global_params = fedavg_aggregate(fit_updates)
        set_model_parameters(global_model, global_params)

        agg_fit = weighted_average_metrics(fit_metrics)
        global_val = evaluate_model(global_model, val_loader, criterion, clients[0].device)
        score = float(global_val[args.select_metric])

        marker = ""
        if np.isnan(best_score) or score > best_score:
            best_score = score
            best_params = [p.copy() for p in global_params]
            marker = " *"

        eps_spent = (
            estimate_dp_epsilon(args.dp_noise_mult, rnd)
            if args.dp_noise_mult > 0.0
            else float("inf")
        )
        record = {
            "round": rnd,
            "phase": "evaluate",
            "loss": float(global_val["loss"]),
            "metrics": {
                "val_auroc": float(global_val["auroc"]),
                "val_auprc": float(global_val["auprc"]),
                "val_brier": float(global_val["brier"]),
                "val_ece": float(global_val["ece"]),
                "lr": float(round_lr),
                "dp_epsilon": float(eps_spent) if np.isfinite(eps_spent) else None,
                "mean_client_train_loss": float(agg_fit.get("train_loss", float("nan"))),
                "mean_client_val_auprc": float(agg_fit.get("val_auprc", float("nan"))),
            },
            "per_hospital": per_hospital_logs,
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        dp_str = f" | eps={eps_spent:.2f}" if np.isfinite(eps_spent) else ""
        print(
            f"[Round {rnd:02d}/{args.rounds}] "
            f"global_val_auroc={global_val['auroc']:.4f} | "
            f"global_val_auprc={global_val['auprc']:.4f} | "
            f"global_val_brier={global_val['brier']:.4f} | "
            f"client_loss={agg_fit.get('train_loss', float('nan')):.4f}{dp_str}{marker}"
        )

    return best_params


def _run_flower_simulation(
    hospitals: List[Dict[str, np.ndarray]],
    model_kwargs: Dict,
    use_kg: bool,
    use_maml: bool,
    kg_data: Optional[Dict[str, object]],
    args: argparse.Namespace,
    log_path: Path,
    device: torch.device,
) -> List[np.ndarray]:
    if not HAS_FLWR:
        raise ImportError(
            "Flower (`flwr`) is not installed. Use `--backend inprocess` or run `pip install flwr`."
        )
    import flwr as fl  # type: ignore

    def client_fn(cid: str):
        hid = int(cid)
        return SepsisHospitalClient(
            hospital_id=hid,
            data=hospitals[hid],
            model_kwargs=model_kwargs,
            use_kg=use_kg,
            kg_data=kg_data,
            batch_size=args.batch_size,
            local_epochs=args.local_epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            pos_weight_mode=args.pos_weight_mode,
            use_maml=use_maml,
            maml_inner_lr=args.maml_inner_lr,
            maml_inner_steps=args.maml_inner_steps,
            maml_eval_steps=args.maml_eval_steps,
            device=device,
        ).to_client()

    strategy = LoggingFedAvg(
        log_path=log_path,
        local_epochs=args.local_epochs,
        lr=args.lr,
        min_fit_clients=len(hospitals),
        min_evaluate_clients=len(hospitals),
        min_available_clients=len(hospitals),
    )
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=len(hospitals),
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
    )
    if strategy.latest_parameters is None:
        raise RuntimeError("Flower simulation finished without producing aggregated weights.")
    return strategy.latest_parameters


def main() -> None:
    args = parse_args()
    use_kg = args.mode in ("fed_kg", "fed_kg_maml")
    use_maml = args.maml or (args.mode == "fed_kg_maml")
    run_name = args.run_name or (
        "fed_kg_maml" if (use_kg and use_maml) else ("fed_kg" if use_kg else "fed_standard")
    )

    set_seed(args.seed)
    device = get_device(args.device)
    out_dir = args.results_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    hospitals = load_all_hospitals(args.data_dir)
    has_obs = all("obs_train" in h for h in hospitals)
    has_dt = all("dt_train" in h for h in hospitals)
    use_obs = has_obs if args.obs_mask == "auto" else (args.obs_mask == "on")
    use_dt = has_dt if args.delta_t == "auto" else (args.delta_t == "on")
    if use_obs and not has_obs:
        raise ValueError("--obs-mask on requested, but preprocessed .npz files lack obs_train. Re-run data/preprocess.py.")
    if use_dt and not has_dt:
        raise ValueError("--delta-t on requested, but preprocessed .npz files lack dt_train. Re-run data/preprocess.py.")
    input_dim = NUM_FEATURES * (1 + int(use_obs) + int(use_dt))

    kg_data = load_or_build_kg() if use_kg else None
    if use_kg and kg_data is not None and args.kg_ablation == "random":
        kg_data = build_random_ablation_kg(kg_data, seed=args.seed)
    model_kwargs = _make_model_kwargs(args, use_kg=use_kg, input_dim=input_dim)

    print(
        f"[{run_name}] backend={args.backend} | device={device} | hospitals={len(hospitals)} | "
        f"use_kg={use_kg} ({args.kg_ablation}) | maml={use_maml} | "
        f"obs_mask={use_obs} | delta_t={use_dt} (input_dim={input_dim}) | "
        f"fedprox_mu={args.fedprox_mu} | dp_sigma={args.dp_noise_mult} | "
        f"lr_schedule={args.lr_schedule} | rounds={args.rounds} | local_epochs={args.local_epochs}"
    )

    clients = [
        SepsisHospitalClient(
            hospital_id=h_idx,
            data=h_data,
            model_kwargs=model_kwargs,
            use_kg=use_kg,
            kg_data=kg_data,
            batch_size=args.batch_size,
            local_epochs=args.local_epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            pos_weight_mode=args.pos_weight_mode,
            use_obs_mask=use_obs,
            use_delta_t=use_dt,
            fedprox_mu=args.fedprox_mu,
            dp_noise_mult=args.dp_noise_mult,
            dp_max_grad_norm=args.dp_max_grad_norm,
            use_maml=use_maml,
            maml_inner_lr=args.maml_inner_lr,
            maml_inner_steps=args.maml_inner_steps,
            maml_eval_steps=args.maml_eval_steps,
            device=device,
        )
        for h_idx, h_data in enumerate(hospitals)
    ]

    global_model = build_model(use_kg=use_kg, kg_data=kg_data, **model_kwargs).to(device)
    if use_kg:
        print(f"KG encoder backend: {global_model.kg_encoder.backend_name}")  # type: ignore[union-attr]

    X_train_all, _, y_train_all = combine_splits(hospitals, "train", use_obs_mask=use_obs, use_delta_t=use_dt)
    X_val_all, m_val_all, y_val_all = combine_splits(hospitals, "val", use_obs_mask=use_obs, use_delta_t=use_dt)
    val_loader = make_loader(X_val_all, m_val_all, y_val_all, batch_size=args.batch_size, shuffle=False)
    global_criterion = make_criterion(y_train_all, pos_weight_mode=args.pos_weight_mode, device=device)

    log_path = out_dir / "round_metrics.jsonl"
    t0 = time.time()
    if args.backend == "flwr":
        final_params = _run_flower_simulation(
            hospitals, model_kwargs, use_kg, use_maml, kg_data, args, log_path, device
        )
    else:
        final_params = _run_inprocess(
            clients, global_model, val_loader, global_criterion, args, log_path
        )

    set_model_parameters(global_model, final_params)

    if use_kg:
        global_model.kg_encoder.export_node_embeddings(  # type: ignore[union-attr]
            out_dir / "kg_node_embeddings.pt", node_names=KG_NODE_NAMES
        )

    # Evaluate per-hospital (with optional few-step MAML adaptation on local train slice)
    val_logits_list, val_labels_list = [], []
    test_logits_list, test_labels_list, test_attn_list = [], [], []
    per_hosp_test: Dict[str, Dict[str, np.ndarray]] = {}

    for client in clients:
        eval_model = global_model
        if use_maml and args.maml_eval_steps > 0:
            eval_model = adapt_model_local(
                global_model=global_model,
                support_loader=client.train_loader,
                criterion=client.criterion,
                inner_lr=args.maml_inner_lr,
                inner_steps=args.maml_eval_steps,
                device=device,
            )
        vl, vy, _ = predict_loader(eval_model, client.val_loader, device=device)
        tl, ty, ta = predict_loader(
            eval_model, client.test_loader, device=device, return_attention=use_kg
        )
        val_logits_list.append(vl)
        val_labels_list.append(vy)
        test_logits_list.append(tl)
        test_labels_list.append(ty)
        if ta is not None:
            test_attn_list.append(ta)
        per_hosp_test[f"hospital_{client.hospital_id}"] = {
            "val_logits": vl,
            "val_y": vy,
            "logits": tl,
            "y": ty,
        }

    summary = save_run_artifacts(
        output_dir=out_dir,
        run_name=run_name,
        model=global_model,
        val_logits=np.concatenate(val_logits_list, axis=0),
        val_labels=np.concatenate(val_labels_list, axis=0),
        test_logits=np.concatenate(test_logits_list, axis=0),
        test_labels=np.concatenate(test_labels_list, axis=0),
        test_attn=np.concatenate(test_attn_list, axis=0) if test_attn_list else None,
        per_hospital_test=per_hosp_test,
        val_pids=combine_meta(hospitals, "val", "pid"),
        val_hours=combine_meta(hospitals, "val", "hour"),
        test_pids=combine_meta(hospitals, "test", "pid"),
        test_hours=combine_meta(hospitals, "test", "hour"),
        config_dict={
            **vars(args),
            "use_kg": use_kg,
            "use_maml": use_maml,
            "data_dir": str(args.data_dir),
            "results_dir": str(args.results_dir),
        },
    )

    cal = summary["test_calibrated"]
    elapsed = time.time() - t0
    print(
        f"\n[{run_name}] DONE in {elapsed:.1f}s | "
        f"Test AUROC={cal['auroc']:.4f} | AUPRC={cal['auprc']:.4f} | "
        f"Brier={cal['brier']:.4f} | ECE={cal['ece']:.4f} | "
        f"Sens@5%Alert={cal['alert_operating_points']['5%']['sensitivity']:.4f}"
    )
    print(f"Saved artifacts to {out_dir}")


if __name__ == "__main__":
    main()
