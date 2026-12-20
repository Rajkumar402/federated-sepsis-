"""Centralized baseline trainer (pools all hospital partitions).

Trains either the full Cross-Attention Fusion model (Temporal Transformer + KG)
or the standalone Temporal Transformer baseline (`--no-kg`) on the union of all
hospital training splits, selects the best checkpoint on pooled validation data,
and saves raw + temperature-calibrated test metrics, predictions, and attention
weights for comparison against federated runs.

Example:
    python train_central.py --use-kg --epochs 20 --run-name centralized_kg
    python train_central.py --no-kg --epochs 20 --run-name centralized_no_kg
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from config import DATA_PROCESSED_DIR, KG_NODE_NAMES, NUM_FEATURES, RESULTS_DIR
from federated.utils import (
    combine_meta,
    combine_splits,
    evaluate_model,
    get_device,
    get_features_with_optional_obs,
    load_all_hospitals,
    make_criterion,
    make_loader,
    predict_loader,
    save_run_artifacts,
    set_seed,
    train_one_epoch,
)
from kg.build_kg import build_random_ablation_kg, load_or_build_kg
from models.fusion import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train centralized sepsis prediction baseline.")
    parser.add_argument("--data-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--run-name", type=str, default=None)

    kg_group = parser.add_mutually_exclusive_group()
    kg_group.add_argument("--use-kg", action="store_true", dest="use_kg", default=True)
    kg_group.add_argument("--no-kg", action="store_false", dest="use_kg")

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument(
        "--select-metric",
        choices=("auprc", "auroc"),
        default="auroc",
        help="Validation metric for checkpointing ('auroc' is far less noisy on small minority-class val sets).",
    )
    parser.add_argument("--pos-weight-mode", choices=("none", "sqrt", "full"), default="none")
    parser.add_argument(
        "--obs-mask",
        choices=("auto", "on", "off"),
        default="auto",
        help="Concatenate binary observation masks (80 channels) to capture informative missingness.",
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

    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--kg-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)

    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    run_name = args.run_name or ("centralized_kg" if args.use_kg else "centralized_no_kg")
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
    num_streams = 1 + int(use_obs) + int(use_dt)
    input_dim = NUM_FEATURES * num_streams

    X_train, m_train, y_train = combine_splits(hospitals, "train", use_obs_mask=use_obs, use_delta_t=use_dt)
    X_val, m_val, y_val = combine_splits(hospitals, "val", use_obs_mask=use_obs, use_delta_t=use_dt)
    X_test, m_test, y_test = combine_splits(hospitals, "test", use_obs_mask=use_obs, use_delta_t=use_dt)

    print(
        f"[{run_name}] device={device} | hospitals={len(hospitals)} | "
        f"train={len(y_train)} ({y_train.mean():.2%} pos) | "
        f"val={len(y_val)} | test={len(y_test)} | use_kg={args.use_kg} | "
        f"obs_mask={use_obs} | delta_t={use_dt} (input_dim={input_dim})"
    )

    train_loader = make_loader(X_train, m_train, y_train, batch_size=args.batch_size, shuffle=True)
    val_loader = make_loader(X_val, m_val, y_val, batch_size=args.batch_size, shuffle=False)
    test_loader = make_loader(X_test, m_test, y_test, batch_size=args.batch_size, shuffle=False)

    kg_data = load_or_build_kg() if args.use_kg else None
    if args.use_kg and kg_data is not None and args.kg_ablation == "random":
        kg_data = build_random_ablation_kg(kg_data, seed=args.seed)
    model = build_model(
        use_kg=args.use_kg,
        kg_data=kg_data,
        input_dim=input_dim,
        num_clinical_features=NUM_FEATURES,
        d_model=args.d_model,
        nhead=args.nhead,
        transformer_layers=args.transformer_layers,
        kg_layers=args.kg_layers,
        dropout=args.dropout,
    ).to(device)

    criterion = make_criterion(y_train, pos_weight_mode=args.pos_weight_mode, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    if args.use_kg:
        print(f"KG encoder backend: {model.kg_encoder.backend_name}")  # type: ignore[union-attr]

    best_score = -1.0
    best_state = None
    epochs_no_improve = 0
    history_path = out_dir / "train_history.jsonl"
    history_path.write_text("", encoding="utf-8")

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()
        val_metrics = evaluate_model(model, val_loader, criterion, device)
        score = float(val_metrics[args.select_metric])

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": float(val_metrics["loss"]),
            "val_auroc": float(val_metrics["auroc"]),
            "val_auprc": float(val_metrics["auprc"]),
            "val_brier": float(val_metrics["brier"]),
            "val_ece": float(val_metrics["ece"]),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        marker = ""
        if np.isnan(best_score) or score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            marker = " *"
        else:
            epochs_no_improve += 1

        print(
            f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | "
            f"val_auroc={record['val_auroc']:.4f} | val_auprc={record['val_auprc']:.4f} | "
            f"val_brier={record['val_brier']:.4f} | val_ece={record['val_ece']:.4f}{marker}"
        )
        if epochs_no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch} (no {args.select_metric} gain for {args.patience} epochs).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    if args.use_kg:
        model.kg_encoder.export_node_embeddings(  # type: ignore[union-attr]
            out_dir / "kg_node_embeddings.pt", node_names=KG_NODE_NAMES
        )

    val_logits, val_labels, _ = predict_loader(model, val_loader, device=device)
    test_logits, test_labels, test_attn = predict_loader(
        model, test_loader, device=device, return_attention=args.use_kg
    )

    per_hosp_test: Dict[str, Dict[str, np.ndarray]] = {}
    for h_idx, h_data in enumerate(hospitals):
        h_X_val = get_features_with_optional_obs(h_data, "val", use_obs_mask=use_obs, use_delta_t=use_dt)
        h_val_loader = make_loader(
            h_X_val, h_data["mask_val"], h_data["y_val"],
            batch_size=args.batch_size, shuffle=False,
        )
        h_X_test = get_features_with_optional_obs(h_data, "test", use_obs_mask=use_obs, use_delta_t=use_dt)
        h_loader = make_loader(
            h_X_test, h_data["mask_test"], h_data["y_test"],
            batch_size=args.batch_size, shuffle=False,
        )
        hvl, hvy, _ = predict_loader(model, h_val_loader, device=device)
        hl, hy, _ = predict_loader(model, h_loader, device=device)
        per_hosp_test[f"hospital_{h_idx}"] = {
            "val_logits": hvl,
            "val_y": hvy,
            "logits": hl,
            "y": hy,
        }

    summary = save_run_artifacts(
        output_dir=out_dir,
        run_name=run_name,
        model=model,
        val_logits=val_logits,
        val_labels=val_labels,
        test_logits=test_logits,
        test_labels=test_labels,
        test_attn=test_attn,
        per_hospital_test=per_hosp_test,
        val_pids=combine_meta(hospitals, "val", "pid"),
        val_hours=combine_meta(hospitals, "val", "hour"),
        test_pids=combine_meta(hospitals, "test", "pid"),
        test_hours=combine_meta(hospitals, "test", "hour"),
        config_dict={**vars(args), "data_dir": str(args.data_dir), "results_dir": str(args.results_dir)},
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
