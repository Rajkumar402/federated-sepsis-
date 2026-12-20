"""Flower NumPyClient implementation for one simulated ICU hospital.

Each hospital trains exclusively on its local partition (`hospital_{id}.npz`)
and returns ONLY updated model weights + aggregate metrics to the server. No
raw patient time series ever leave the client.

Can be used both inside `train_fed.py` (simulation/in-process) and standalone
against `federated/server.py`:
    python -m federated.client --hospital-id 0 --server-address 127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import flwr as fl  # type: ignore

    BaseClient = fl.client.NumPyClient
    HAS_FLWR = True
except ImportError:  # pragma: no cover - fallback when flwr isn't installed yet
    BaseClient = object  # type: ignore
    HAS_FLWR = False

from config import DATA_PROCESSED_DIR, NUM_FEATURES
from federated.utils import (
    evaluate_model,
    get_device,
    get_features_with_optional_obs,
    get_model_parameters,
    load_hospital_split,
    make_criterion,
    make_loader,
    set_model_parameters,
    set_seed,
    train_one_epoch,
)
from kg.build_kg import load_or_build_kg
from models.fusion import build_model
from models.meta_learning import adapt_model_local, fomaml_local_epoch


def apply_dp_update_mechanism(
    global_params: List[np.ndarray],
    local_params: List[np.ndarray],
    max_norm: float,
    noise_multiplier: float,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[np.ndarray], float]:
    """Clip client weight update delta to L2 `max_norm` and add Gaussian DP noise.

    Returns:
        (noised_local_params, pre_clip_l2_norm)
    """
    deltas = [loc.astype(np.float64) - glb.astype(np.float64) for glb, loc in zip(global_params, local_params)]
    total_norm_sq = sum(float(np.sum(d * d)) for d in deltas)
    total_norm = float(np.sqrt(max(total_norm_sq, 0.0)))
    clip_coef = min(1.0, max_norm / max(total_norm, 1e-12))

    gen = rng if rng is not None else np.random.default_rng()
    sigma = noise_multiplier * max_norm
    out_params: List[np.ndarray] = []
    for glb, d in zip(global_params, deltas):
        clipped = d * clip_coef
        noise = gen.normal(0.0, sigma, size=d.shape) if sigma > 0.0 else 0.0
        out_params.append((glb.astype(np.float64) + clipped + noise).astype(np.float32))
    return out_params, total_norm


def estimate_dp_epsilon(
    noise_multiplier: float,
    num_rounds: int,
    delta: float = 1e-5,
) -> float:
    """Analytical RDP-to-(eps, delta)-DP bound for full-participation Gaussian mechanism."""
    if noise_multiplier <= 0.0 or num_rounds <= 0:
        return float("inf")
    best_eps = float("inf")
    log_inv_delta = float(np.log(1.0 / delta))
    for alpha in (1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0, 64.0):
        rdp = num_rounds * alpha / (2.0 * noise_multiplier * noise_multiplier)
        eps = rdp + log_inv_delta / (alpha - 1.0)
        if eps < best_eps:
            best_eps = float(eps)
    return best_eps


class SepsisHospitalClient(BaseClient):  # type: ignore[misc]
    """Federated hospital client supporting FedAvg, FedProx, FOMAML, and client DP."""

    def __init__(
        self,
        hospital_id: int,
        data: Dict[str, np.ndarray],
        model_kwargs: Dict,
        use_kg: bool = True,
        kg_data: Optional[Dict[str, object]] = None,
        batch_size: int = 128,
        local_epochs: int = 2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        pos_weight_mode: str = "none",
        use_obs_mask: bool = True,
        use_delta_t: bool = False,
        fedprox_mu: float = 0.0,
        dp_noise_mult: float = 0.0,
        dp_max_grad_norm: float = 1.0,
        use_maml: bool = False,
        maml_inner_lr: float = 1e-2,
        maml_inner_steps: int = 1,
        maml_eval_steps: int = 3,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.hospital_id = hospital_id
        self.device = device
        self.local_epochs = local_epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.fedprox_mu = fedprox_mu
        self.dp_noise_mult = dp_noise_mult
        self.dp_max_grad_norm = dp_max_grad_norm
        self.use_maml = use_maml
        self.maml_inner_lr = maml_inner_lr
        self.maml_inner_steps = maml_inner_steps
        self.maml_eval_steps = maml_eval_steps

        X_tr = get_features_with_optional_obs(
            data, "train", use_obs_mask=use_obs_mask, use_delta_t=use_delta_t
        )
        X_va = get_features_with_optional_obs(
            data, "val", use_obs_mask=use_obs_mask, use_delta_t=use_delta_t
        )
        X_te = get_features_with_optional_obs(
            data, "test", use_obs_mask=use_obs_mask, use_delta_t=use_delta_t
        )

        self.train_loader = make_loader(
            X_tr, data["mask_train"], data["y_train"],
            batch_size=batch_size, shuffle=True,
        )
        self.val_loader = make_loader(
            X_va, data["mask_val"], data["y_val"],
            batch_size=batch_size, shuffle=False,
        )
        self.test_loader = make_loader(
            X_te, data["mask_test"], data["y_test"],
            batch_size=batch_size, shuffle=False,
        )
        self.n_train = int(len(data["y_train"]))
        self.n_val = int(len(data["y_val"]))

        self.criterion = make_criterion(
            data["y_train"], pos_weight_mode=pos_weight_mode, device=device
        )
        self.model = build_model(use_kg=use_kg, kg_data=kg_data, **model_kwargs).to(device)

    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        return get_model_parameters(self.model)

    def fit(
        self,
        parameters: List[np.ndarray],
        config: Dict,
    ) -> Tuple[List[np.ndarray], int, Dict[str, float]]:
        set_model_parameters(self.model, parameters)
        epochs = int(config.get("local_epochs", self.local_epochs))
        lr = float(config.get("lr", self.lr))
        mu = float(config.get("fedprox_mu", self.fedprox_mu))
        global_ref = (
            [p.detach().clone() for p in self.model.parameters()]
            if (mu > 0.0 and not self.use_maml)
            else None
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=self.weight_decay
        )
        losses = []
        for _ in range(epochs):
            if self.use_maml:
                loss = fomaml_local_epoch(
                    model=self.model,
                    loader=self.train_loader,
                    criterion=self.criterion,
                    outer_optimizer=optimizer,
                    inner_lr=self.maml_inner_lr,
                    inner_steps=self.maml_inner_steps,
                    device=self.device,
                )
            else:
                loss = train_one_epoch(
                    model=self.model,
                    loader=self.train_loader,
                    criterion=self.criterion,
                    optimizer=optimizer,
                    device=self.device,
                    global_params_ref=global_ref,
                    fedprox_mu=mu,
                )
            losses.append(loss)

        updated_params = get_model_parameters(self.model)
        dp_mult = float(config.get("dp_noise_mult", self.dp_noise_mult))
        dp_clip = float(config.get("dp_max_grad_norm", self.dp_max_grad_norm))
        update_norm = float("nan")
        if dp_mult > 0.0:
            updated_params, update_norm = apply_dp_update_mechanism(
                global_params=parameters,
                local_params=updated_params,
                max_norm=dp_clip,
                noise_multiplier=dp_mult,
            )

        val_metrics = self._eval_val()
        metrics_out = {
            "hospital_id": float(self.hospital_id),
            "train_loss": float(np.mean(losses)),
            "update_l2_norm": update_norm,
            "val_loss": float(val_metrics["loss"]),
            "val_auroc": float(val_metrics["auroc"]),
            "val_auprc": float(val_metrics["auprc"]),
            "val_brier": float(val_metrics["brier"]),
            "val_ece": float(val_metrics["ece"]),
        }
        return updated_params, self.n_train, metrics_out

    def evaluate(
        self,
        parameters: List[np.ndarray],
        config: Dict,
    ) -> Tuple[float, int, Dict[str, float]]:
        set_model_parameters(self.model, parameters)
        val_metrics = self._eval_val()
        return (
            float(val_metrics["loss"]),
            self.n_val,
            {
                "hospital_id": float(self.hospital_id),
                "val_auroc": float(val_metrics["auroc"]),
                "val_auprc": float(val_metrics["auprc"]),
                "val_brier": float(val_metrics["brier"]),
                "val_ece": float(val_metrics["ece"]),
            },
        )

    def _eval_val(self) -> Dict[str, object]:
        eval_model = self.model
        if self.use_maml and self.maml_eval_steps > 0:
            eval_model = adapt_model_local(
                global_model=self.model,
                support_loader=self.train_loader,
                criterion=self.criterion,
                inner_lr=self.maml_inner_lr,
                inner_steps=self.maml_eval_steps,
                device=self.device,
            )
        return evaluate_model(eval_model, self.val_loader, self.criterion, self.device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start a standalone Flower hospital client.")
    parser.add_argument("--hospital-id", type=int, required=True)
    parser.add_argument("--server-address", type=str, default="127.0.0.1:8080")
    parser.add_argument("--data-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--use-kg", action="store_true", default=False)
    parser.add_argument("--maml", action="store_true", default=False)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--kg-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--pos-weight-mode", choices=("none", "sqrt", "full"), default="none")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    if not HAS_FLWR:
        raise ImportError("Flower (`flwr`) is not installed. Run `pip install flwr`.")
    args = parse_args()
    set_seed(args.seed + args.hospital_id)
    device = get_device(args.device)

    data = load_hospital_split(args.hospital_id, args.data_dir)
    use_obs = "obs_train" in data
    input_dim = NUM_FEATURES * 2 if use_obs else NUM_FEATURES
    kg_data = load_or_build_kg() if args.use_kg else None
    model_kwargs = {
        "input_dim": input_dim,
        "num_clinical_features": NUM_FEATURES,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "transformer_layers": args.transformer_layers,
        "kg_layers": args.kg_layers,
        "dropout": args.dropout,
    }
    if not args.use_kg:
        model_kwargs.pop("kg_layers", None)
        model_kwargs.pop("num_clinical_features", None)

    client = SepsisHospitalClient(
        hospital_id=args.hospital_id,
        data=data,
        model_kwargs=model_kwargs,
        use_kg=args.use_kg,
        kg_data=kg_data,
        batch_size=args.batch_size,
        local_epochs=args.local_epochs,
        lr=args.lr,
        pos_weight_mode=args.pos_weight_mode,
        use_obs_mask=use_obs,
        use_maml=args.maml,
        device=device,
    )
    fl.client.start_client(
        server_address=args.server_address,
        client=client.to_client(),
    )


if __name__ == "__main__":
    main()
