"""Shared PyTorch datasets, training/evaluation loops, and FL weight helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from config import DATA_PROCESSED_DIR
from eval.metrics import (
    apply_temperature_scaling,
    compute_all_metrics,
    fit_temperature_scaling,
    sigmoid,
)


class SepsisWindowDataset(Dataset):
    """Dataset of left-padded hourly clinical windows for sepsis prediction."""

    def __init__(self, X: np.ndarray, mask: np.ndarray, y: np.ndarray) -> None:
        self.X = torch.from_numpy(X.astype(np.float32))
        self.mask = torch.from_numpy(mask.astype(bool))
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.X[idx], self.mask[idx], self.y[idx]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def load_metadata(processed_dir: Path = DATA_PROCESSED_DIR) -> Dict:
    meta_path = processed_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing {meta_path}. Run `python data/preprocess.py` first."
        )
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_hospital_split(
    hospital_id: int,
    processed_dir: Path = DATA_PROCESSED_DIR,
) -> Dict[str, np.ndarray]:
    """Load train/val/test window arrays for a single hospital partition."""
    path = processed_dir / f"hospital_{hospital_id}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing partition file: {path}")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def load_all_hospitals(
    processed_dir: Path = DATA_PROCESSED_DIR,
) -> List[Dict[str, np.ndarray]]:
    """Load all hospital_*.npz partitions sorted by hospital id."""
    files = sorted(
        processed_dir.glob("hospital_*.npz"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    if not files:
        raise FileNotFoundError(
            f"No hospital_*.npz files found in {processed_dir}. Run `python data/preprocess.py`."
        )
    return [load_hospital_split(int(p.stem.split("_")[1]), processed_dir) for p in files]


def get_features_with_optional_obs(
    hospital_data: Dict[str, np.ndarray],
    split: str,
    use_obs_mask: bool = True,
    use_delta_t: bool = False,
) -> np.ndarray:
    """Return `X_{split}`, optionally concatenated with `obs_{split}` and `dt_{split}`."""
    parts = [hospital_data[f"X_{split}"]]
    obs_key = f"obs_{split}"
    dt_key = f"dt_{split}"
    if use_obs_mask and obs_key in hospital_data:
        parts.append(hospital_data[obs_key])
    if use_delta_t and dt_key in hospital_data:
        parts.append(hospital_data[dt_key])
    return np.concatenate(parts, axis=-1).astype(np.float32)


def combine_splits(
    hospitals: List[Dict[str, np.ndarray]],
    split: str,
    use_obs_mask: bool = True,
    use_delta_t: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate a split ('train', 'val', or 'test') across all hospitals."""
    X = np.concatenate(
        [
            get_features_with_optional_obs(
                h, split, use_obs_mask=use_obs_mask, use_delta_t=use_delta_t
            )
            for h in hospitals
        ],
        axis=0,
    )
    mask = np.concatenate([h[f"mask_{split}"] for h in hospitals], axis=0)
    y = np.concatenate([h[f"y_{split}"] for h in hospitals], axis=0)
    return X, mask, y


def combine_meta(hospitals: List[Dict[str, np.ndarray]], split: str, key: str) -> np.ndarray:
    """Concatenate metadata arrays ('pid' or 'hour') across hospitals."""
    return np.concatenate([h[f"{key}_{split}"] for h in hospitals], axis=0)


def make_loader(
    X: np.ndarray,
    mask: np.ndarray,
    y: np.ndarray,
    batch_size: int = 128,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    ds = SepsisWindowDataset(X, mask, y)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def compute_pos_weight(
    y: np.ndarray,
    mode: str = "none",
    device: torch.device = torch.device("cpu"),
) -> Optional[torch.Tensor]:
    """Compute BCE positive-class weight.

    Args:
        mode:
          - 'none': unweighted BCE (best raw calibration)
          - 'sqrt': sqrt(neg / pos) (balanced precision/recall boost)
          - 'full': neg / pos (aggressive recall; pair with temperature scaling)
    """
    if mode == "none":
        return None
    pos = float((y > 0).sum())
    neg = float((y == 0).sum())
    if pos == 0 or neg == 0:
        return None
    ratio = neg / pos
    weight = float(np.sqrt(ratio)) if mode == "sqrt" else float(ratio)
    return torch.tensor([weight], dtype=torch.float32, device=device)


def make_criterion(
    y_train: np.ndarray,
    pos_weight_mode: str = "none",
    device: torch.device = torch.device("cpu"),
) -> nn.Module:
    pos_weight = compute_pos_weight(y_train, mode=pos_weight_mode, device=device)
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
    global_params_ref: Optional[List[torch.Tensor]] = None,
    fedprox_mu: float = 0.0,
) -> float:
    """Train one epoch, optionally adding FedProx proximal drift regularization."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for x, mask, y in loader:
        x = x.to(device)
        mask = mask.to(device)
        y = y.to(device).float()

        optimizer.zero_grad(set_to_none=True)
        logits = model(x, padding_mask=mask)
        loss = criterion(logits, y)
        if fedprox_mu > 0.0 and global_params_ref is not None:
            prox_term = 0.0
            for p, p_global in zip(model.parameters(), global_params_ref):
                prox_term = prox_term + torch.sum((p - p_global) ** 2)
            loss = loss + 0.5 * fedprox_mu * prox_term
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        bs = int(y.size(0))
        total_loss += float(loss.detach().item()) * bs
        total_samples += bs

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    return_attention: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Run inference over a DataLoader, returning (logits, labels, optional attn)."""
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_attn: List[np.ndarray] = []

    for x, mask, y in loader:
        x = x.to(device)
        mask = mask.to(device)
        if return_attention:
            logits, attn = model(x, padding_mask=mask, return_attention=True)
            if attn is not None:
                all_attn.append(attn.detach().cpu().numpy())
        else:
            logits = model(x, padding_mask=mask)
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.append(y.numpy().astype(np.int64))

    logits_arr = np.concatenate(all_logits, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    attn_arr = np.concatenate(all_attn, axis=0) if all_attn else None
    return logits_arr, labels_arr, attn_arr


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    calib_params: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    logits, y_true, _ = predict_loader(model, loader, device=device)
    with torch.no_grad():
        loss = float(
            criterion(
                torch.from_numpy(logits).to(device),
                torch.from_numpy(y_true.astype(np.float32)).to(device),
            ).item()
        )
    probs = (
        apply_temperature_scaling(logits, calib_params)
        if calib_params is not None
        else sigmoid(logits)
    )
    metrics = compute_all_metrics(y_true, probs)
    metrics["loss"] = loss
    return metrics


def get_model_parameters(model: nn.Module) -> List[np.ndarray]:
    """Extract trainable model weights as NumPy arrays (for Flower FedAvg)."""
    return [p.detach().cpu().numpy().copy() for p in model.parameters()]


def set_model_parameters(model: nn.Module, parameters: List[np.ndarray]) -> None:
    """Load NumPy arrays into a model's trainable parameters in-place."""
    params = list(model.parameters())
    if len(params) != len(parameters):
        raise ValueError(
            f"Parameter count mismatch: model has {len(params)}, received {len(parameters)}"
        )
    with torch.no_grad():
        for param, arr in zip(params, parameters):
            param.copy_(torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(param.device))


def save_run_artifacts(
    output_dir: Path,
    run_name: str,
    model: Optional[nn.Module],
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    config_dict: Dict,
    test_attn: Optional[np.ndarray] = None,
    per_hospital_test: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    val_pids: Optional[np.ndarray] = None,
    val_hours: Optional[np.ndarray] = None,
    test_pids: Optional[np.ndarray] = None,
    test_hours: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Fit post-hoc calibration on val, evaluate test, and save full artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    calib_params = fit_temperature_scaling(val_logits, val_labels, fit_bias=True)
    raw_probs = sigmoid(test_logits)
    cal_probs = apply_temperature_scaling(test_logits, calib_params)

    raw_metrics = compute_all_metrics(test_labels, raw_probs)
    cal_metrics = compute_all_metrics(test_labels, cal_probs)

    per_hosp_metrics: Dict[str, Dict[str, object]] = {}
    if per_hospital_test:
        for h_name, payload in per_hospital_test.items():
            hp_raw = sigmoid(payload["logits"])
            hp_cal = apply_temperature_scaling(payload["logits"], calib_params)
            entry: Dict[str, object] = {
                "raw": compute_all_metrics(payload["y"], hp_raw),
                "calibrated": compute_all_metrics(payload["y"], hp_cal),
            }
            # Optional privacy-preserving local temperature scaling fit ONLY on this hospital's val split
            if "val_logits" in payload and "val_y" in payload:
                local_calib = fit_temperature_scaling(
                    payload["val_logits"], payload["val_y"], fit_bias=True
                )
                hp_local = apply_temperature_scaling(payload["logits"], local_calib)
                entry["local_calibration"] = local_calib
                entry["local_calibrated"] = compute_all_metrics(payload["y"], hp_local)
            per_hosp_metrics[h_name] = entry

    if model is not None:
        torch.save(model.state_dict(), output_dir / "model.pt")
    npz_payload = {
        "val_logits": val_logits.astype(np.float32),
        "val_y": val_labels.astype(np.int64),
        "test_logits": test_logits.astype(np.float32),
        "test_y": test_labels.astype(np.int64),
        "test_prob_raw": raw_probs.astype(np.float32),
        "test_prob_cal": cal_probs.astype(np.float32),
    }
    if test_attn is not None:
        npz_payload["test_attn"] = test_attn.astype(np.float32)
    if val_pids is not None:
        npz_payload["val_pid"] = np.asarray(val_pids)
    if val_hours is not None:
        npz_payload["val_hour"] = np.asarray(val_hours, dtype=np.int32)
    if test_pids is not None:
        npz_payload["test_pid"] = np.asarray(test_pids)
    if test_hours is not None:
        npz_payload["test_hour"] = np.asarray(test_hours, dtype=np.int32)
    np.savez_compressed(output_dir / "predictions.npz", **npz_payload)

    summary = {
        "run_name": run_name,
        "config": config_dict,
        "calibration": calib_params,
        "test_raw": raw_metrics,
        "test_calibrated": cal_metrics,
        "per_hospital_test": per_hosp_metrics,
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
