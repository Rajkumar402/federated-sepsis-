"""Preprocess PhysioNet 2019 .psv files into federated hospital window tensors.

Pipeline guarantees zero data leakage:
  1. Partition patients into non-overlapping hospitals (preserves hospital_*/ or
     training_setA/B directories if present; otherwise stratified patient split).
  2. Within each hospital, split PATIENTS into train / val / test (stratified by
     whether the patient ever has SepsisLabel == 1).
  3. Forward-fill missing hourly observations strictly within each patient
     (NO backward fill, so future labs never leak into past hours).
  4. Fit imputation medians and standardization (mean/std) strictly on TRAINING
     splits only (local per-hospital stats by default, or pooled train-only stats
     with `--norm-mode global`).
  5. Construct left-padded causal fixed-length windows (default 24h) per patient
     hour along with a boolean padding mask (True = padded/ignored position).

Note on 6-hour lead time:
  Raw PhysioNet/CinC Challenge 2019 `.psv` files (and `generate_synthetic.py`)
  ALREADY shift `SepsisLabel = 1` to begin 6 hours before clinical sepsis onset.
  Leave `--apply-lead-time` off for PhysioNet 2019 files to avoid double-shifting.
  Pass `--apply-lead-time` only if your source `.psv` files mark raw onset time.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DEFAULT_LEAD_TIME_HOURS,
    DEFAULT_NUM_HOSPITALS,
    DEFAULT_WINDOW_SIZE,
    FEATURE_NAMES,
    NUM_FEATURES,
    TARGET_COL,
)


def _discover_hospital_files(
    raw_dir: Path,
    num_hospitals: int,
    seed: int,
    max_patients: int | None = None,
) -> Dict[str, List[Path]]:
    """Discover .psv files and assign them to non-overlapping hospital partitions."""
    hospital_dirs = sorted(
        [d for d in raw_dir.iterdir() if d.is_dir() and list(d.glob("*.psv"))]
    )
    if hospital_dirs:
        partitions: Dict[str, List[Path]] = {}
        # If exact folder layout matches hospital_0..N (or training_setA/B), keep it;
        # if fewer folders exist than requested num_hospitals (e.g. A/B only), re-split.
        if len(hospital_dirs) == num_hospitals or len(hospital_dirs) > 2:
            for d in hospital_dirs:
                files = sorted(d.glob("*.psv"))
                if max_patients is not None:
                    per_h = max(1, max_patients // len(hospital_dirs))
                    files = files[:per_h]
                partitions[d.name] = files
            return partitions
        all_files = sorted([f for d in hospital_dirs for f in d.glob("*.psv")])
    else:
        all_files = sorted(raw_dir.rglob("*.psv"))

    if not all_files:
        raise FileNotFoundError(
            f"No .psv files found under {raw_dir}. Download PhysioNet 2019 files or run "
            "`python data/generate_synthetic.py` first."
        )

    rng = np.random.default_rng(seed)
    all_files = list(all_files)
    rng.shuffle(all_files)
    if max_patients is not None:
        all_files = all_files[:max_patients]

    # Quick label peek for stratified hospital assignment
    patient_flags = np.array([_patient_has_sepsis(f) for f in all_files], dtype=np.int64)
    pos_idx = np.where(patient_flags == 1)[0]
    neg_idx = np.where(patient_flags == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    pos_splits = np.array_split(pos_idx, num_hospitals)
    neg_splits = np.array_split(neg_idx, num_hospitals)

    partitions = {}
    for h in range(num_hospitals):
        idxs = np.concatenate([pos_splits[h], neg_splits[h]])
        rng.shuffle(idxs)
        partitions[f"hospital_{h}"] = [all_files[i] for i in idxs]
    return partitions


def _patient_has_sepsis(psv_path: Path) -> int:
    df = pd.read_csv(psv_path, sep="|", usecols=[TARGET_COL])
    return int((df[TARGET_COL].values > 0).any())


def _apply_lead_time_shift(labels: np.ndarray, lead_time_hours: int) -> np.ndarray:
    """Shift binary sepsis onset labels earlier by `lead_time_hours`."""
    pos = np.where(labels > 0)[0]
    if len(pos) == 0:
        return labels
    shifted = labels.copy()
    start = max(0, int(pos[0]) - lead_time_hours)
    shifted[start : int(pos[0])] = 1
    return shifted


def _compute_delta_t(obs: np.ndarray, max_hours: float = 24.0) -> np.ndarray:
    """Strictly causal hours since each variable was last actually observed, scaled [0, 1]."""
    n_hours, n_feats = obs.shape
    dt = np.zeros((n_hours, n_feats), dtype=np.float32)
    last_seen = np.full(n_feats, -1, dtype=np.int32)
    for t in range(n_hours):
        seen_now = obs[t] > 0.5
        last_seen[seen_now] = t
        # If never seen yet, cap staleness at max_hours
        elapsed = np.where(last_seen >= 0, t - last_seen, max_hours).astype(np.float32)
        dt[t] = np.clip(np.log1p(elapsed) / np.log1p(max_hours), 0.0, 1.0)
    return dt


def _load_and_ffill_patient(
    psv_path: Path,
    apply_lead_time: bool,
    lead_time_hours: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Load one patient .psv, record obs mask & causal delta-t, strictly forward-fill."""
    df = pd.read_csv(psv_path, sep="|")
    missing_cols = [c for c in FEATURE_NAMES + [TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{psv_path} missing expected columns: {missing_cols}")

    feat_df = df[FEATURE_NAMES].astype(np.float32)
    # Binary observation mask (1 = actually measured this hour, 0 = missing/carried forward)
    obs = (~feat_df.isna()).to_numpy(dtype=np.float32, copy=True)
    # Causal time-since-last-observation channel (GRU-D inspired)
    delta_t = _compute_delta_t(obs)
    # Strictly causal forward fill (never bfill!)
    feat_df = feat_df.ffill()
    X = feat_df.to_numpy(dtype=np.float32, copy=True)
    y = df[TARGET_COL].to_numpy(dtype=np.int64, copy=True)
    if apply_lead_time:
        y = _apply_lead_time_shift(y, lead_time_hours)
    return X, obs, delta_t, y, int((y > 0).any())


def _compute_stats(records: List[Tuple[np.ndarray, np.ndarray, np.ndarray, str]]) -> Dict[str, np.ndarray]:
    """Compute feature medians (for leading NaNs), means, and stds on training rows."""
    stacked = np.concatenate([r[0] for r in records], axis=0)  # (total_hours, 40)
    medians = np.nanmedian(stacked, axis=0)
    # If an entire column is NaN in a tiny split, default median to 0.0
    medians = np.where(np.isnan(medians), 0.0, medians).astype(np.float32)

    imputed = np.where(np.isnan(stacked), medians[None, :], stacked)
    means = imputed.mean(axis=0).astype(np.float32)
    stds = imputed.std(axis=0).astype(np.float32)
    stds = np.where(stds < 1e-6, 1.0, stds).astype(np.float32)
    return {"median": medians, "mean": means, "std": stds}


def _build_windows(
    records: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]],
    stats: Dict[str, np.ndarray],
    window_size: int,
    stride: int,
) -> Dict[str, np.ndarray]:
    """Convert variable-length patient arrays to left-padded causal windows."""
    medians = stats["median"]
    means = stats["mean"]
    stds = stats["std"]

    windows: List[np.ndarray] = []
    obs_windows: List[np.ndarray] = []
    dt_windows: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    labels: List[int] = []
    patient_ids: List[str] = []
    hours: List[int] = []

    for X_raw, obs_raw, dt_raw, y, pid in records:
        X = np.where(np.isnan(X_raw), medians[None, :], X_raw)
        X = ((X - means[None, :]) / stds[None, :]).astype(np.float32)
        # Clip extreme lab outliers for numerically stable Transformer training
        X = np.clip(X, -10.0, 10.0)

        n_hours = X.shape[0]
        # Always include final hour if stride misses it
        step_indices = list(range(0, n_hours, stride))
        if (n_hours - 1) not in step_indices:
            step_indices.append(n_hours - 1)

        for t in step_indices:
            win = np.zeros((window_size, NUM_FEATURES), dtype=np.float32)
            obs_win = np.zeros((window_size, NUM_FEATURES), dtype=np.float32)
            dt_win = np.ones((window_size, NUM_FEATURES), dtype=np.float32)
            # True indicates padded (invalid) timestep per PyTorch Transformer convention
            pad_mask = np.ones(window_size, dtype=bool)
            start = max(0, t - window_size + 1)
            seg = X[start : t + 1]
            obs_seg = obs_raw[start : t + 1]
            dt_seg = dt_raw[start : t + 1]
            seg_len = seg.shape[0]
            win[window_size - seg_len :] = seg
            obs_win[window_size - seg_len :] = obs_seg
            dt_win[window_size - seg_len :] = dt_seg
            pad_mask[window_size - seg_len :] = False

            windows.append(win)
            obs_windows.append(obs_win)
            dt_windows.append(dt_win)
            masks.append(pad_mask)
            labels.append(int(y[t] > 0))
            patient_ids.append(pid)
            hours.append(int(t))

    return {
        "X": np.stack(windows, axis=0).astype(np.float32),
        "obs": np.stack(obs_windows, axis=0).astype(np.float32),
        "dt": np.stack(dt_windows, axis=0).astype(np.float32),
        "mask": np.stack(masks, axis=0),
        "y": np.asarray(labels, dtype=np.int64),
        "patient_id": np.asarray(patient_ids),
        "hour": np.asarray(hours, dtype=np.int32),
    }


def _split_patients(
    patient_records: List[Tuple[np.ndarray, np.ndarray, str]],
    patient_labels: List[int],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List, List, List]:
    """Stratified patient-level train / val / test split."""
    indices = np.arange(len(patient_records))
    y_arr = np.asarray(patient_labels, dtype=np.int64)
    holdout_ratio = val_ratio + test_ratio
    stratify = y_arr if (len(np.unique(y_arr)) > 1 and min(np.bincount(y_arr)) >= 4) else None

    train_idx, hold_idx = train_test_split(
        indices, test_size=holdout_ratio, random_state=seed, stratify=stratify
    )
    rel_test = test_ratio / holdout_ratio
    y_hold = y_arr[hold_idx]
    strat_hold = y_hold if (len(np.unique(y_hold)) > 1 and min(np.bincount(y_hold)) >= 2) else None
    val_idx, test_idx = train_test_split(
        hold_idx, test_size=rel_test, random_state=seed, stratify=strat_hold
    )

    train_recs = [patient_records[i] for i in train_idx]
    val_recs = [patient_records[i] for i in val_idx]
    test_recs = [patient_records[i] for i in test_idx]
    return train_recs, val_recs, test_recs


def preprocess(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    partitions = _discover_hospital_files(
        raw_dir=args.raw_dir,
        num_hospitals=args.num_hospitals,
        seed=args.seed,
        max_patients=args.max_patients,
    )

    hospital_splits: Dict[str, Dict[str, List]] = {}
    for h_name, files in partitions.items():
        records = []
        p_flags = []
        for f in files:
            X, obs, dt, y, is_sep = _load_and_ffill_patient(
                f,
                apply_lead_time=args.apply_lead_time,
                lead_time_hours=args.lead_time_hours,
            )
            records.append((X, obs, dt, y, f.stem))
            p_flags.append(is_sep)
        train_recs, val_recs, test_recs = _split_patients(
            records, p_flags, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed
        )
        hospital_splits[h_name] = {
            "train": train_recs,
            "val": val_recs,
            "test": test_recs,
            "num_patients": len(records),
            "num_septic_patients": int(sum(p_flags)),
        }

    # Global training-only stats (used only if norm_mode == 'global')
    global_train_stats = _compute_stats(
        [rec for h in hospital_splits.values() for rec in h["train"]]
    )

    metadata: Dict = {
        "feature_names": FEATURE_NAMES,
        "num_features": NUM_FEATURES,
        "has_obs_mask": True,
        "has_delta_t": True,
        "window_size": args.window_size,
        "stride": args.stride,
        "lead_time_hours": args.lead_time_hours,
        "apply_lead_time": args.apply_lead_time,
        "norm_mode": args.norm_mode,
        "seed": args.seed,
        "hospitals": {},
    }

    for idx, (h_name, splits) in enumerate(hospital_splits.items()):
        stats = (
            _compute_stats(splits["train"])
            if args.norm_mode == "local"
            else global_train_stats
        )
        train_w = _build_windows(splits["train"], stats, args.window_size, args.stride)
        val_w = _build_windows(splits["val"], stats, args.window_size, stride=1)
        test_w = _build_windows(splits["test"], stats, args.window_size, stride=1)

        out_file = args.output_dir / f"hospital_{idx}.npz"
        np.savez_compressed(
            out_file,
            X_train=train_w["X"],
            obs_train=train_w["obs"],
            dt_train=train_w["dt"],
            mask_train=train_w["mask"],
            y_train=train_w["y"],
            pid_train=train_w["patient_id"],
            hour_train=train_w["hour"],
            X_val=val_w["X"],
            obs_val=val_w["obs"],
            dt_val=val_w["dt"],
            mask_val=val_w["mask"],
            y_val=val_w["y"],
            pid_val=val_w["patient_id"],
            hour_val=val_w["hour"],
            X_test=test_w["X"],
            obs_test=test_w["obs"],
            dt_test=test_w["dt"],
            mask_test=test_w["mask"],
            y_test=test_w["y"],
            pid_test=test_w["patient_id"],
            hour_test=test_w["hour"],
        )

        h_meta = {
            "id": idx,
            "source_name": h_name,
            "file": out_file.name,
            "num_patients": splits["num_patients"],
            "num_septic_patients": splits["num_septic_patients"],
            "train_windows": int(len(train_w["y"])),
            "train_pos_rate": float(train_w["y"].mean()),
            "val_windows": int(len(val_w["y"])),
            "val_pos_rate": float(val_w["y"].mean()),
            "test_windows": int(len(test_w["y"])),
            "test_pos_rate": float(test_w["y"].mean()),
            "scaler": {
                "median": stats["median"].tolist(),
                "mean": stats["mean"].tolist(),
                "std": stats["std"].tolist(),
            },
        }
        metadata["hospitals"][f"hospital_{idx}"] = h_meta
        print(
            f"[hospital_{idx} <- {h_name}] patients={h_meta['num_patients']} "
            f"(septic={h_meta['num_septic_patients']}) | "
            f"train={h_meta['train_windows']} ({h_meta['train_pos_rate']:.2%} pos) | "
            f"val={h_meta['val_windows']} ({h_meta['val_pos_rate']:.2%} pos) | "
            f"test={h_meta['test_windows']} ({h_meta['test_pos_rate']:.2%} pos)"
        )

    meta_path = args.output_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved processed partitions and metadata to {args.output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess PhysioNet 2019 .psv files into hospital partitions."
    )
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--num-hospitals", type=int, default=DEFAULT_NUM_HOSPITALS)
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Window stride on TRAIN split (val/test always use stride=1).",
    )
    parser.add_argument("--lead-time-hours", type=int, default=DEFAULT_LEAD_TIME_HOURS)
    parser.add_argument(
        "--apply-lead-time",
        action="store_true",
        help="Shift positive labels earlier by --lead-time-hours. Leave OFF for PhysioNet 2019.",
    )
    parser.add_argument(
        "--norm-mode",
        choices=("local", "global"),
        default="local",
        help="'local' fits scaler per hospital train split (FL realism); 'global' pools train splits.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--max-patients", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    preprocess(parse_args())
