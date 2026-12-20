"""Classic tabular ICU baselines (Logistic Regression & Gradient-Boosted Trees).

Healthcare ML reviewers almost always ask: *did your deep temporal model beat
strong tabular baselines?* This script engineers strictly causal 24-hour window
summary features (last value, valid mean/min/max, trend last-minus-first, plus
observation rate when `obs_*` masks exist) and saves standard `predictions.npz`
+ `metrics.json` artifacts so `eval/evaluate.py` compares them side-by-side
with Centralized Transformer+KG, Standard FL, FL+KG, and FL+KG+MAML.

Uses `xgboost` automatically if installed, otherwise scikit-learn's
`HistGradientBoostingClassifier`.

Example:
    python train_tabular.py --data-dir data/processed_physionet --results-dir results_physionet_v2
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from config import DATA_PROCESSED_DIR, RESULTS_DIR
from federated.utils import (
    combine_meta,
    load_all_hospitals,
    save_run_artifacts,
    set_seed,
)


def _prob_to_logit(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).astype(np.float32)


def _summarize_windows(h_data: Dict[str, np.ndarray], split: str) -> np.ndarray:
    """Build strictly causal tabular summary features from (N, W, 40) windows."""
    X = h_data[f"X_{split}"].astype(np.float32)  # (N, W, 40)
    pad_mask = h_data[f"mask_{split}"].astype(bool)  # True = padded
    valid = (~pad_mask)[..., None].astype(np.float32)  # (N, W, 1)
    denom = np.maximum(valid.sum(axis=1), 1.0)  # (N, 1)

    last_val = X[:, -1, :]  # current hour
    mean_val = (X * valid).sum(axis=1) / denom

    # Masked min/max over valid timesteps only
    x_for_min = np.where(pad_mask[..., None], np.inf, X)
    x_for_max = np.where(pad_mask[..., None], -np.inf, X)
    min_val = np.where(np.isinf(x_for_min.min(axis=1)), last_val, x_for_min.min(axis=1))
    max_val = np.where(np.isinf(x_for_max.max(axis=1)), last_val, x_for_max.max(axis=1))

    # First valid timestep index per window -> causal trend (last - first)
    first_idx = np.argmax(~pad_mask, axis=1)
    first_val = X[np.arange(X.shape[0]), first_idx, :]
    trend_val = last_val - first_val

    parts = [last_val, mean_val, min_val, max_val, trend_val]
    obs_key = f"obs_{split}"
    if obs_key in h_data:
        obs = h_data[obs_key].astype(np.float32)
        obs_last = obs[:, -1, :]
        obs_rate = (obs * valid).sum(axis=1) / denom
        parts.extend([obs_last, obs_rate])
    return np.concatenate(parts, axis=-1).astype(np.float32)


def _train_and_save(
    model_name: str,
    clf,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    h_val_feats,
    h_test_feats,
    hospitals,
    val_pids,
    val_hours,
    test_pids,
    test_hours,
    results_dir: Path,
) -> None:
    t0 = time.time()
    clf.fit(X_train, y_train)
    val_logits = _prob_to_logit(clf.predict_proba(X_val)[:, 1])
    test_logits = _prob_to_logit(clf.predict_proba(X_test)[:, 1])

    per_hosp = {}
    for h_idx, h_data in enumerate(hospitals):
        hvl = _prob_to_logit(clf.predict_proba(h_val_feats[h_idx])[:, 1])
        htl = _prob_to_logit(clf.predict_proba(h_test_feats[h_idx])[:, 1])
        per_hosp[f"hospital_{h_idx}"] = {
            "val_logits": hvl,
            "val_y": h_data["y_val"],
            "logits": htl,
            "y": h_data["y_test"],
        }

    out_dir = results_dir / model_name
    summary = save_run_artifacts(
        output_dir=out_dir,
        run_name=model_name,
        model=None,
        val_logits=val_logits,
        val_labels=y_val,
        test_logits=test_logits,
        test_labels=y_test,
        per_hospital_test=per_hosp,
        val_pids=val_pids,
        val_hours=val_hours,
        test_pids=test_pids,
        test_hours=test_hours,
        config_dict={"model": model_name, "features": int(X_train.shape[1])},
    )
    cal = summary["test_calibrated"]
    print(
        f"[{model_name}] DONE in {time.time() - t0:.1f}s | "
        f"Test AUROC={cal['auroc']:.4f} | AUPRC={cal['auprc']:.4f} | "
        f"Brier={cal['brier']:.4f} | ECE={cal['ece']:.4f} | "
        f"Sens@5%Alert={cal['alert_operating_points']['5%']['sensitivity']:.4f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train classic tabular ICU sepsis baselines.")
    parser.add_argument("--data-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    hospitals = load_all_hospitals(args.data_dir)

    h_train_feats = [_summarize_windows(h, "train") for h in hospitals]
    h_val_feats = [_summarize_windows(h, "val") for h in hospitals]
    h_test_feats = [_summarize_windows(h, "test") for h in hospitals]

    X_train = np.concatenate(h_train_feats, axis=0)
    y_train = np.concatenate([h["y_train"] for h in hospitals], axis=0)
    X_val = np.concatenate(h_val_feats, axis=0)
    y_val = np.concatenate([h["y_val"] for h in hospitals], axis=0)
    X_test = np.concatenate(h_test_feats, axis=0)
    y_test = np.concatenate([h["y_test"] for h in hospitals], axis=0)

    val_pids = combine_meta(hospitals, "val", "pid")
    val_hours = combine_meta(hospitals, "val", "hour")
    test_pids = combine_meta(hospitals, "test", "pid")
    test_hours = combine_meta(hospitals, "test", "hour")

    print(
        f"[tabular baselines] train={X_train.shape} ({y_train.mean():.2%} pos) | "
        f"val={X_val.shape} | test={X_test.shape}"
    )

    logreg = LogisticRegression(max_iter=500, C=0.5, random_state=args.seed)
    _train_and_save(
        "baseline_logreg", logreg,
        X_train, y_train, X_val, y_val, X_test, y_test,
        h_val_feats, h_test_feats, hospitals,
        val_pids, val_hours, test_pids, test_hours, args.results_dir,
    )

    try:
        from xgboost import XGBClassifier  # type: ignore

        gbt = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=args.seed,
            n_jobs=-1,
        )
        gbt_name = "baseline_xgboost"
    except ImportError:
        gbt = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=5,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=args.seed,
        )
        gbt_name = "baseline_gbdt"

    _train_and_save(
        gbt_name, gbt,
        X_train, y_train, X_val, y_val, X_test, y_test,
        h_val_feats, h_test_feats, hospitals,
        val_pids, val_hours, test_pids, test_hours, args.results_dir,
    )


if __name__ == "__main__":
    main()
