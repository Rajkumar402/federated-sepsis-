"""Demographic & ICU-unit subgroup fairness audit for sepsis-fed models.

Audits AUROC, AUPRC, Brier score, ECE, and false-positive rate (at a fixed 5%
global alert threshold) across:
  - Age groups: `<50`, `50-69`, `>=70`
  - Gender: `Female (0)`, `Male (1)`
  - ICU Unit: `Unit1 (MICU)`, `Unit2 (SICU)`, `Other/Missing`

Reconstructs raw demographic values from each hospital's training-only scaler
stored in `metadata.json`.

Example:
    python -m eval.fairness --data-dir data/processed_physionet --results-dir results_physionet_v2 --run fed_kg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_PROCESSED_DIR, FEATURE_TO_IDX, RESULTS_DIR
from eval.metrics import compute_all_metrics
from federated.utils import load_all_hospitals, load_metadata


def _unscale_test_demographics(
    hospitals: List[Dict[str, np.ndarray]],
    metadata: Dict,
) -> pd.DataFrame:
    """Recover original-scale Age, Gender, Unit1, Unit2 for concatenated test rows."""
    age_idx = FEATURE_TO_IDX["Age"]
    gender_idx = FEATURE_TO_IDX["Gender"]
    u1_idx = FEATURE_TO_IDX["Unit1"]
    u2_idx = FEATURE_TO_IDX["Unit2"]

    ages, genders, units = [], [], []
    for h_idx, h_data in enumerate(hospitals):
        scaler = metadata["hospitals"][f"hospital_{h_idx}"]["scaler"]
        mean = np.asarray(scaler["mean"], dtype=np.float32)
        std = np.asarray(scaler["std"], dtype=np.float32)
        x_last = h_data["X_test"][:, -1, :]

        raw_age = x_last[:, age_idx] * std[age_idx] + mean[age_idx]
        raw_gender = np.rint(x_last[:, gender_idx] * std[gender_idx] + mean[gender_idx])
        raw_u1 = np.rint(x_last[:, u1_idx] * std[u1_idx] + mean[u1_idx])
        raw_u2 = np.rint(x_last[:, u2_idx] * std[u2_idx] + mean[u2_idx])

        ages.append(raw_age)
        genders.append(raw_gender)
        unit_lbl = np.where(raw_u1 == 1, "Unit1 (MICU)", np.where(raw_u2 == 1, "Unit2 (SICU)", "Other/Unk"))
        units.append(unit_lbl)

    age_arr = np.concatenate(ages, axis=0)
    age_grp = np.where(age_arr < 50, "<50", np.where(age_arr < 70, "50-69", ">=70"))
    gen_arr = np.concatenate(genders, axis=0)
    gen_grp = np.where(gen_arr <= 0, "Female", "Male")
    return pd.DataFrame({"age_group": age_grp, "gender": gen_grp, "unit": np.concatenate(units, axis=0)})


def audit_run(
    run_dir: Path,
    demo_df: pd.DataFrame,
    alert_rate: float = 0.05,
) -> pd.DataFrame:
    with np.load(run_dir / "predictions.npz", allow_pickle=False) as npz:
        y = npz["test_y"]
        p = npz["test_prob_cal"]

    # Global threshold corresponding to fixed overall alert budget
    k = max(1, int(round(alert_rate * len(p))))
    order = np.argsort(-p, kind="mergesort")
    global_preds = np.zeros(len(p), dtype=np.int64)
    global_preds[order[:k]] = 1

    rows: List[Dict[str, object]] = []
    for col in ("age_group", "gender", "unit"):
        for grp in sorted(demo_df[col].unique()):
            mask = (demo_df[col] == grp).to_numpy()
            if int(mask.sum()) < 20:
                continue
            yg = y[mask]
            pg = p[mask]
            pred_g = global_preds[mask]
            m = compute_all_metrics(yg, pg)
            n_neg = int((yg == 0).sum())
            n_pos = int((yg == 1).sum())
            fp = int(((pred_g == 1) & (yg == 0)).sum())
            tp = int(((pred_g == 1) & (yg == 1)).sum())
            rows.append(
                {
                    "run": run_dir.name,
                    "axis": col,
                    "subgroup": grp,
                    "n_hours": int(mask.sum()),
                    "prevalence": round(float(yg.mean()), 4),
                    "auroc": round(m["auroc"], 4) if not np.isnan(m["auroc"]) else None,
                    "auprc": round(m["auprc"], 4) if not np.isnan(m["auprc"]) else None,
                    "brier": round(m["brier"], 4),
                    "ece": round(m["ece"], 4),
                    f"fpr@{int(alert_rate*100)}%": round(fp / max(n_neg, 1), 4),
                    f"tpr@{int(alert_rate*100)}%": round(tp / max(n_pos, 1), 4) if n_pos > 0 else None,
                }
            )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run demographic & unit fairness audit.")
    parser.add_argument("--data-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--run", type=str, default="fed_kg")
    parser.add_argument("--alert-rate", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hospitals = load_all_hospitals(args.data_dir)
    metadata = load_metadata(args.data_dir)
    demo_df = _unscale_test_demographics(hospitals, metadata)
    run_dir = args.results_dir / args.run
    if not (run_dir / "predictions.npz").exists():
        raise FileNotFoundError(f"Missing {run_dir / 'predictions.npz'}")

    report = audit_run(run_dir, demo_df, alert_rate=args.alert_rate)
    out_csv = args.results_dir / f"fairness_audit_{args.run}.csv"
    report.to_csv(out_csv, index=False)
    print(f"\n=== Subgroup Fairness Audit: {args.run} ===")
    print(report.to_string(index=False))
    print(f"\nSaved audit to {out_csv}")


if __name__ == "__main__":
    main()
