"""Compare saved model runs (Centralized vs Standard FL vs FL+KG vs FL+KG+MAML).

Reads `results/<run_name>/predictions.npz` and `metrics.json`, prints a clean
headline table (AUROC, AUPRC, Brier, ECE, Sensitivity & PPV at fixed alert
rates), writes `results/comparison_summary.csv` and `.json`, and saves all
diagnostic figures into `results/plots/`.

Example:
    python -m eval.evaluate --runs centralized_kg fed_standard fed_kg fed_kg_maml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import RESULTS_DIR
from eval.metrics import (
    best_utility_threshold,
    bootstrap_ci,
    compute_all_metrics,
    compute_physionet_utility_score,
)
from eval.plots import (
    plot_calibration_comparison,
    plot_federated_rounds,
    plot_kg_attention_importance,
    plot_pr_comparison,
    plot_roc_comparison,
    plot_sensitivity_vs_alert_rate,
)

DISPLAY_LABELS = {
    "centralized_kg": "Centralized (Transformer + KG)",
    "centralized_no_kg": "Centralized (Transformer only)",
    "fed_standard": "Standard Federated (FedAvg)",
    "fed_kg": "Federated + KG (FedAvg)",
    "fed_kg_maml": "Federated + KG + MAML",
    "baseline_logreg": "Logistic Regression (Tabular)",
    "baseline_gbdt": "HistGBDT (Tabular)",
    "baseline_xgboost": "XGBoost (Tabular)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and compare sepsis-fed runs.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--runs",
        nargs="*",
        default=None,
        help="Run subdirectory names to compare. Defaults to all runs with predictions.npz.",
    )
    parser.add_argument(
        "--use-raw",
        action="store_true",
        help="Plot raw uncalibrated probabilities instead of validation temperature-scaled probabilities.",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=500,
        help="Number of bootstrap resamples for 95% CIs (patient-clustered when test_pid exists).",
    )
    parser.add_argument(
        "--local-calib",
        action="store_true",
        help="Report per-hospital local temperature calibration in per_hospital_summary.csv.",
    )
    return parser.parse_args()


def _discover_runs(results_dir: Path, requested: List[str] | None) -> List[Path]:
    if requested:
        paths = [results_dir / name for name in requested]
        return [p for p in paths if (p / "predictions.npz").exists()]
    return sorted(
        [d for d in results_dir.iterdir() if d.is_dir() and (d / "predictions.npz").exists()]
    )


def main() -> None:
    args = parse_args()
    run_dirs = _discover_runs(args.results_dir, args.runs)
    if not run_dirs:
        raise FileNotFoundError(
            f"No completed runs with predictions.npz found in {args.results_dir}. "
            "Run `train_central.py` and `train_fed.py` first."
        )

    prob_key = "test_prob_raw" if args.use_raw else "test_prob_cal"
    loaded_runs: Dict[str, Dict[str, np.ndarray]] = {}
    round_logs: Dict[str, Path] = {}
    rows: List[Dict[str, object]] = []
    hosp_rows: List[Dict[str, object]] = []
    full_json: Dict[str, object] = {}
    kg_attn_source: tuple[str, np.ndarray, np.ndarray] | None = None

    for rdir in run_dirs:
        run_name = rdir.name
        label = DISPLAY_LABELS.get(run_name, run_name)
        with np.load(rdir / "predictions.npz", allow_pickle=False) as npz:
            payload = {k: npz[k] for k in npz.files}
        loaded_runs[label] = payload

        log_file = rdir / "round_metrics.jsonl"
        if log_file.exists():
            round_logs[label] = log_file

        if "test_attn" in payload and (kg_attn_source is None or "fed_kg" in run_name):
            kg_attn_source = (label, payload["test_attn"], payload["test_y"])

        metrics = compute_all_metrics(payload["test_y"], payload[prob_key])
        pts = metrics["alert_operating_points"]
        test_pids = payload.get("test_pid")
        test_hours = payload.get("test_hour")
        val_pids = payload.get("val_pid")
        val_hours = payload.get("val_hour")

        utility_score = float("nan")
        if test_pids is not None and val_pids is not None and "val_logits" in payload:
            from eval.metrics import apply_temperature_scaling, sigmoid

            m_file_u = rdir / "metrics.json"
            if (not args.use_raw) and m_file_u.exists():
                cal_p = json.loads(m_file_u.read_text(encoding="utf-8")).get("calibration", {})
                val_probs = apply_temperature_scaling(payload["val_logits"], cal_p)
            else:
                val_probs = sigmoid(payload["val_logits"])
            u_thresh, _ = best_utility_threshold(
                payload["val_y"], val_probs, val_pids, val_hours
            )
            utility_score = compute_physionet_utility_score(
                payload["test_y"],
                (payload[prob_key] >= u_thresh).astype(np.int64),
                test_pids,
                test_hours,
            )
            metrics["physionet_utility"] = {"threshold": u_thresh, "score": utility_score}

        if args.bootstrap > 0:
            cis = bootstrap_ci(
                payload["test_y"],
                payload[prob_key],
                patient_ids=test_pids,
                n_bootstrap=args.bootstrap,
            )
            metrics["ci_95"] = cis
            auroc_ci = f"[{cis['auroc']['low']:.4f}, {cis['auroc']['high']:.4f}]"
            auprc_ci = f"[{cis['auprc']['low']:.4f}, {cis['auprc']['high']:.4f}]"
        else:
            auroc_ci = "-"
            auprc_ci = "-"

        row = {
            "run": run_name,
            "model": label,
            "n_test_hours": metrics["n_samples"],
            "prevalence": round(metrics["prevalence"], 4),
            "auroc": round(metrics["auroc"], 4),
            "auroc_95ci": auroc_ci,
            "auprc": round(metrics["auprc"], 4),
            "auprc_95ci": auprc_ci,
            "utility": round(utility_score, 4) if not np.isnan(utility_score) else "-",
            "brier": round(metrics["brier"], 4),
            "ece": round(metrics["ece"], 4),
            "sens@1%": round(pts["1%"]["sensitivity"], 4),
            "sens@5%": round(pts["5%"]["sensitivity"], 4),
            "ppv@5%": round(pts["5%"]["precision"], 4),
            "sens@10%": round(pts["10%"]["sensitivity"], 4),
            "ppv@10%": round(pts["10%"]["precision"], 4),
        }
        rows.append(row)
        full_json[run_name] = metrics

        # Load per-hospital breakdown saved inside each run's metrics.json
        m_file = rdir / "metrics.json"
        if m_file.exists():
            m_data = json.loads(m_file.read_text(encoding="utf-8"))
            h_dict = m_data.get("per_hospital_test", {})
            h_key = "raw" if args.use_raw else ("local_calibrated" if args.local_calib else "calibrated")
            for h_name, h_metrics in sorted(h_dict.items()):
                hm = h_metrics.get(h_key) or h_metrics.get("calibrated", {})
                h_pts = hm.get("alert_operating_points", {})
                hosp_rows.append(
                    {
                        "run": run_name,
                        "hospital": h_name,
                        "n_test": hm.get("n_samples"),
                        "prevalence": round(hm.get("prevalence", float("nan")), 4),
                        "auroc": round(hm.get("auroc", float("nan")), 4),
                        "auprc": round(hm.get("auprc", float("nan")), 4),
                        "brier": round(hm.get("brier", float("nan")), 4),
                        "ece": round(hm.get("ece", float("nan")), 4),
                        "sens@5%": round(h_pts.get("5%", {}).get("sensitivity", float("nan")), 4),
                    }
                )

    df = pd.DataFrame(rows)
    csv_path = args.results_dir / "comparison_summary.csv"
    json_path = args.results_dir / "comparison_summary.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(full_json, indent=2), encoding="utf-8")

    print("\n=== Sepsis Early-Warning Model Comparison (6h Horizon) ===")
    print(f"Probabilities: {'RAW' if args.use_raw else 'Validation Temperature-Scaled'}")
    print(df.to_string(index=False))

    if hosp_rows:
        hdf = pd.DataFrame(hosp_rows)
        h_csv = args.results_dir / "per_hospital_summary.csv"
        hdf.to_csv(h_csv, index=False)
        print("\n=== Per-Hospital Test Breakdown ===")
        print(hdf.to_string(index=False))

    plots_dir = args.results_dir / "plots"
    plot_roc_comparison(loaded_runs, plots_dir / "roc_comparison.png", prob_key=prob_key)
    plot_pr_comparison(loaded_runs, plots_dir / "pr_comparison.png", prob_key=prob_key)
    plot_calibration_comparison(
        loaded_runs, plots_dir / "calibration_comparison.png", prob_key=prob_key
    )
    plot_sensitivity_vs_alert_rate(
        loaded_runs, plots_dir / "sensitivity_vs_alert_rate.png", prob_key=prob_key
    )
    if round_logs:
        plot_federated_rounds(round_logs, plots_dir / "federated_round_metrics.png")
    if kg_attn_source is not None:
        src_label, attn, y_attn = kg_attn_source
        plot_kg_attention_importance(
            attn,
            plots_dir / "kg_attention_importance.png",
            y_true=y_attn,
            title=f"Clinical KG Cross-Attention ({src_label})",
        )

    print(f"\nSaved summary table to {csv_path}")
    print(f"Saved diagnostic plots to {plots_dir}")


if __name__ == "__main__":
    main()
