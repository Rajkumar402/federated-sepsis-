"""Publication-quality diagnostic plots for sepsis-fed evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # Headless-safe backend for scripts/CI
import matplotlib.pyplot as plt
import numpy as np

from config import KG_NODE_NAMES
from eval.metrics import calibration_bins, compute_all_metrics, compute_curves

PALETTE = [
    "#1f77b4",  # Centralized
    "#ff7f0e",  # Standard Federated
    "#2ca02c",  # Federated + KG
    "#9467bd",  # Federated + KG + MAML
    "#d62728",
]


def _style_ax(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_roc_comparison(
    runs: Dict[str, Dict[str, np.ndarray]],
    output_path: Path,
    prob_key: str = "test_prob_cal",
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=160)
    for idx, (label, data) in enumerate(runs.items()):
        y = data["test_y"]
        p = data[prob_key]
        curves = compute_curves(y, p)
        auroc = compute_all_metrics(y, p)["auroc"]
        ax.plot(
            curves["fpr"],
            curves["tpr"],
            color=PALETTE[idx % len(PALETTE)],
            linewidth=2.2,
            label=f"{label} (AUC = {auroc:.3f})",
        )
    ax.plot([0, 1], [0, 1], linestyle=":", color="#666666", linewidth=1.2, label="Random")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("ROC Curve Comparison — Early Sepsis Prediction (6h Horizon)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="lower right", frameon=True)
    _style_ax(ax)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_pr_comparison(
    runs: Dict[str, Dict[str, np.ndarray]],
    output_path: Path,
    prob_key: str = "test_prob_cal",
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=160)
    base_prev = None
    for idx, (label, data) in enumerate(runs.items()):
        y = data["test_y"]
        p = data[prob_key]
        base_prev = float(y.mean())
        curves = compute_curves(y, p)
        auprc = compute_all_metrics(y, p)["auprc"]
        ax.plot(
            curves["recall"],
            curves["precision"],
            color=PALETTE[idx % len(PALETTE)],
            linewidth=2.2,
            label=f"{label} (AUPRC = {auprc:.3f})",
        )
    if base_prev is not None:
        ax.axhline(
            base_prev,
            linestyle=":",
            color="#666666",
            linewidth=1.2,
            label=f"Prevalence baseline ({base_prev:.3f})",
        )
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_title("Precision-Recall Curve Comparison")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="upper right", frameon=True)
    _style_ax(ax)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_calibration_comparison(
    runs: Dict[str, Dict[str, np.ndarray]],
    output_path: Path,
    prob_key: str = "test_prob_cal",
    n_bins: int = 10,
) -> None:
    fig, (ax_cal, ax_hist) = plt.subplots(
        2, 1, figsize=(7, 7), dpi=160, gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )
    ax_cal.plot([0, 1], [0, 1], linestyle="--", color="#555555", linewidth=1.2, label="Perfect calibration")

    for idx, (label, data) in enumerate(runs.items()):
        y = data["test_y"]
        p = data[prob_key]
        mean_pred, obs_rate, counts = calibration_bins(y, p, n_bins=n_bins)
        m = compute_all_metrics(y, p)
        color = PALETTE[idx % len(PALETTE)]
        ax_cal.plot(
            mean_pred,
            obs_rate,
            linewidth=1.8,
            alpha=0.85,
            color=color,
            label=f"{label} (Brier={m['brier']:.3f}, ECE={m['ece']:.3f})",
        )
        # Scale marker area by log1p(bin_count) so sparse mid-range bins look visibly low-weight
        marker_sizes = 18.0 + 16.0 * np.log1p(counts)
        ax_cal.scatter(mean_pred, obs_rate, s=marker_sizes, color=color, edgecolors="white", linewidth=0.6, zorder=4)
        ax_hist.hist(
            p,
            bins=20,
            range=(0.0, 1.0),
            histtype="step",
            linewidth=1.5,
            color=color,
            alpha=0.85,
            label=label,
        )

    ax_cal.set_ylabel("Observed Sepsis Frequency")
    ax_cal.set_title("Calibration (Reliability) Curves — Temperature-Scaled Probabilities")
    ax_cal.set_ylim(0.0, 1.02)
    ax_cal.legend(loc="upper left", frameon=True, fontsize=8.5)
    _style_ax(ax_cal)

    ax_hist.set_xlabel("Predicted Sepsis Probability")
    ax_hist.set_ylabel("Count")
    ax_hist.set_xlim(0.0, 1.0)
    _style_ax(ax_hist)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_sensitivity_vs_alert_rate(
    runs: Dict[str, Dict[str, np.ndarray]],
    output_path: Path,
    prob_key: str = "test_prob_cal",
) -> None:
    alert_grid = np.array([0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20])
    fig, ax = plt.subplots(figsize=(7, 5.2), dpi=160)

    for idx, (label, data) in enumerate(runs.items()):
        y = data["test_y"]
        p = data[prob_key]
        order = np.argsort(-p, kind="mergesort")
        n = len(y)
        n_pos = max(int(y.sum()), 1)
        sens_vals: List[float] = []
        for rate in alert_grid:
            k = max(1, int(round(rate * n)))
            tp = int(y[order[:k]].sum())
            sens_vals.append(tp / n_pos)
        ax.plot(
            alert_grid * 100.0,
            sens_vals,
            marker="o",
            linewidth=2.1,
            color=PALETTE[idx % len(PALETTE)],
            label=label,
        )

    ax.set_xlabel("Alert Budget (Alerts per 100 Patient-Hours)")
    ax.set_ylabel("Sensitivity (Recall)")
    ax.set_title("Detection Sensitivity at Fixed ICU Alert Rates")
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="lower right", frameon=True)
    _style_ax(ax)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_federated_rounds(
    run_log_paths: Dict[str, Path],
    output_path: Path,
) -> None:
    plotted = False
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=160)

    for idx, (label, log_path) in enumerate(run_log_paths.items()):
        if not log_path.exists():
            continue
        rounds, aurocs, auprcs = [], [], []
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("phase") == "evaluate":
                m = rec.get("metrics", {})
                rounds.append(rec["round"])
                aurocs.append(m.get("val_auroc", float("nan")))
                auprcs.append(m.get("val_auprc", float("nan")))
        if not rounds:
            continue
        color = PALETTE[idx % len(PALETTE)]
        ax1.plot(rounds, aurocs, marker="o", linewidth=2.0, color=color, label=label)
        ax2.plot(rounds, auprcs, marker="o", linewidth=2.0, color=color, label=label)
        plotted = True

    if not plotted:
        plt.close(fig)
        return

    ax1.set_title("Federated Validation AUROC per Round")
    ax1.set_xlabel("Communication Round")
    ax1.set_ylabel("AUROC")
    ax1.legend(frameon=True)
    _style_ax(ax1)

    ax2.set_title("Federated Validation AUPRC per Round")
    ax2.set_xlabel("Communication Round")
    ax2.set_ylabel("AUPRC")
    ax2.legend(frameon=True)
    _style_ax(ax2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_kg_attention_importance(
    attn_weights: np.ndarray,
    output_path: Path,
    top_k: int = 15,
    node_names: Optional[List[str]] = None,
    y_true: Optional[np.ndarray] = None,
    title: str = "Clinical Knowledge-Graph Cross-Attention Importance",
) -> None:
    """Plot overall mean attention alongside sepsis-specific attention lift."""
    names = node_names or KG_NODE_NAMES
    mean_w = attn_weights.mean(axis=0)
    order = np.argsort(-mean_w)[:top_k][::-1]

    if y_true is not None and len(np.unique(y_true)) > 1:
        pos_mask = y_true.astype(bool)
        lift = attn_weights[pos_mask].mean(axis=0) - attn_weights[~pos_mask].mean(axis=0)
        lift_order = np.argsort(-np.abs(lift))[:top_k][::-1]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.8), dpi=160)
        ax1.barh([names[i] for i in order], mean_w[order], color="#2ca02c", alpha=0.88)
        ax1.set_xlabel("Mean Cross-Attention Weight (All Hours)")
        ax1.set_title("Overall Attention Weight")
        _style_ax(ax1)

        colors = ["#d62728" if lift[i] > 0 else "#1f77b4" for i in lift_order]
        ax2.barh([names[i] for i in lift_order], lift[lift_order], color=colors, alpha=0.88)
        ax2.axvline(0.0, color="#444444", linewidth=1.0)
        ax2.set_xlabel("Attention Lift (Septic − Non-Septic)")
        ax2.set_title("Sepsis-Specific Attention Shift")
        _style_ax(ax2)

        fig.suptitle(title, fontsize=12.5, fontweight="bold")
    else:
        fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=160)
        ax.barh([names[i] for i in order], mean_w[order], color="#2ca02c", alpha=0.88)
        ax.set_xlabel("Mean Cross-Attention Weight")
        ax.set_title(title)
        _style_ax(ax)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
