"""Clinical sepsis evaluation metrics and post-hoc calibration helpers.

Deliberately focuses on clinically meaningful minority-class metrics rather
than accuracy:
  - AUROC (area under the ROC curve)
  - AUPRC (average precision / area under the precision-recall curve)
  - Brier score & Expected Calibration Error (ECE)
  - Sensitivity (recall), precision (PPV), and alerts per 100 patient-hours
    at fixed ICU alert rates (default: 1%, 2%, 5%, 10%)
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from config import DEFAULT_ALERT_RATES


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    z = np.clip(logits.astype(np.float64), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_temperature_scaling(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    fit_bias: bool = True,
) -> Dict[str, float]:
    """Fit post-hoc temperature scaling (and optional intercept) on val logits.

    Uses Newton/L-BFGS optimization in pure NumPy/SciPy (falling back to a fine
    grid search if SciPy is unavailable) strictly on the validation set.
    """
    logits = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_labels, dtype=np.float64)

    def nll(params: np.ndarray) -> float:
        temp = float(np.exp(np.clip(params[0], -3.0, 3.0)))
        bias = float(params[1]) if fit_bias else 0.0
        z = logits / temp + bias
        # Stable BCE with logits
        loss = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
        return float(loss.mean())

    try:
        from scipy.optimize import minimize

        init = np.array([0.0, 0.0]) if fit_bias else np.array([0.0])
        res = minimize(nll, init, method="Nelder-Mead")
        temp = float(np.exp(np.clip(res.x[0], -3.0, 3.0)))
        bias = float(res.x[1]) if fit_bias else 0.0
    except Exception:
        # Lightweight grid fallback
        best = (float("inf"), 1.0, 0.0)
        for log_t in np.linspace(-1.5, 1.5, 31):
            biases = np.linspace(-2.5, 2.5, 21) if fit_bias else [0.0]
            for b in biases:
                val = nll(np.array([log_t, b]))
                if val < best[0]:
                    best = (val, float(np.exp(log_t)), float(b))
        _, temp, bias = best

    return {"temperature": temp, "bias": bias}


def apply_temperature_scaling(
    logits: np.ndarray,
    calib_params: Dict[str, float],
) -> np.ndarray:
    """Apply validation-fitted temperature (and optional bias) to test logits."""
    temp = max(float(calib_params.get("temperature", 1.0)), 1e-6)
    bias = float(calib_params.get("bias", 0.0))
    return sigmoid(np.asarray(logits, dtype=np.float64) / temp + bias)


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute uniform-bin Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(y_prob[mask].mean())
            avg_acc = float(y_true[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def calibration_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mean_predicted_prob, observed_positive_rate, bin_counts)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    mean_pred: List[float] = []
    obs_rate: List[float] = []
    counts: List[int] = []

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_pred.append(float(y_prob[mask].mean()))
            obs_rate.append(float(y_true[mask].mean()))
            counts.append(cnt)
    return np.asarray(mean_pred), np.asarray(obs_rate), np.asarray(counts)


def sensitivity_at_alert_rates(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    alert_rates: Iterable[float] = DEFAULT_ALERT_RATES,
) -> Dict[str, Dict[str, float]]:
    """Compute detection sensitivity & PPV at fixed hourly alert budgets."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n = len(y_true)
    n_pos = int(y_true.sum())
    n_neg = n - n_pos

    results: Dict[str, Dict[str, float]] = {}
    for rate in alert_rates:
        # Select exactly the top-k highest-risk patient-hours to avoid ties
        # distorting the target alert budget.
        k = max(1, int(round(rate * n)))
        order = np.argsort(-y_prob, kind="mergesort")
        top_idx = order[:k]
        preds = np.zeros(n, dtype=np.int64)
        preds[top_idx] = 1

        threshold = float(y_prob[top_idx[-1]])
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fp = int(((preds == 1) & (y_true == 0)).sum())
        tn = int(((preds == 0) & (y_true == 0)).sum())

        sens = tp / n_pos if n_pos > 0 else float("nan")
        spec = tn / n_neg if n_neg > 0 else float("nan")
        ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        actual_rate = (tp + fp) / max(n, 1)

        key = f"{rate * 100:.0f}%"
        results[key] = {
            "target_alert_rate": float(rate),
            "actual_alert_rate": float(actual_rate),
            "alerts_per_100_patient_hours": float(actual_rate * 100.0),
            "threshold": threshold,
            "sensitivity": float(sens),
            "specificity": float(spec),
            "precision": float(ppv),
            "tp": tp,
            "fp": fp,
        }
    return results


def compute_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    alert_rates: Iterable[float] = DEFAULT_ALERT_RATES,
    n_bins: int = 10,
) -> Dict[str, object]:
    """Compute the full suite of discrimination, calibration, and alert metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    unique_classes = np.unique(y_true)

    auroc = float(roc_auc_score(y_true, y_prob)) if len(unique_classes) > 1 else float("nan")
    auprc = float(average_precision_score(y_true, y_prob)) if len(unique_classes) > 1 else float("nan")
    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_ece(y_true, y_prob, n_bins=n_bins)
    alert_metrics = sensitivity_at_alert_rates(y_true, y_prob, alert_rates=alert_rates)

    return {
        "n_samples": int(len(y_true)),
        "prevalence": float(y_true.mean()) if len(y_true) > 0 else float("nan"),
        "auroc": auroc,
        "auprc": auprc,
        "brier": brier,
        "ece": ece,
        "alert_operating_points": alert_metrics,
    }


def compute_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Return ROC and Precision-Recall curve arrays."""
    fpr, tpr, roc_thresh = roc_curve(y_true, y_prob)
    prec, rec, pr_thresh = precision_recall_curve(y_true, y_prob)
    return {
        "fpr": fpr,
        "tpr": tpr,
        "roc_thresholds": roc_thresh,
        "precision": prec,
        "recall": rec,
        "pr_thresholds": pr_thresh,
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: np.ndarray | None = None,
    n_bootstrap: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Bootstrap 95% CIs for AUROC and AUPRC.

    Uses **patient-clustered bootstrap** when `patient_ids` are provided (correct
    for correlated hourly ICU observations from the same stay), and falls back
    to hour-level stratified bootstrap otherwise.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    rng = np.random.default_rng(seed)

    aurocs: List[float] = []
    auprcs: List[float] = []

    if patient_ids is not None and len(patient_ids) == len(y_true):
        pids = np.asarray(patient_ids)
        unique_pids = np.unique(pids)
        pid_to_idx = {pid: np.where(pids == pid)[0] for pid in unique_pids}
        pos_pids = np.array([pid for pid in unique_pids if (y_true[pid_to_idx[pid]] > 0).any()])
        neg_pids = np.array([pid for pid in unique_pids if not (y_true[pid_to_idx[pid]] > 0).any()])
        if len(pos_pids) == 0 or len(neg_pids) == 0:
            nan_ci = {"low": float("nan"), "high": float("nan")}
            return {"auroc": nan_ci, "auprc": nan_ci, "method": "patient_clustered"}

        for _ in range(n_bootstrap):
            sampled_pos = rng.choice(pos_pids, size=len(pos_pids), replace=True)
            sampled_neg = rng.choice(neg_pids, size=len(neg_pids), replace=True)
            idx = np.concatenate([pid_to_idx[p] for p in np.concatenate([sampled_pos, sampled_neg])])
            yb = y_true[idx]
            pb = y_prob[idx]
            aurocs.append(float(roc_auc_score(yb, pb)))
            auprcs.append(float(average_precision_score(yb, pb)))
        method = "patient_clustered"
    else:
        pos_idx = np.where(y_true == 1)[0]
        neg_idx = np.where(y_true == 0)[0]
        if len(pos_idx) == 0 or len(neg_idx) == 0:
            nan_ci = {"low": float("nan"), "high": float("nan")}
            return {"auroc": nan_ci, "auprc": nan_ci, "method": "hour_stratified"}

        for _ in range(n_bootstrap):
            idx_p = rng.choice(pos_idx, size=len(pos_idx), replace=True)
            idx_n = rng.choice(neg_idx, size=len(neg_idx), replace=True)
            idx = np.concatenate([idx_p, idx_n])
            yb = y_true[idx]
            pb = y_prob[idx]
            aurocs.append(float(roc_auc_score(yb, pb)))
            auprcs.append(float(average_precision_score(yb, pb)))
        method = "hour_stratified"

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    return {
        "method": method,
        "auroc": {"low": float(np.percentile(aurocs, lo_q)), "high": float(np.percentile(aurocs, hi_q))},
        "auprc": {"low": float(np.percentile(auprcs, lo_q)), "high": float(np.percentile(auprcs, hi_q))},
    }


def _patient_utility_contributions(
    labels: np.ndarray,
    preds: np.ndarray,
    dt_early: int = -12,
    dt_optimal: int = -6,
    dt_late: int = 3,
    max_u_tp: float = 1.0,
    min_u_fn: float = -2.0,
    u_fp: float = -0.05,
) -> float:
    """Official PhysioNet/CinC Challenge 2019 per-patient utility function.

    Reference: Reyna et al., *Early Prediction of Sepsis from Clinical Data:
    The PhysioNet/Computing in Cardiology Challenge 2019*, Critical Care Medicine 2020.
    """
    n = len(labels)
    pos = np.where(labels > 0)[0]
    is_septic = len(pos) > 0
    # In PhysioNet 2019 labels, SepsisLabel switches to 1 at t_sepsis - 6
    t_sepsis = int(pos[0]) + 6 if is_septic else 0

    m_1 = max_u_tp / (dt_optimal - dt_early)
    b_1 = -m_1 * dt_early
    m_2 = -max_u_tp / (dt_late - dt_optimal)
    b_2 = -m_2 * dt_late
    m_3 = min_u_fn / (dt_late - dt_optimal)
    b_3 = -m_3 * dt_optimal

    u_total = 0.0
    for t in range(n):
        if is_septic:
            dt = t - t_sepsis
            if preds[t] == 1:
                if dt_early <= dt <= dt_optimal:
                    u_total += m_1 * dt + b_1
                elif dt_optimal < dt <= dt_late:
                    u_total += m_2 * dt + b_2
                else:
                    u_total += u_fp
            else:
                if dt_optimal < dt <= dt_late:
                    u_total += m_3 * dt + b_3
        else:
            if preds[t] == 1:
                u_total += u_fp
    return float(u_total)


def compute_physionet_utility_score(
    y_true: np.ndarray,
    y_pred_binary: np.ndarray,
    patient_ids: np.ndarray,
    hours: np.ndarray | None = None,
) -> float:
    """Normalized official PhysioNet 2019 clinical utility score.

    Returns 1.0 for perfect optimal early alerts, 0.0 for all-negative inaction,
    and negative values when false alarms/missed sepsis outweigh early detections.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred_binary, dtype=np.int64)
    pids = np.asarray(patient_ids)

    u_obs = 0.0
    u_inaction = 0.0
    u_best = 0.0

    for pid in np.unique(pids):
        idx = np.where(pids == pid)[0]
        if hours is not None:
            order = np.argsort(hours[idx], kind="mergesort")
            idx = idx[order]
        lbl = y_true[idx]
        prd = y_pred[idx]

        n = len(lbl)
        zeros = np.zeros(n, dtype=np.int64)
        best = zeros.copy()
        pos = np.where(lbl > 0)[0]
        if len(pos) > 0:
            t_sepsis = int(pos[0]) + 6
            start = max(0, t_sepsis - 12)
            end = min(n, t_sepsis + 4)  # inclusive through t_sepsis + 3
            best[start:end] = 1

        u_obs += _patient_utility_contributions(lbl, prd)
        u_inaction += _patient_utility_contributions(lbl, zeros)
        u_best += _patient_utility_contributions(lbl, best)

    denom = u_best - u_inaction
    if abs(denom) < 1e-12:
        return 0.0
    return float((u_obs - u_inaction) / denom)


def best_utility_threshold(
    val_y: np.ndarray,
    val_prob: np.ndarray,
    val_pids: np.ndarray,
    val_hours: np.ndarray | None = None,
    grid: Iterable[float] = (0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50),
) -> Tuple[float, float]:
    """Select the binary alert threshold maximizing PhysioNet utility on validation."""
    best_t = 0.05
    best_u = -1e9
    for t in grid:
        u = compute_physionet_utility_score(val_y, (val_prob >= t).astype(np.int64), val_pids, val_hours)
        if u > best_u:
            best_u = u
            best_t = float(t)
    return best_t, float(best_u)
