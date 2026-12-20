"""Interactive Streamlit Clinical Explorer for sepsis-fed.

Lets clinicians, reviewers, or interviewers pick a held-out ICU patient stay,
scrub an hour slider from admission to discharge, compare calibrated 6-hour
sepsis risk curves across trained models, inspect vitals/labs, and see the top
knowledge-graph biomarkers driving the alert at that hour.

Run:
    pip install streamlit
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from config import FEATURE_TO_IDX, KG_NODE_NAMES
from federated.utils import load_all_hospitals, load_metadata

st.set_page_config(page_title="Sepsis-Fed Clinical Explorer", layout="wide")


def _find_result_dirs() -> List[Path]:
    root = Path(__file__).resolve().parent
    return sorted(
        [d for d in root.glob("results*") if d.is_dir() and any(d.glob("*/predictions.npz"))]
    )


@st.cache_data
def _load_bundle(data_dir_str: str, res_dir_str: str):
    data_dir = Path(data_dir_str)
    res_dir = Path(res_dir_str)
    hospitals = load_all_hospitals(data_dir)
    metadata = load_metadata(data_dir)

    # Concatenate test arrays with original unscaled key vitals/labs for readability
    key_feats = ["HR", "MAP", "O2Sat", "Resp", "Temp", "Lactate", "Creatinine", "WBC"]
    X_raw_parts, pid_parts, hour_parts, y_parts, hosp_parts = [], [], [], [], []
    for h_idx, h_data in enumerate(hospitals):
        scaler = metadata["hospitals"][f"hospital_{h_idx}"]["scaler"]
        mean = np.asarray(scaler["mean"], dtype=np.float32)
        std = np.asarray(scaler["std"], dtype=np.float32)
        x_last = h_data["X_test"][:, -1, :] * std[None, :] + mean[None, :]
        X_raw_parts.append(x_last[:, [FEATURE_TO_IDX[f] for f in key_feats]])
        pid_parts.append(h_data["pid_test"])
        hour_parts.append(h_data["hour_test"])
        y_parts.append(h_data["y_test"])
        hosp_parts.append(np.full(len(h_data["y_test"]), f"hospital_{h_idx}"))

    df = pd.DataFrame(np.concatenate(X_raw_parts, axis=0), columns=key_feats)
    df["pid"] = np.concatenate(pid_parts, axis=0)
    df["hour"] = np.concatenate(hour_parts, axis=0)
    df["label"] = np.concatenate(y_parts, axis=0)
    df["hospital"] = np.concatenate(hosp_parts, axis=0)

    models: Dict[str, Dict[str, np.ndarray]] = {}
    for run_dir in sorted(res_dir.iterdir()):
        pred_file = run_dir / "predictions.npz"
        if run_dir.is_dir() and pred_file.exists():
            with np.load(pred_file, allow_pickle=False) as npz:
                models[run_dir.name] = {
                    "prob": npz["test_prob_cal"],
                    "attn": npz["test_attn"] if "test_attn" in npz.files else None,
                }
    return df, models, key_feats


def main() -> None:
    st.title("Federated Sepsis Early-Warning — Clinical Explorer")
    st.caption(
        "Research & portfolio prototype (NOT a clinical diagnostic device). "
        "Shows calibrated 6-hour sepsis risk predictions and knowledge-graph attention drivers."
    )

    res_dirs = _find_result_dirs()
    if not res_dirs:
        st.error("No results directories with predictions found. Run `run_all.ps1` first.")
        return

    with st.sidebar:
        res_choice = st.selectbox("Results directory", [d.name for d in res_dirs])
        default_data = (
            "data/processed_physionet"
            if "physionet" in res_choice
            else "data/processed"
        )
        data_dir_str = st.text_input("Processed data directory", value=default_data)
        alert_thresh = st.slider("Alert probability threshold", 0.01, 0.50, 0.08, 0.01)
        septic_only = st.checkbox("Show septic stays only", value=True)

    df, models, key_feats = _load_bundle(data_dir_str, res_choice)
    p_stats = df.groupby(["pid", "hospital"])["label"].max().reset_index()
    if septic_only:
        p_stats = p_stats[p_stats["label"] == 1]
    if p_stats.empty:
        st.warning("No matching patients found.")
        return

    patient_options = [f"{r.pid} ({r.hospital})" for r in p_stats.itertuples()]
    selected_label = st.sidebar.selectbox("Select held-out test patient", patient_options)
    selected_pid = selected_label.split(" ")[0]

    sub_idx = np.where(df["pid"].to_numpy() == selected_pid)[0]
    order = np.argsort(df["hour"].to_numpy()[sub_idx])
    sub_idx = sub_idx[order]
    p_df = df.iloc[sub_idx].reset_index(drop=True)

    hour_vals = p_df["hour"].to_numpy()
    cur_pos = st.slider(
        "Inspect ICU Hour",
        0,
        len(p_df) - 1,
        max(0, int(np.argmax(p_df["label"].to_numpy())) if p_df["label"].max() > 0 else len(p_df) - 1),
    )
    cur_hour = int(hour_vals[cur_pos])

    # Top KPI row
    attn_model_name = next((k for k, v in models.items() if v["attn"] is not None and "fed_kg" in k), None)
    if attn_model_name is None:
        attn_model_name = next((k for k, v in models.items() if v["attn"] is not None), None)

    primary_model = attn_model_name or next(iter(models.keys()))
    cur_prob = float(models[primary_model]["prob"][sub_idx[cur_pos]])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patient / Hospital", f"{selected_pid} · {p_df.loc[cur_pos, 'hospital']}")
    c2.metric("ICU Hour", f"{cur_hour} h")
    c3.metric(f"Risk ({primary_model})", f"{cur_prob:.1%}", delta="ALERT" if cur_prob >= alert_thresh else "Below threshold")
    c4.metric("True 6h Sepsis Label", "POSITIVE (1)" if p_df.loc[cur_pos, "label"] == 1 else "Negative (0)")

    # Risk curve across stay
    left, right = st.columns([2, 1])
    with left:
        fig, ax = plt.subplots(figsize=(8, 3.8))
        for m_name, m_data in models.items():
            ax.plot(hour_vals, m_data["prob"][sub_idx], linewidth=2.0, label=m_name)
        ax.axhline(alert_thresh, color="#d62728", linestyle="--", linewidth=1.2, label=f"Threshold ({alert_thresh:.2f})")
        ax.axvline(cur_hour, color="#444444", linestyle=":", linewidth=1.3)
        pos_hours = hour_vals[p_df["label"].to_numpy() == 1]
        if len(pos_hours) > 0:
            ax.axvspan(pos_hours[0], pos_hours[-1], color="#d62728", alpha=0.12, label="True 6h sepsis window")
        ax.set_xlabel("ICU Length of Stay (hours)")
        ax.set_ylabel("Calibrated Sepsis Probability")
        ax.set_ylim(0.0, max(0.25, min(1.0, float(max(m["prob"][sub_idx].max() for m in models.values())) * 1.15)))
        ax.legend(fontsize=8, frameon=True)
        ax.grid(True, alpha=0.35, linestyle="--")
        st.pyplot(fig, clear_figure=True)

    with right:
        st.subheader("Top KG Attention Drivers")
        if attn_model_name is not None:
            attn_vec = models[attn_model_name]["attn"][sub_idx[cur_pos]]
            top_idx = np.argsort(-attn_vec)[:10][::-1]
            fig2, ax2 = plt.subplots(figsize=(4.2, 3.8))
            ax2.barh([KG_NODE_NAMES[i] for i in top_idx], attn_vec[top_idx], color="#2ca02c")
            ax2.set_xlabel("Cross-Attention Weight")
            ax2.set_title(f"{attn_model_name} @ {cur_hour}h", fontsize=10)
            ax2.grid(True, axis="x", alpha=0.3, linestyle="--")
            st.pyplot(fig2, clear_figure=True)
        else:
            st.info("No model with saved KG attention weights found in this directory.")

    st.subheader("Patient Vitals & Labs Trajectory")
    st.line_chart(p_df.set_index("hour")[key_feats])


if __name__ == "__main__":
    main()
