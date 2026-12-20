"""Generate synthetic PhysioNet-2019-format .psv files with non-IID hospital shift.

This lets you run and verify the entire sepsis-fed pipeline (preprocessing,
knowledge graph, temporal transformer, cross-attention fusion, Flower federated
training, MAML adaptation, calibration, and plots) before downloading the real
PhysioNet/CinC Challenge 2019 dataset.

Synthetic records intentionally include:
  - Exact 41 PhysioNet 2019 pipe-delimited columns (8 vitals, 26 labs, 6 demo/admin, SepsisLabel)
  - Sparse lab sampling & occasional missing vitals (NaN) to mimic ICU EHR charts
  - Smooth physiological deterioration prior to sepsis onset (with SepsisLabel=1 starting 6h early)
  - Hard-negative transient vitals/lab fluctuations in non-septic patients
  - Non-IID domain shifts across hospitals (age mix, baseline bias, unit mix, sepsis prevalence)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

# Allow running directly as `python data/generate_synthetic.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    ALL_COLUMNS,
    DATA_RAW_DIR,
    DEFAULT_LEAD_TIME_HOURS,
    DEFAULT_NUM_HOSPITALS,
    DEMOGRAPHIC_FEATURES,
    FEATURE_NAMES,
    FEATURE_TO_IDX,
    LAB_FEATURES,
    PHYSIOLOGIC_BASELINES,
    PHYSIOLOGIC_STDS,
    TARGET_COL,
    VITAL_FEATURES,
)


# Directional clinical shift (in standard-deviation units) as sepsis approaches.
# Reflects Sepsis-3 / SIRS / qSOFA physiology so the medical KG learns real signal.
SEPSIS_DRIFT_SIGMA: Dict[str, float] = {
    "HR": 1.6,
    "O2Sat": -1.2,
    "Temp": 1.3,
    "SBP": -1.4,
    "MAP": -1.5,
    "DBP": -1.1,
    "Resp": 1.6,
    "EtCO2": -0.7,
    "BaseExcess": -1.3,
    "HCO3": -1.2,
    "FiO2": 1.1,
    "pH": -1.1,
    "PaCO2": -0.5,
    "SaO2": -1.0,
    "AST": 0.9,
    "BUN": 1.1,
    "Alkalinephos": 0.7,
    "Calcium": -0.6,
    "Chloride": 0.3,
    "Creatinine": 1.4,
    "Bilirubin_direct": 0.8,
    "Glucose": 1.0,
    "Lactate": 2.0,
    "Magnesium": -0.3,
    "Phosphate": 0.4,
    "Potassium": 0.6,
    "Bilirubin_total": 1.1,
    "TroponinI": 0.6,
    "Hct": -0.4,
    "Hgb": -0.4,
    "PTT": 0.9,
    "WBC": 1.5,
    "Fibrinogen": -0.7,
    "Platelets": -1.2,
}

# Distinct hospital profiles to simulate realistic multi-center non-IID shifts.
HOSPITAL_PROFILES: List[Dict[str, float]] = [
    {
        "name": "hospital_0",
        "sepsis_rate": 0.08,
        "age_shift": -4.0,
        "hr_shift": 0.0,
        "map_shift": 2.0,
        "lactate_shift": -0.1,
        "micu_prob": 0.65,
        "lab_obs_prob": 0.22,
        "drift_scale": 1.00,
    },
    {
        "name": "hospital_1",
        "sepsis_rate": 0.13,
        "age_shift": 6.0,
        "hr_shift": 5.0,
        "map_shift": -4.0,
        "lactate_shift": 0.25,
        "micu_prob": 0.40,
        "lab_obs_prob": 0.18,
        "drift_scale": 0.90,
    },
    {
        "name": "hospital_2",
        "sepsis_rate": 0.10,
        "age_shift": 1.0,
        "hr_shift": -3.0,
        "map_shift": -1.5,
        "lactate_shift": 0.10,
        "micu_prob": 0.55,
        "lab_obs_prob": 0.28,
        "drift_scale": 1.10,
    },
    {
        "name": "hospital_3",
        "sepsis_rate": 0.16,
        "age_shift": 8.0,
        "hr_shift": 3.0,
        "map_shift": -6.0,
        "lactate_shift": 0.35,
        "micu_prob": 0.75,
        "lab_obs_prob": 0.20,
        "drift_scale": 0.85,
    },
]


def _simulate_patient(
    rng: np.random.Generator,
    profile: Dict[str, float],
    lead_time_hours: int,
    min_hours: int = 18,
    max_hours: int = 72,
) -> pd.DataFrame:
    """Simulate a single ICU patient stay as a PhysioNet-2019 DataFrame."""
    n_hours = int(rng.integers(min_hours, max_hours + 1))
    is_septic = rng.random() < profile["sepsis_rate"]

    # Base mean/std arrays
    base = np.array([PHYSIOLOGIC_BASELINES[f] for f in FEATURE_NAMES], dtype=np.float64)
    std = np.array([PHYSIOLOGIC_STDS[f] for f in FEATURE_NAMES], dtype=np.float64)

    # Apply hospital-level domain shift
    base[FEATURE_TO_IDX["Age"]] += profile["age_shift"]
    base[FEATURE_TO_IDX["HR"]] += profile["hr_shift"]
    base[FEATURE_TO_IDX["MAP"]] += profile["map_shift"]
    base[FEATURE_TO_IDX["SBP"]] += profile["map_shift"] * 1.2
    base[FEATURE_TO_IDX["Lactate"]] += profile["lactate_shift"]

    # Patient-specific latent baseline (random intercept)
    data = np.zeros((n_hours, len(FEATURE_NAMES)), dtype=np.float64)
    patient_offset = rng.normal(0.0, 0.55, size=len(FEATURE_NAMES))

    # Time-varying vitals & labs: AR(1) process with mild correlated noise
    drift_vec = np.array(
        [SEPSIS_DRIFT_SIGMA.get(f, 0.0) * profile["drift_scale"] for f in FEATURE_NAMES],
        dtype=np.float64,
    )

    labels = np.zeros(n_hours, dtype=np.int64)
    sepsis_onset = -1
    if is_septic:
        # Ensure patient has pre-sepsis baseline hours before onset
        low = min(max(lead_time_hours + 6, 8), n_hours - 2)
        sepsis_onset = int(rng.integers(low, n_hours))
        label_start = max(0, sepsis_onset - lead_time_hours)
        labels[label_start:] = 1

    # Hard negative: some non-septic patients experience transient distress (e.g., pain/fever)
    has_mimic_event = (not is_septic) and (rng.random() < 0.25)
    mimic_center = int(rng.integers(4, max(5, n_hours - 3))) if has_mimic_event else -1

    # Correlated shared latent severity factor
    shared_state = 0.0
    prev = base + patient_offset * std
    for t in range(n_hours):
        # Smooth AR(1) drift back toward patient baseline
        shared_state = 0.75 * shared_state + rng.normal(0.0, 0.22)
        noise = rng.normal(0.0, 0.42, size=len(FEATURE_NAMES))

        severity = 0.0
        if is_septic:
            # Ramp smoothly starting ~10h before onset
            hours_to_onset = sepsis_onset - t
            if hours_to_onset <= 10:
                progress = np.clip((10.0 - hours_to_onset) / 10.0, 0.0, 1.35)
                # Patient heterogeneity: some septic presentations are subtler
                severity = progress * (0.75 + 0.50 * (t >= sepsis_onset - lead_time_hours))
        elif has_mimic_event:
            dist = abs(t - mimic_center)
            if dist <= 3:
                severity = 0.65 * np.exp(-0.4 * dist)

        # Mild patient-to-patient variation in which organ system fails first
        target = (
            base
            + patient_offset * std
            + (severity * drift_vec + 0.15 * shared_state * np.sign(drift_vec)) * std
        )
        curr = 0.65 * prev + 0.35 * target + noise * std
        prev = curr
        data[t] = curr

    # Keep physiologic values in plausible ranges
    clamp_bounds = {
        "HR": (35.0, 200.0),
        "O2Sat": (65.0, 100.0),
        "Temp": (34.0, 41.5),
        "SBP": (55.0, 220.0),
        "MAP": (35.0, 150.0),
        "DBP": (25.0, 130.0),
        "Resp": (6.0, 48.0),
        "EtCO2": (15.0, 75.0),
        "FiO2": (0.21, 1.0),
        "pH": (6.95, 7.65),
        "SaO2": (60.0, 100.0),
        "Lactate": (0.3, 18.0),
        "Creatinine": (0.2, 10.0),
        "WBC": (0.5, 45.0),
        "Platelets": (15.0, 700.0),
        "Glucose": (40.0, 500.0),
        "Bilirubin_total": (0.1, 20.0),
        "Bilirubin_direct": (0.05, 12.0),
        "Hct": (18.0, 60.0),
        "Hgb": (6.0, 20.0),
        "TroponinI": (0.01, 20.0),
        "PTT": (15.0, 120.0),
        "Fibrinogen": (50.0, 900.0),
    }
    for feat, (lo, hi) in clamp_bounds.items():
        idx = FEATURE_TO_IDX[feat]
        data[:, idx] = np.clip(data[:, idx], lo, hi)

    # Set static demographics / administrative features
    age = float(np.clip(rng.normal(61.0 + profile["age_shift"], 15.0), 18.0, 100.0))
    gender = float(rng.integers(0, 2))
    unit1 = float(rng.random() < profile["micu_prob"])
    unit2 = 1.0 - unit1
    hosp_adm_time = float(np.round(-rng.exponential(28.0) - 0.5, 2))
    data[:, FEATURE_TO_IDX["Age"]] = np.round(age, 2)
    data[:, FEATURE_TO_IDX["Gender"]] = gender
    data[:, FEATURE_TO_IDX["Unit1"]] = unit1
    data[:, FEATURE_TO_IDX["Unit2"]] = unit2
    data[:, FEATURE_TO_IDX["HospAdmTime"]] = hosp_adm_time
    data[:, FEATURE_TO_IDX["ICULOS"]] = np.arange(1, n_hours + 1, dtype=np.float64)

    # Apply realistic missingness: vitals mostly present, labs measured intermittently
    for feat in VITAL_FEATURES:
        idx = FEATURE_TO_IDX[feat]
        miss_prob = 0.08 if feat != "EtCO2" else 0.72
        mask = rng.random(n_hours) < miss_prob
        if mask.all():
            mask[0] = False
        data[mask, idx] = np.nan

    for feat in LAB_FEATURES:
        idx = FEATURE_TO_IDX[feat]
        obs_prob = profile["lab_obs_prob"]
        # Clinicians order labs slightly more often as sepsis worsens
        probs = obs_prob + (0.18 * labels if is_septic else 0.0)
        mask = rng.random(n_hours) >= probs
        data[mask, idx] = np.nan

    # Occasionally leave Unit1/Unit2 missing like PhysioNet
    if rng.random() < 0.15:
        data[:, FEATURE_TO_IDX["Unit1"]] = np.nan
        data[:, FEATURE_TO_IDX["Unit2"]] = np.nan

    # Round numerical values nicely for readable .psv files
    df = pd.DataFrame(data, columns=FEATURE_NAMES)
    for col in FEATURE_NAMES:
        if col not in DEMOGRAPHIC_FEATURES:
            df[col] = df[col].round(2)
    df[TARGET_COL] = labels
    return df[ALL_COLUMNS]


def generate_dataset(
    output_dir: Path,
    patients_per_hospital: int = 300,
    num_hospitals: int = DEFAULT_NUM_HOSPITALS,
    lead_time_hours: int = DEFAULT_LEAD_TIME_HOURS,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    global_idx = 0
    for h in range(num_hospitals):
        profile = HOSPITAL_PROFILES[h % len(HOSPITAL_PROFILES)].copy()
        hosp_name = f"hospital_{h}"
        hosp_dir = output_dir / hosp_name
        hosp_dir.mkdir(parents=True, exist_ok=True)

        septic_count = 0
        total_rows = 0
        pos_rows = 0
        for _ in range(patients_per_hospital):
            df = _simulate_patient(rng, profile, lead_time_hours=lead_time_hours)
            file_path = hosp_dir / f"p{global_idx:06d}.psv"
            df.to_csv(file_path, sep="|", index=False, na_rep="NaN")
            global_idx += 1
            total_rows += len(df)
            p_pos = int(df[TARGET_COL].sum())
            pos_rows += p_pos
            if p_pos > 0:
                septic_count += 1

        print(
            f"[{hosp_name}] wrote {patients_per_hospital} patients | "
            f"septic={septic_count} ({septic_count / patients_per_hospital:.1%}) | "
            f"rows={total_rows} | positive_hours={pos_rows} ({pos_rows / total_rows:.2%})"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic PhysioNet-2019-format .psv files for 3+ hospitals."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_RAW_DIR,
        help="Directory where hospital_*/pXXXXXX.psv folders will be written.",
    )
    parser.add_argument(
        "--patients-per-hospital",
        type=int,
        default=300,
        help="Number of synthetic patients per hospital partition.",
    )
    parser.add_argument(
        "--num-hospitals",
        type=int,
        default=DEFAULT_NUM_HOSPITALS,
        help="Number of non-overlapping hospital partitions to generate.",
    )
    parser.add_argument(
        "--lead-time-hours",
        type=int,
        default=DEFAULT_LEAD_TIME_HOURS,
        help="Hours before clinical onset where SepsisLabel switches to 1.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_dataset(
        output_dir=args.output_dir,
        patients_per_hospital=args.patients_per_hospital,
        num_hospitals=args.num_hospitals,
        lead_time_hours=args.lead_time_hours,
        seed=args.seed,
    )
