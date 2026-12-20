"""Shared schema, constants, and default paths for sepsis-fed."""

from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
KG_DIR = PROJECT_ROOT / "kg"
RESULTS_DIR = PROJECT_ROOT / "results"

# Exact PhysioNet/CinC Challenge 2019 feature ordering (40 clinical variables)
VITAL_FEATURES: List[str] = [
    "HR",
    "O2Sat",
    "Temp",
    "SBP",
    "MAP",
    "DBP",
    "Resp",
    "EtCO2",
]

LAB_FEATURES: List[str] = [
    "BaseExcess",
    "HCO3",
    "FiO2",
    "pH",
    "PaCO2",
    "SaO2",
    "AST",
    "BUN",
    "Alkalinephos",
    "Calcium",
    "Chloride",
    "Creatinine",
    "Bilirubin_direct",
    "Glucose",
    "Lactate",
    "Magnesium",
    "Phosphate",
    "Potassium",
    "Bilirubin_total",
    "TroponinI",
    "Hct",
    "Hgb",
    "PTT",
    "WBC",
    "Fibrinogen",
    "Platelets",
]

DEMOGRAPHIC_FEATURES: List[str] = [
    "Age",
    "Gender",
    "Unit1",
    "Unit2",
    "HospAdmTime",
    "ICULOS",
]

FEATURE_NAMES: List[str] = VITAL_FEATURES + LAB_FEATURES + DEMOGRAPHIC_FEATURES
TARGET_COL: str = "SepsisLabel"
ALL_COLUMNS: List[str] = FEATURE_NAMES + [TARGET_COL]
NUM_FEATURES: int = len(FEATURE_NAMES)  # 40

# Knowledge graph adds one explicit target/prototype node for Sepsis
SEPSIS_NODE_NAME: str = "Sepsis"
KG_NODE_NAMES: List[str] = FEATURE_NAMES + [SEPSIS_NODE_NAME]
NUM_KG_NODES: int = len(KG_NODE_NAMES)  # 41

FEATURE_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(FEATURE_NAMES)}
KG_NODE_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(KG_NODE_NAMES)}

NODE_GROUP_NAMES: List[str] = ["vital", "lab", "demographic", "outcome"]
NODE_GROUP_MAP: Dict[str, int] = {
    **{name: 0 for name in VITAL_FEATURES},
    **{name: 1 for name in LAB_FEATURES},
    **{name: 2 for name in DEMOGRAPHIC_FEATURES},
    SEPSIS_NODE_NAME: 3,
}

# Approximate healthy/baseline physiological reference values used only for
# realistic synthetic data generation and fallback documentation.
PHYSIOLOGIC_BASELINES: Dict[str, float] = {
    "HR": 82.0,
    "O2Sat": 97.5,
    "Temp": 36.8,
    "SBP": 120.0,
    "MAP": 83.0,
    "DBP": 67.0,
    "Resp": 16.5,
    "EtCO2": 36.0,
    "BaseExcess": 0.0,
    "HCO3": 24.0,
    "FiO2": 0.30,
    "pH": 7.40,
    "PaCO2": 40.0,
    "SaO2": 97.0,
    "AST": 26.0,
    "BUN": 15.0,
    "Alkalinephos": 78.0,
    "Calcium": 8.9,
    "Chloride": 103.0,
    "Creatinine": 0.95,
    "Bilirubin_direct": 0.15,
    "Glucose": 115.0,
    "Lactate": 1.3,
    "Magnesium": 2.0,
    "Phosphate": 3.4,
    "Potassium": 4.1,
    "Bilirubin_total": 0.65,
    "TroponinI": 0.03,
    "Hct": 38.0,
    "Hgb": 12.6,
    "PTT": 30.0,
    "WBC": 8.2,
    "Fibrinogen": 280.0,
    "Platelets": 230.0,
    "Age": 61.0,
    "Gender": 0.5,
    "Unit1": 0.5,
    "Unit2": 0.5,
    "HospAdmTime": -24.0,
    "ICULOS": 1.0,
}

PHYSIOLOGIC_STDS: Dict[str, float] = {
    "HR": 14.0,
    "O2Sat": 2.2,
    "Temp": 0.6,
    "SBP": 18.0,
    "MAP": 12.0,
    "DBP": 10.0,
    "Resp": 4.0,
    "EtCO2": 5.5,
    "BaseExcess": 3.2,
    "HCO3": 3.5,
    "FiO2": 0.15,
    "pH": 0.06,
    "PaCO2": 6.5,
    "SaO2": 2.5,
    "AST": 20.0,
    "BUN": 9.0,
    "Alkalinephos": 35.0,
    "Calcium": 0.6,
    "Chloride": 4.5,
    "Creatinine": 0.45,
    "Bilirubin_direct": 0.15,
    "Glucose": 32.0,
    "Lactate": 0.6,
    "Magnesium": 0.3,
    "Phosphate": 0.8,
    "Potassium": 0.45,
    "Bilirubin_total": 0.45,
    "TroponinI": 0.05,
    "Hct": 5.0,
    "Hgb": 1.8,
    "PTT": 7.0,
    "WBC": 3.2,
    "Fibrinogen": 80.0,
    "Platelets": 65.0,
    "Age": 15.0,
    "Gender": 0.5,
    "Unit1": 0.5,
    "Unit2": 0.5,
    "HospAdmTime": 36.0,
    "ICULOS": 1.0,
}

DEFAULT_WINDOW_SIZE = 24
DEFAULT_LEAD_TIME_HOURS = 6
DEFAULT_NUM_HOSPITALS = 3
DEFAULT_ALERT_RATES = (0.01, 0.02, 0.05, 0.10)
