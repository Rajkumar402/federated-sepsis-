# Model Card — `sepsis-fed`

## Model Overview
- **Task:** Hourly binary early-warning prediction of sepsis within a **6-hour horizon** from a causal 24-hour ICU time series (`40` clinical variables + optional binary observation masks + optional causal `Δt` staleness channels).
- **Architecture:** Temporal Transformer encoder fused via patient-conditioned cross-attention with a **41-node relation-aware clinical knowledge graph** (`torch_rgat`, 6 typed clinical relation categories + self-loops).
- **Training Paradigms:** Centralized baseline, tabular baselines (`LogisticRegression` / `HistGBDT` / `XGBoost`), Standard Federated (`FedAvg`), Federated + KG (`FedProx`), optional First-Order MAML (`FOMAML`), and optional client-level Gaussian Differential Privacy (`DP`).

## Intended Use
- **Intended for:** Academic research, portfolio benchmarking, methodological exploration of federated learning + medical knowledge graphs, and educational demonstrations of clinical ML evaluation (calibration, alert budgets, PhysioNet Utility Score, subgroup auditing).
- **NOT intended for:** Live clinical decision-making, bedside diagnosis, patient triage without clinician oversight, or any regulated medical-device use.

## Data Provenance & Partitioning
- **Primary real benchmark:** Public **PhysioNet/CinC Challenge 2019** training corpus (`training_setA` and `training_setB`, 40,336 total ICU stays across two hospital systems). Current documented run (`results_physionet_v2`) used a **3,000-patient subset** (`1,500` from A + `1,500` from B) split into 3 simulated non-overlapping hospital partitions.
- **Synthetic demo:** Generated `.psv` fixtures used strictly for pipeline verification and smoke testing — **never** reported as clinical performance.
- **Leakage controls:** Patient-level hospital assignment, stratified patient-level `train`/`val`/`test` splits, strictly causal forward-fill (`ffill`, never `bfill`), train-only imputation/scaling, and automated causality tests (`tests/test_pipeline.py`).

## Evaluation Metrics
- **Discrimination:** AUROC & AUPRC with **patient-clustered 95% bootstrap confidence intervals** (fallback to hour-level if `test_pid` is absent).
- **Clinical Utility:** Official **PhysioNet 2019 normalized Utility Score** (threshold tuned strictly on validation data).
- **Calibration:** Brier score, Expected Calibration Error (ECE), reliability curves with global and privacy-preserving per-hospital local temperature scaling.
- **Operational Burden:** Sensitivity and PPV at fixed hourly alert budgets (`1%`, `2%`, `5%`, `10%` alerts per 100 patient-hours).
- **Fairness:** Subgroup audit (`eval/fairness.py`) across `Age` (`<50`, `50-69`, `>=70`), `Gender`, and `Unit1`/`Unit2`.

## Limitations & Privacy Notes
- Simulated hospital partitions approximate—but do not replicate—real inter-hospital EHR heterogeneity, coding drift, or operational latency.
- `FedAvg` / `FedProx` **without** `--dp-noise-mult > 0` shares raw weight updates and is **not** mathematically differentially private. Enabling `--dp-noise-mult` adds client-level L2-clipped Gaussian noise with RDP-estimated `(ε, δ)` tracking, though production deployment also requires secure aggregation and formal legal/ethics review.
- Published paper results (`AUC = 0.956`, Chang 2026, arXiv:2603.15651) on MIMIC-IV/eICU are external literature references and **not** measurements from this repository.
