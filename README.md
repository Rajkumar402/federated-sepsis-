# Federated Sepsis Early-Warning Model (`sepsis-fed`)

A research-grade portfolio implementation of privacy-preserving early sepsis prediction across simulated multi-center ICUs, combining three pillars:

1. **Federated Learning (`FedAvg` via Flower)** — hospitals collaborate on shared model weights without exchanging raw patient time series.
2. **Medical Knowledge Graph (GNN Encoder)** — encodes 40 PhysioNet clinical variables plus an explicit `Sepsis` prototype node with typed clinical relationships (Sepsis-3 / SOFA / SIRS markers, hemodynamic coupling, respiratory/acid-base balance, renal/metabolic, hepatic/coagulation, and demographic context).
3. **Temporal Transformer + Cross-Attention Fusion** — models hourly ICU trajectories over a causal 24-hour window (6-hour early-warning horizon) and queries patient-conditioned KG embeddings via multi-head cross-attention.

Includes an optional **First-Order MAML (`--maml`)** local adaptation step for fast per-hospital personalization.

> **Research Reference:** Inspired by Yue Chang (2026), *"A federated learning framework with knowledge graph and temporal transformer for early sepsis prediction in multi-center ICUs"* ([arXiv:2603.15651](https://arxiv.org/abs/2603.15651)), which reported **AUC = 0.956** on MIMIC-IV and eICU. This repository reproduces the core architecture and evaluation methodology on the **PhysioNet/CinC Challenge 2019** schema using simulated hospital partitions (plus a synthetic `.psv` generator for immediate end-to-end testing).

---

## Architecture

```mermaid
flowchart LR
    subgraph H0["Hospital 0 (Local Data)"]
        D0["24h Hourly Window\n(40 variables, causal ffill)"]
        T0["Temporal Transformer\n(PE + Self-Attention)"]
        K0["Medical KG Encoder\n(41 nodes, GATv2 / torch GAT)"]
        F0["Patient-Conditioned\nCross-Attention Fusion"]
        D0 --> T0 --> F0
        K0 --> F0
        D0 -. "Current hour gate" .-> F0
    end

    subgraph H1["Hospital 1 (Local Data)"]
        M1["Same Local Model\n(No Raw Data Shared)"]
    end

    subgraph H2["Hospital 2 (Local Data)"]
        M2["Same Local Model\n(No Raw Data Shared)"]
    end

    SRV["Flower FedAvg Server\n(Weighted Weight Aggregation\n+ Per-Round Logging)"]

    F0 -- "Weights Δθ₀" --> SRV
    M1 -- "Weights Δθ₁" --> SRV
    M2 -- "Weights Δθ₂" --> SRV
    SRV -- "Global Model θ" --> F0
    SRV -- "Global Model θ" --> M1
    SRV -- "Global Model θ" --> M2

    SRV --> EVAL["Clinical Evaluation\nAUROC | AUPRC | Brier | ECE\nSens @ Fixed Alert Rates\nROC / PR / Calibration Plots"]
```

---

## Project Structure

```text
sepsis-fed/
├── config.py                      # Exact 40 PhysioNet 2019 variables & defaults
├── requirements.txt
├── data/
│   ├── raw/                       # Drop PhysioNet .psv files here (or synthetic output)
│   ├── processed/                 # hospital_0..2.npz partitions + metadata.json
│   ├── generate_synthetic.py      # Realistic PhysioNet-2019-format .psv generator
│   └── preprocess.py              # Leakage-free causal ffill, scaling, 24h windows, 3-hospital split
├── kg/
│   └── build_kg.py                # 41-node curated clinical knowledge graph (.pt & .graphml)
├── models/
│   ├── temporal_transformer.py    # PositionalEncoding + TransformerEncoder + baseline classifier
│   ├── kg_encoder.py              # PyG GATv2Conv encoder (with pure-PyTorch fallback)
│   ├── fusion.py                  # Patient-conditioned Cross-Attention Fusion & factory
│   └── meta_learning.py           # Optional FOMAML inner-loop adaptation (--maml)
├── federated/
│   ├── utils.py                   # Datasets, loaders, BCE loss, train/eval loops, artifacts
│   ├── client.py                  # Flower NumPyClient (in-process or standalone TCP)
│   └── server.py                  # Flower FedAvg strategy + JSONL round logger
├── train_central.py               # Centralized baseline (--use-kg / --no-kg)
├── train_fed.py                   # Federated runner (fed_standard / fed_kg / fed_kg_maml)
├── eval/
│   ├── metrics.py                 # AUROC, AUPRC, Brier, ECE, temperature scaling, alert operating points
│   ├── plots.py                   # ROC, PR, calibration, alert-rate, FL rounds, KG attention plots
│   └── evaluate.py                # Head-to-head comparison table (CSV/JSON) + plot suite
└── results/                       # Saved checkpoints, predictions, round logs, and plots
```

---

## Dataset Notes (PhysioNet 2019)

- Each patient file is pipe-delimited (`.psv`) with **41 columns**: 8 vital signs, 26 lab values, 6 demographics/admin fields, and `SepsisLabel`.
- The public PhysioNet/CinC Challenge 2019 training release contains **40,336 patients** (`training_setA`: 20,336; `training_setB`: 20,000). The full challenge corpus including the hidden test set exceeded 60,000 patients.
- **Important 6-hour lead-time detail:** Raw PhysioNet 2019 `.psv` files **already** set `SepsisLabel = 1` starting 6 hours prior to clinical sepsis onset. Therefore, `data/preprocess.py` leaves `--apply-lead-time` **off by default** to avoid double-shifting. Only pass `--apply-lead-time` if your source files mark raw onset time without a lead-time shift.
- **Zero-leakage preprocessing:**
  - Patients are partitioned into non-overlapping hospitals first, then split into `train`/`val`/`test` **at the patient level** (stratified by patient sepsis status).
  - Missing values use **strictly forward fill (`ffill`)** within each patient — never backward fill (`bfill`).
  - Imputation medians and standardization parameters are fit **only on training splits** (`--norm-mode local` fits per hospital for federated realism; `--norm-mode global` pools train splits for a controlled ablation).

---

## Quickstart

### 1. Install Dependencies

```bash
cd sepsis-fed
pip install -r requirements.txt
```

> **Note:** On Windows CPU-only environments (or with `torch 2.16+`, where `torch.jit.script` was removed), `models/kg_encoder.py` automatically falls back to a mathematically equivalent pure-PyTorch weighted graph attention layer (`torch_gat`) so the entire pipeline still runs out of the box.

### 2. Prepare Data

**Option A — One-click improved synthetic benchmark** (re-preprocesses with binary observation masks, cosine LR decay, FedProx, bootstrap 95% CIs, per-hospital table, and sepsis-specific KG attention lift):

```powershell
.\run_all.ps1
```

**Option B — Real PhysioNet/CinC Challenge 2019 dataset** (`training_setA` + `training_setB`, 40,336 real ICU patients):

```powershell
# Download, preprocess with observation masks, train all 4 models, and evaluate:
.\run_all.ps1 -RealData

# Optional quick CPU subset test on 3,000 real patients first:
.\run_all.ps1 -RealData -MaxPatients 3000 -Rounds 8
```

Or run the real downloader manually:

```bash
python data/download_physionet.py --output-dir data/raw_physionet --sets A B
python data/preprocess.py --raw-dir data/raw_physionet --output-dir data/processed_physionet --num-hospitals 3 --norm-mode local --window-size 24 --stride 2
```

*(Use `--stride 1` on a GPU for full hourly training density; `--stride 2` speeds up CPU runs while val/test always evaluate at `stride=1`.)*

### 3. Build the Medical Knowledge Graph

```bash
python kg/build_kg.py
```

This creates `kg/sepsis_kg.pt` (and `kg/sepsis_kg.graphml` if `networkx` is installed).

### 4. Train All Configurations

```bash
# Centralized baseline (Temporal Transformer + KG)
python train_central.py --use-kg --epochs 20 --run-name centralized_kg

# Standard Federated Learning (FedAvg, Temporal Transformer only)
python train_fed.py --mode fed_standard --rounds 10 --local-epochs 2

# Federated + Medical Knowledge Graph (FedAvg + Cross-Attention Fusion)
python train_fed.py --mode fed_kg --rounds 10 --local-epochs 2

# Optional: Federated + KG + FOMAML local adaptation
python train_fed.py --mode fed_kg_maml --rounds 10 --local-epochs 2 --maml-inner-lr 0.01 --maml-eval-steps 3
```

> **Backend options:** `train_fed.py` defaults to `--backend inprocess` (executes the exact same `SepsisHospitalClient` objects and weighted FedAvg aggregation cleanly without requiring Ray). Pass `--backend flwr` to run `flwr.simulation.start_simulation`, or launch standalone networked processes in separate terminals:
>
> ```bash
> # Terminal 1 (Server)
> python -m federated.server --num-rounds 10 --min-clients 3 --server-address 127.0.0.1:8080
> # Terminals 2–4 (Hospitals 0, 1, 2)
> python -m federated.client --hospital-id 0 --use-kg --server-address 127.0.0.1:8080
> python -m federated.client --hospital-id 1 --use-kg --server-address 127.0.0.1:8080
> python -m federated.client --hospital-id 2 --use-kg --server-address 127.0.0.1:8080
> ```

### 5. Evaluate & Plot

```bash
python -m eval.evaluate --runs centralized_kg fed_standard fed_kg fed_kg_maml
```

Outputs:
- `results/comparison_summary.csv` and `comparison_summary.json`
- `results/plots/roc_comparison.png`
- `results/plots/pr_comparison.png`
- `results/plots/calibration_comparison.png`
- `results/plots/sensitivity_vs_alert_rate.png`
- `results/plots/federated_round_metrics.png`
- `results/plots/kg_attention_importance.png`

---

## Results

### Real PhysioNet 2019 Results (`training_setA + B`, 3,000-Patient Subset — `results_physionet_v2`)

Measured on **3,000 real ICU patients** (`1,500` from `training_setA` + `1,500` from `training_setB`), split into 3 non-overlapping simulated hospitals (`n_test_hours = 18,127`, `prevalence = 1.77%`, `~321` positive hours; CPU run with `torch_gat` fallback, binary observation masks = 80 channels, `d_model = 32`, 1 Transformer layer, `dropout = 0.25`, `weight_decay = 5e-3`, `lr = 5e-4`, `local_epochs = 1`, cosine LR decay, `--select-metric auroc`, validation temperature-scaled probabilities). *Random AUPRC baseline = `0.0177`.*

| Configuration | Test AUROC (95% CI) | Test AUPRC (95% CI) | Brier ↓ | ECE ↓ | Sens @ 1% | Sens @ 5% | PPV @ 5% | Sens @ 10% |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Centralized (Transformer + KG) | 0.7326 `[0.7046, 0.7605]` | 0.0608 `[0.0479, 0.0822]` | 0.0171 | **0.0014** | 0.0592 | 0.2118 | 0.0751 | 0.3427 |
| Standard Federated (`FedAvg`) | 0.7418 `[0.7126, 0.7696]` | **0.0997** `[0.0729, 0.1341]` | 0.0171 | 0.0015 | **0.1121** | 0.1900 | 0.0673 | 0.3084 |
| Federated + KG (`FedProx μ=0.05`) | **0.7697** `[0.7415, 0.7958]` | 0.0606 `[0.0504, 0.0735]` | 0.0171 | 0.0018 | 0.0623 | **0.2150** | **0.0762** | 0.3832 |
| Federated + KG + MAML | 0.7532 `[0.7250, 0.7827]` | 0.0592 `[0.0488, 0.0727]` | 0.0171 | 0.0016 | 0.0654 | 0.1900 | 0.0673 | **0.3988** |

**Key findings & engineering lessons from real PhysioNet 2019 experiments:**
- **Best overall AUROC — `Federated + KG (FedProx μ=0.05)` (`0.7697` `[0.7415, 0.7958]`):** Outperformed both `Centralized (Transformer + KG)` (`0.7326`, **+0.0371**) and `Standard Federated` (`0.7418`, **+0.0279**) without sharing raw patient data, while achieving the strongest per-hospital fairness on the hardest site (`hospital_2` AUROC **`0.7254`** vs. `0.5975` centralized and `0.6501` standard FL).
- **Strongest AUPRC — `Standard Federated` (`0.0997`, 5.6× random baseline)** and **best Sens@10% — `Federated + KG + MAML` (`0.3988`)**, with ultra-tight calibration across all models (`Brier = 0.0171`, `ECE = 0.0014–0.0018`).
- **Iteration lesson (checkpoint selection):** An earlier `pos_weight=sqrt` run using `--select-metric auprc` trapped `fed_kg` and `fed_kg_maml` at Round 2 (`0.6159`/`0.6295` test AUROC) due to noisy early-round AUPRC spikes on `~320` positive validation hours. Switching checkpoint selection to **`--select-metric auroc`** with `pos_weight=none` produced smooth, non-collapsing federated convergence and restored **`+0.15` AUROC** on `fed_kg`.
- **Explainability (`kg_attention_importance.png`):** Plotting **sepsis-specific attention lift** (`Septic − Non-Septic`) clearly separated true acute clinical signals (`pH`, `Glucose`, `FiO2`, `TroponinI`, `BaseExcess`, `Potassium`, `Age`, `Magnesium`) from static baseline demographics (`Gender` flips negative on septic hours).
- **Next accuracy lever:** Because this subset contains only `~226` septic patients (`1.77%` hourly test prevalence), scaling to more of the 40,336 real PhysioNet 2019 patients (ideally on a GPU) is the largest lever for tighter 95% CIs and higher AUROC/AUPRC.

#### Diagnostic Plots (`assets/` — copy from `results_physionet_v2/plots/`)

| Federated Convergence | ROC Comparison |
| :---: | :---: |
| ![Federated Validation Rounds](assets/federated_round_metrics.png) | ![ROC Comparison](assets/roc_comparison.png) |

| Calibration Reliability | KG Cross-Attention & Sepsis Lift |
| :---: | :---: |
| ![Calibration Curves](assets/calibration_comparison.png) | ![KG Attention Importance](assets/kg_attention_importance.png) |

### Synthetic Smoke-Test Results (Pipeline Verification Only — NOT Clinical Metrics)

Measured on 900 synthetic patients across 3 non-IID hospitals (`n_test_hours = 5,915`, `prevalence = 4.56%`, 270 positive hours; CPU run with `torch_gat` fallback, binary observation masks = 80 channels, cosine LR decay across rounds, `fedprox_mu = 0.01` on `fed_kg`, validation temperature-scaled probabilities):

| Configuration | Test AUROC (95% CI) | Test AUPRC (95% CI) | Brier ↓ | ECE ↓ | Sens @ 1% | Sens @ 5% | PPV @ 5% | Sens @ 10% |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Centralized (Transformer + KG) | 0.9936 `[0.9876, 0.9975]` | 0.9559 `[0.9391, 0.9722]` | 0.0071 | 0.0041 | 0.2185* | 0.9148 | 0.8345 | 0.9778 |
| Standard Federated (`FedAvg`) | 0.9950 `[0.9917, 0.9974]` | 0.9573 `[0.9402, 0.9729]` | 0.0070 | 0.0030 | 0.2185* | **0.9222** | **0.8412** | 0.9704 |
| Federated + KG (`FedProx`) | **0.9962** `[0.9946, 0.9978]` | 0.9557 `[0.9385, 0.9724]` | 0.0069 | **0.0020** | 0.2185* | 0.9111 | 0.8311 | **0.9852** |
| Federated + KG + MAML | 0.9959 `[0.9939, 0.9977]` | **0.9583** `[0.9406, 0.9750]` | **0.0061** | 0.0022 | 0.2185* | 0.9148 | 0.8345 | 0.9667 |

*\*At a 1% alert budget (`59` alerts out of `5,915` hours), all 4 models achieved 100% precision (`59/59` true positives), which caps sensitivity at `59 / 270 = 0.2185`.*

**Key smoke-test takeaways (vs. initial 40-channel constant-LR baseline):**
- Adding binary **observation masks**, **residual KG fusion gating**, **cosine LR decay**, and **FedProx** lifted **AUPRC by +0.017 to +0.027** across every model (e.g., `fed_kg`: `0.9290 → 0.9557`, `fed_kg_maml`: `0.9320 → 0.9583`, `centralized_kg`: `0.9314 → 0.9559`).
- `fed_kg` achieved the best **AUROC (`0.9962`)**, **ECE (`0.0020`)**, and **Sens@10% (`0.9852`)**; `fed_kg_maml` achieved the best **AUPRC (`0.9583`)** and **Brier (`0.0061`)**.
- Because the 95% bootstrap CIs overlap on this small synthetic split (`270` positive hours), treat these strictly as pipeline verification — run `.\run_all.ps1 -RealData` for real PhysioNet 2019 clinical comparisons.
- **KG explainability:** After adding observation-aware gating and plotting **sepsis-specific lift** (`Septic − Non-Septic`), `Gender` dropped out of the top 15 entirely; top sepsis-lift nodes surfaced `FiO2`, `SBP`, `Bilirubin_direct`, `Resp`, `HR`, and `Creatinine`, while overall top nodes included `Bilirubin_total`, `MAP`, `Lactate`, `BUN`, `Temp`, `WBC`, and `Sepsis`.

### Why These Metrics Matter

- **AUROC & AUPRC (not accuracy):** Sepsis is a minority class in hourly ICU rows; a trivial all-negative model can look >90% "accurate" while missing every patient.
- **Sensitivity at fixed alert rates:** Translates directly into ICU alarm fatigue (e.g., *how many true septic hours are caught if nurses tolerate 5 alerts per 100 patient-hours?*).
- **Calibration (Brier, ECE, reliability curves):** Validation temperature scaling aligns predicted probabilities with observed risk so a score of `0.30` corresponds to roughly 30% true event frequency.

---

## Expert Features & Tooling

- **Official PhysioNet 2019 Clinical Utility Score & Patient-Clustered 95% CIs:** `eval/metrics.py` & `eval/evaluate.py` compute exact Challenge utility scores and patient-clustered bootstrap confidence intervals (plus `--local-calib` for privacy-preserving per-hospital temperature scaling).
- **Relation-Aware Knowledge Graph (`torch_rgat`) + Topology Ablation:** `models/kg_encoder.py` uses all 6 typed clinical relation embeddings (`edge_type`) alongside `edge_weight`. Compare against randomized topology with `--kg-ablation random`.
- **Informative Missingness (`obs_mask` + causal `Δt`):** `data/preprocess.py` saves binary observation flags (`80` ch) and GRU-D-style time-since-last-observation channels (`--delta-t on` → `120` ch).
- **Classic Tabular Baselines:** `python train_tabular.py --data-dir data/processed_physionet --results-dir results_physionet_v2` benchmarks Logistic Regression and XGBoost / HistGBDT directly alongside the Transformer/FL runs.
- **Client-Level Differential Privacy (RDP-Tracked):** Pass `--dp-noise-mult 1.0 --dp-max-grad-norm 1.0` to `train_fed.py` to clip client weight deltas, inject calibrated Gaussian noise, and log per-round `(ε, δ=1e-5)` privacy spend.
- **Demographic & Unit Fairness Audit:** `python -m eval.fairness --data-dir data/processed_physionet --results-dir results_physionet_v2 --run fed_kg`
- **Interactive Clinical Explorer:** `pip install streamlit && streamlit run app.py`
- **Automated Causality, Privacy & Utility Tests + CI:** `pytest -v` (configured in `.github/workflows/ci.yml`) and documented in [MODEL_CARD.md](MODEL_CARD.md).

## Honest Framing for Your Resume

Strong healthcare ML reviewers spot inflated claims immediately. Be accurate about what you built and verified:

**Strong, honest bullet examples (replace `X` with your actual PhysioNet test metrics):**
- *"Built an end-to-end federated sepsis early-warning pipeline (PyTorch, Flower, PyG) combining a causal 24-hour Temporal Transformer with a 41-node curated clinical knowledge graph via patient-conditioned cross-attention."*
- *"Implemented leakage-free patient-level preprocessing across 3 simulated ICU hospital partitions (strict forward-fill, train-only normalization, 6-hour lead-time horizon) and compared centralized, FedAvg, and FedAvg+KG models (plus optional FOMAML adaptation)."*
- *"Evaluated clinical utility beyond AUROC using AUPRC, temperature-scaled calibration (Brier/ECE), and detection sensitivity at fixed ICU alert budgets (1–10 alerts per 100 patient-hours)."*

**Claims to avoid unless you actually did them:**
- Do **not** cite `AUC = 0.956` as *your* result — that belongs to the published MIMIC-IV/eICU paper (`arXiv:2603.15651`).
- Do **not** claim "deployed across 3 hospitals" or "HIPAA-compliant production system" — state clearly that hospitals were **simulated partitions** without raw-data sharing during training.
- Do **not** report synthetic generator scores as clinical performance — label synthetic runs strictly as pipeline smoke tests.
- Keep in mind that `FedAvg` without differential privacy or secure aggregation still shares model updates; note formal DP/SecAgg as a future production extension.
