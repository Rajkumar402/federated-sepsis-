param(
    [switch]$RealData,
    [int]$Rounds = 10,
    [int]$LocalEpochs = 2,
    [int]$CentralEpochs = 15,
    [double]$FedProxMu = 0.01,
    [int]$Stride = 1,
    [int]$MaxPatients = 0,
    [int]$Bootstrap = 500,
    [int]$Seed = 42
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Python {
    param([string[]]$ArgsList)
    & python @ArgsList
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Command failed with exit code $LASTEXITCODE. Stopping pipeline." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

if ($RealData) {
    $rawDir = "data/raw_physionet"
    $procDir = "data/processed_physionet"
    $resDir = "results_physionet"
    $dlArgs = @("data/download_physionet.py", "--output-dir", $rawDir, "--sets", "A", "B")
    if ($MaxPatients -gt 0) {
        $dlArgs += @("--max-patients", "$MaxPatients")
    }
    Write-Host "=== Downloading PhysioNet Challenge 2019 (training_setA + B) ===" -ForegroundColor Cyan
    Invoke-Python $dlArgs

    $prepArgs = @(
        "data/preprocess.py",
        "--raw-dir", $rawDir,
        "--output-dir", $procDir,
        "--num-hospitals", "3",
        "--norm-mode", "local",
        "--window-size", "24",
        "--stride", $(if ($Stride -eq 1) { "2" } else { "$Stride" }),
        "--seed", "$Seed"
    )
    if ($MaxPatients -gt 0) {
        $prepArgs += @("--max-patients", "$MaxPatients")
    }
    Write-Host "=== Preprocessing real PhysioNet 2019 data (with obs masks) ===" -ForegroundColor Cyan
    Invoke-Python $prepArgs
} else {
    $procDir = "data/processed"
    $resDir = "results"
    Write-Host "=== Re-preprocessing synthetic data (with binary observation masks) ===" -ForegroundColor Cyan
    Invoke-Python @("data/preprocess.py", "--raw-dir", "data/raw", "--output-dir", $procDir, "--norm-mode", "local", "--window-size", "24", "--stride", "$Stride", "--seed", "$Seed")
}

Write-Host "=== Building clinical knowledge graph ===" -ForegroundColor Cyan
Invoke-Python @("kg/build_kg.py")

Write-Host "=== Training Centralized (Transformer + KG + Obs Mask) ===" -ForegroundColor Cyan
Invoke-Python @("train_central.py", "--data-dir", $procDir, "--results-dir", $resDir, "--use-kg", "--epochs", "$CentralEpochs", "--select-metric", "auroc", "--run-name", "centralized_kg", "--seed", "$Seed")

Write-Host "=== Training Standard Federated (FedAvg + Cosine LR + Obs Mask) ===" -ForegroundColor Cyan
Invoke-Python @("train_fed.py", "--data-dir", $procDir, "--results-dir", $resDir, "--mode", "fed_standard", "--rounds", "$Rounds", "--local-epochs", "$LocalEpochs", "--lr-schedule", "cosine", "--fedprox-mu", "0.0", "--select-metric", "auroc", "--seed", "$Seed")

Write-Host "=== Training Federated + KG (FedProx mu=$FedProxMu + Cosine LR + Obs Mask) ===" -ForegroundColor Cyan
Invoke-Python @("train_fed.py", "--data-dir", $procDir, "--results-dir", $resDir, "--mode", "fed_kg", "--rounds", "$Rounds", "--local-epochs", "$LocalEpochs", "--lr-schedule", "cosine", "--fedprox-mu", "$FedProxMu", "--select-metric", "auroc", "--seed", "$Seed")

Write-Host "=== Training Federated + KG + FOMAML (Cosine LR + Obs Mask) ===" -ForegroundColor Cyan
Invoke-Python @("train_fed.py", "--data-dir", $procDir, "--results-dir", $resDir, "--mode", "fed_kg_maml", "--rounds", "$Rounds", "--local-epochs", "$LocalEpochs", "--lr-schedule", "cosine", "--select-metric", "auroc", "--seed", "$Seed")

Write-Host "=== Evaluating & Generating Plots (95% Bootstrap CIs + Per-Hospital Table) ===" -ForegroundColor Cyan
Invoke-Python @("-m", "eval.evaluate", "--results-dir", $resDir, "--runs", "centralized_kg", "fed_standard", "fed_kg", "fed_kg_maml", "--bootstrap", "$Bootstrap")

Write-Host "=== All done! Check $resDir\comparison_summary.csv, per_hospital_summary.csv, and $resDir\plots\ ===" -ForegroundColor Green
