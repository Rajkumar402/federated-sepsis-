@echo off
setlocal
cd /d "%~dp0"

echo ================================================
echo   Federated Sepsis Early-Warning Model (sepsis-fed)
echo ================================================
echo   1. Run Real PhysioNet 2019 pipeline (3,000 patients)
echo   2. Run Fast Synthetic Demo (900 patients)
echo   3. Open latest plots folder
echo   4. Exit
echo ================================================
set /p choice=Choose an option (1-4): 

if "%choice%"=="1" (
    echo Running real PhysioNet 2019 pipeline...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all.ps1" -RealData -MaxPatients 3000 -Rounds 10
    pause
    exit /b %ERRORLEVEL%
)

if "%choice%"=="2" (
    echo Running synthetic demo...
    python data/generate_synthetic.py --patients-per-hospital 300 --num-hospitals 3
    if errorlevel 1 (pause & exit /b 1)
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all.ps1"
    pause
    exit /b %ERRORLEVEL%
)

if "%choice%"=="3" (
    if exist "%~dp0results_physionet_v2\plots" (
        start "" "%~dp0results_physionet_v2\plots"
    ) else if exist "%~dp0results_physionet\plots" (
        start "" "%~dp0results_physionet\plots"
    ) else if exist "%~dp0results\plots" (
        start "" "%~dp0results\plots"
    ) else (
        echo No plots folder found yet. Run option 1 or 2 first.
        pause
    )
    exit /b 0
)

exit /b 0
