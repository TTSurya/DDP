@echo off
setlocal
cd /d "%~dp0"
if errorlevel 1 (
    echo ERROR: Could not switch to the project folder.
    exit /b 1
)

set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo Creating a project-local Python environment...
    python -m venv "%~dp0.venv"
    if errorlevel 1 (
        echo ERROR: Could not create .venv. Install Python and ensure it is on PATH.
        exit /b 1
    )
)

echo Installing project dependencies in .venv...
"%PYTHON%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo ERROR: Dependency installation failed. See the message above.
    exit /b 1
)

echo [1/3] Preparing the BSD500 dataset...
"%PYTHON%" "%~dp0prepare_bsds500.py"
if errorlevel 1 (
    echo ERROR: Dataset preparation failed. See the message above.
    exit /b 1
)

echo [2/3] Selecting the wavelet threshold initialization on validation images...
"%PYTHON%" "%~dp0select_denoiser_initialization.py"
if errorlevel 1 (
    echo ERROR: Validation calibration failed. See the message above.
    exit /b 1
)

echo [3/3] Training the paper-style patch denoiser and reconstructing a full image...
"%PYTHON%" "%~dp0run_paper_image_denoiser.py" %*
if errorlevel 1 (
    echo ERROR: Training or evaluation failed. See the message above.
    exit /b 1
)

echo.
echo Completed successfully.
echo Results:    "%~dp0outputs\paper_gaussian25_sigma1p6"
exit /b 0
