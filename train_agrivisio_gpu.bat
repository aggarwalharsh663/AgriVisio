@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM ============================================================================
REM AgriVisio GPU-Accelerated Model Training Launcher (Windows)
REM ============================================================================

pushd "%~dp0" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Could not navigate to project root "%~dp0".
    pause
    exit /b 1
)

set "PROJECT_ROOT=%CD%"
set "PYTHON_EXE="
set "EXIT_CODE=0"

echo.
echo ============================================================================
echo   AGRIVISIO GPU-ACCELERATED TRAINING LAUNCHER
echo   Project Root: "%PROJECT_ROOT%"
echo ============================================================================
echo.

REM 1. Locate Python environment (.venv -> bundled backend\python -> system PATH)
if exist "%PROJECT_ROOT%\.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%PROJECT_ROOT%\.venv\Scripts\python.exe"
    if exist "%PROJECT_ROOT%\.venv\Scripts\activate.bat" (
        call "%PROJECT_ROOT%\.venv\Scripts\activate.bat"
    )
) else if exist "%PROJECT_ROOT%\backend\python\python.exe" (
    set "PYTHON_EXE=%PROJECT_ROOT%\backend\python\python.exe"
) else (
    where python >nul 2>&1
    if not errorlevel 1 (
        for /f "delims=" %%P in ('where python') do (
            if not defined PYTHON_EXE set "PYTHON_EXE=%%P"
        )
    )
)

if not defined PYTHON_EXE (
    echo [ERROR] No Python environment found.
    echo Checked: .venv\Scripts\python.exe, backend\python\python.exe, and PATH.
    set "EXIT_CODE=1"
    goto :finish
)

echo [INFO] Using Python: "%PYTHON_EXE%"
"%PYTHON_EXE%" --version
if errorlevel 1 (
    echo [ERROR] Python failed to execute.
    set "EXIT_CODE=1"
    goto :finish
)

REM 2. Verify core + training dependencies (do not reinstall unnecessarily)
"%PYTHON_EXE%" -c "import cv2, numpy, sklearn, joblib, yaml, xgboost" >nul 2>&1
if errorlevel 1 (
    echo.
    echo [WARN] One or more training dependencies ^(xgboost, PyYAML, psutil^) are missing.
    set /p "INSTALL_DEPS=Install training dependencies from training\requirements-training.txt now? [y/N]: "
    if /i "!INSTALL_DEPS!"=="y" (
        "%PYTHON_EXE%" -m pip install -r "%PROJECT_ROOT%\training\requirements-training.txt"
        if errorlevel 1 (
            echo [ERROR] Failed to install training dependencies.
            set "EXIT_CODE=1"
            goto :finish
        )
    ) else (
        echo [INFO] Continuing without installing optional GPU training packages.
        echo        If CUDA XGBoost is unavailable, CPU fallback confirmation will be requested.
    )
)

REM 3. Ensure training artifact directories exist
if not exist "%PROJECT_ROOT%\training\logs" mkdir "%PROJECT_ROOT%\training\logs"
if not exist "%PROJECT_ROOT%\training\checkpoints" mkdir "%PROJECT_ROOT%\training\checkpoints"
if not exist "%PROJECT_ROOT%\training\reports" mkdir "%PROJECT_ROOT%\training\reports"
if not exist "%PROJECT_ROOT%\training\exports" mkdir "%PROJECT_ROOT%\training\exports"
if not exist "%PROJECT_ROOT%\training\backups" mkdir "%PROJECT_ROOT%\training\backups"

REM 4. Run hardware detection, dataset validation, training, evaluation, and export
REM    Note: Production backend\model.joblib is NEVER overwritten unless --promote is passed.
"%PYTHON_EXE%" "%PROJECT_ROOT%\training\train.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if "%EXIT_CODE%"=="0" (
    echo ============================================================================
    echo   [SUCCESS] AgriVisio training workflow completed cleanly.
    echo   Exported model : "%PROJECT_ROOT%\training\exports\model.joblib"
    echo   Manifest       : "%PROJECT_ROOT%\training\exports\model_manifest.json"
    echo   Logs / Reports : "%PROJECT_ROOT%\training\logs" , "%PROJECT_ROOT%\training\reports"
    echo   To promote to production after review, run:
    echo     "%PYTHON_EXE%" "%PROJECT_ROOT%\training\export_model.py" --promote
    echo ============================================================================
) else (
    echo ============================================================================
    echo   [FAILED] Training workflow exited with code %EXIT_CODE%.
    echo   Review the messages above and logs in "%PROJECT_ROOT%\training\logs".
    echo ============================================================================
)

:finish
popd >nul 2>&1
echo.
pause
exit /b %EXIT_CODE%
