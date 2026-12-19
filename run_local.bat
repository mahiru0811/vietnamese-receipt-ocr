@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating Python virtual environment ^(.venv^)...
    python -m venv .venv
    if errorlevel 1 (
        echo [Error] Python not found or failed to create .venv. Please install Python 3.10+.
        pause
        exit /b 1
    )
)

if not exist ".venv\Scripts\uvicorn.exe" (
    echo [2/3] Installing required packages...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    if errorlevel 1 (
        echo [Error] Failed to upgrade pip.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [Error] Failed to install packages from requirements.txt.
        pause
        exit /b 1
    )
)

set "OCR_DET_MODE=accuracy"
if "%PORT%"=="" set "PORT=7860"
echo [3/3] Starting Vietnamese Receipt OCR (mode=accuracy, PP-OCRv6_MEDIUM) at:
echo        http://localhost:%PORT%
echo        http://127.0.0.1:%PORT%
".venv\Scripts\uvicorn.exe" app:app --host 0.0.0.0 --port %PORT%
