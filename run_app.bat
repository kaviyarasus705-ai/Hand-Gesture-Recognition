@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Please check .venv setup.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" main.py %*
