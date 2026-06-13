@echo off
REM Launch the Long-Hair Gender Identification GUI.
REM First run downloads model weights and may take a few minutes.
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo Creating virtual environment on Python 3.12...
    py -V:3.12 -m venv venv
    venv\Scripts\python -m pip install --upgrade pip
    venv\Scripts\python -m pip install -r requirements.txt
)
set PYTHONIOENCODING=utf-8
venv\Scripts\python app.py
