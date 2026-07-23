@echo off
TITLE Blaze ASR Launcher

if not exist "venv" (
    echo Virtual environment not found!
    echo Please run INSTALL_AND_RUN.bat first to set up the portable app.
    pause
    exit /b
)

call venv\Scripts\activate.bat
start pythonw app.py
