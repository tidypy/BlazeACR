#!/bin/bash
set -e
echo "========================================================"
echo "       Blaze ASR - Portable Setup (Linux/Mac)"
echo "========================================================"
echo ""
echo "This script will create a portable Python environment"
echo "and download all required dependencies."
echo "This may take a few minutes depending on your internet speed."
echo ""

if [ ! -d "venv" ]; then
    echo "[1/4] Creating virtual environment..."
    python3 -m venv venv
else
    echo "[1/4] Virtual environment already exists."
fi

echo "[2/4] Activating and installing python dependencies..."
source venv/bin/activate
pip install --upgrade pip

echo "Installing PyTorch..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 --extra-index-url https://pypi.org/simple

echo "Installing remaining app dependencies..."
pip install -r requirements.txt

echo "[3/4] Checking for FFmpeg..."
if ! command -v ffmpeg &> /dev/null; then
    echo "WARNING: FFmpeg could not be found."
    echo "Please install it using your package manager."
    echo "For Debian/Ubuntu: sudo apt update && sudo apt install ffmpeg"
    echo "For MacOS: brew install ffmpeg"
else
    echo "FFmpeg is installed."
fi

echo ""
echo "[4/4] Setup complete! "
echo "========================================================"
echo "Starting Blaze ASR..."
python app.py
