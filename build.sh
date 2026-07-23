#!/bin/bash
set -e
echo "Creating Virtual Environment..."
python3 -m venv venv

echo "Activating Virtual Environment..."
source venv/bin/activate

echo "Upgrading pip..."
pip install --upgrade pip

echo "Installing PyTorch with CUDA support..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 --extra-index-url https://pypi.org/simple

echo "Installing requirements..."
pip install -r requirements.txt

echo "Installing PyInstaller..."
pip install pyinstaller

echo "Building BlazeASR Executable..."
pyinstaller --noconfirm --onefile --windowed --name "BlazeASR" app.py

echo "Packaging into BlazeASR-Linux.zip for Release..."
if [ -f "BlazeASR-Linux.zip" ]; then
    rm BlazeASR-Linux.zip
fi
cd dist
zip -r ../BlazeASR-Linux.zip BlazeASR
cd ..

echo "Build and Packaging Complete! The release file is BlazeASR-Linux.zip"
