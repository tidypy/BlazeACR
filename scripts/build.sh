#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${1:-}" = "--repair" ] && [ -d "venv" ]; then
    echo "Removing existing venv (--repair)..."
    rm -rf venv
fi

if [ ! -x "venv/bin/python" ]; then
    echo "[1/4] Creating Python virtual environment..."
    python3 -m venv venv
else
    echo "[1/4] Keeping existing virtual environment."
fi

echo "[2/4] Installing dependencies & PyInstaller..."
./venv/bin/python -m pip install --upgrade pip --quiet
./venv/bin/python -m pip install -r requirements.txt pyinstaller

echo "[3/4] Building portable BlazeASR directory (--onedir)..."
rm -rf build dist
./venv/bin/pyinstaller --noconfirm scripts/BlazeASR.spec
rm -rf build
mkdir -p dist/BlazeASR/models/faster dist/BlazeASR/models/gguf dist/BlazeASR/logs

echo "[4/4] Packaging dist/BlazeASR into BlazeASR-Linux.zip..."
rm -f BlazeASR-Linux.zip
(cd dist && zip -rq ../BlazeASR-Linux.zip BlazeASR)

echo "Build complete: BlazeASR-Linux.zip (executable: dist/BlazeASR/BlazeASR)"
