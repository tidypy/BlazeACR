#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
APP_DIR="$(pwd)"

create_desktop_shortcut() {
    [ "$(uname -s)" = "Linux" ] || return 0
    local desktop_file="$APP_DIR/Blaze_ASR.desktop"
    cat > "$desktop_file" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Blaze ASR
Comment=Portable GPU Audio & Video Transcriber
Path=$APP_DIR
Exec="$APP_DIR/run_linux_blazeASR.sh"
Icon=$APP_DIR/logo.ico
Terminal=false
Categories=AudioVideo;Audio;Utility;
EOF
    chmod +x "$desktop_file" 2>/dev/null || true
    if [ -d "$HOME/.local/share/applications" ]; then
        cp -f "$desktop_file" "$HOME/.local/share/applications/blaze-asr.desktop" 2>/dev/null || true
    fi
}

REPAIR=0
if [ "${1:-}" = "--repair" ] || [ "${1:-}" = "/repair" ]; then
    REPAIR=1
    rm -rf venv "Blaze_ASR.desktop"
fi

# Instant fast-path when venv & core packages are already installed
if [ "$REPAIR" -eq 0 ] && [ -x "venv/bin/python" ] && [ -d "venv/lib" ]; then
    if ./venv/bin/python -c "import PySide6, faster_whisper, soundfile, huggingface_hub, numpy" >/dev/null 2>&1; then
        [ -f "Blaze_ASR.desktop" ] || create_desktop_shortcut
        exec ./venv/bin/python app.py
    fi
fi

echo "========================================================"
echo "       Blaze ASR - Portable Setup & Launcher (Linux/macOS)"
echo "========================================================"

if [ ! -x "venv/bin/python" ]; then
    echo "[1/3] Creating virtual environment..."
    python3 -m venv venv
else
    echo "[1/3] Healthy virtual environment detected — keeping it."
fi

echo "[2/3] Installing required packages..."
./venv/bin/python -m pip install --upgrade pip --quiet
./venv/bin/python -m pip install -r requirements.txt

echo "[3/3] Checking FFmpeg..."
if [ ! -x "bin/ffmpeg" ] && ! command -v ffmpeg >/dev/null 2>&1; then
    echo "WARNING: ffmpeg not found in ./bin/ or system PATH."
    echo "Install via: sudo apt install ffmpeg   (or brew install ffmpeg)"
fi

create_desktop_shortcut

echo "Launching Blaze ASR..."
exec ./venv/bin/python app.py
