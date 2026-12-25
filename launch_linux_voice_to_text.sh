#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ "${1:-}" = "--repair" ] || [ "${1:-}" = "/repair" ]; then
    rm -rf venv
fi

if [ -x "venv/bin/python" ] && [ -d "venv/lib" ]; then
    if ./venv/bin/python -c "import PySide6, faster_whisper, soundfile, huggingface_hub, numpy" >/dev/null 2>&1; then
        exec ./venv/bin/python app.py --voice-to-text
    fi
fi

echo "========================================================"
echo "  Blaze ASR - Voice-to-Text Setup & Launcher (Linux/macOS)"
echo "========================================================"
[ -x "venv/bin/python" ] || python3 -m venv venv
./venv/bin/python -m pip install --upgrade pip --quiet
./venv/bin/python -m pip install -r requirements.txt
exec ./venv/bin/python app.py --voice-to-text
