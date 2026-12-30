#!/usr/bin/env python3
"""
Blaze ASR — Portable, self-contained PySide6 GPU ASR transcription & insights desktop app.

Engines:
    • 🔥 NVIDIA Native GGUF (CrispASR) — native C++/CUDA GGUF inference (Parakeet Q8) with diarization & JSON timestamps
    • 🐢 CPU Whisper (Faster-Whisper / CTranslate2) — crash-proof INT8 CPU fallback inference

Zero system PATH, Windows Registry, or ~/.cache dependencies. All paths resolve relative to
the portable application folder (settings.ini, models/, bin/, logs/, .cache/).

Architecture:
    1. Path bootstrap / Portable env / Bounded rotating logging
    2. Helpers (FFmpeg float32 pipe, GPU detect, BYOM validator, <10 MB writers, BYOK LLM client)
    3. Workers (DownloadWorker, _BaseASRWorker, TranscriptionWorker, GGUFTranscriptionWorker)
    4. DropZone (Multi-file & recursive folder drag-and-drop queue)
    5. Dialogs & BlazeASRApp (EngineInfoDialog, BYOKSettingsDialog, QMainWindow)
    6. MCP stdio server (--mcp-server) & GUI entry point with multiprocessing.freeze_support()
"""

# ═══════════════════════════════════════════════════════════════════════════
# 1.  PATH BOOTSTRAP  (must execute before any library imports that use ffmpeg)
# ═══════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import base64
import ctypes
import gc
import glob
import inspect
import json
import logging
from logging.handlers import RotatingFileHandler
import multiprocessing
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

# Fix for PyInstaller --windowed setting sys.stdout and sys.stderr to None
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

# ── Portable root — everything resolves from here ─────────────────────────
if getattr(sys, 'frozen', False):
    # PyInstaller bundle
    BUNDLE_ROOT = Path(sys._MEIPASS)
    RUNTIME_ROOT = Path(sys.executable).parent
else:
    BUNDLE_ROOT = Path(__file__).resolve().parent
    RUNTIME_ROOT = BUNDLE_ROOT

BIN_DIR = BUNDLE_ROOT / "bin"
MODELS_DIR = RUNTIME_ROOT / "models"
MODELS_FASTER_DIR = MODELS_DIR / "faster"
MODELS_GGUF_DIR = MODELS_DIR / "gguf"
LOG_DIR = RUNTIME_ROOT / "logs"
CRISPASR_CACHE_DIR = RUNTIME_ROOT / ".cache" / "crispasr"

for _d in (BIN_DIR, MODELS_FASTER_DIR, MODELS_GGUF_DIR, LOG_DIR, CRISPASR_CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Prepend our bin/ so faster-whisper's internal ffmpeg calls find our copy.
# This is process-local — it does NOT modify the user's system PATH.
os.environ["PATH"] = str(BIN_DIR) + os.pathsep + os.environ.get("PATH", "")

# Register bundled CUDA DLLs with Windows loader BEFORE any CUDA library imports.
# Without this, bundled cudart64/cublas64 are present but invisible to ctranslate2/torch.
if platform.system() == "Windows" and BIN_DIR.is_dir():
    try:
        os.add_dll_directory(str(BIN_DIR))
    except (OSError, AttributeError):
        pass  # add_dll_directory requires Python 3.8+ and may fail in some contexts

# Keep HuggingFace & CrispASR caches inside the portable folder, never in ~/.cache
os.environ["HF_HOME"] = str(RUNTIME_ROOT / ".cache" / "huggingface")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["CRISPASR_CACHE_DIR"] = str(CRISPASR_CACHE_DIR)

# ── PySide6 imports ───────────────────────────────────────────────────────
from PySide6.QtCore import (
    QEasingCurve,
    QEventLoop,
    QPropertyAnimation,
    QSettings,
    QSize,
    Qt,
    QTimer,
    QUrl,
    Signal,
    QThread,
)
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QDesktopServices,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDropEvent,
    QFont,
    QIcon,
    QMouseEvent,
    QPainter,
    QPalette,
    QPen,
    QConicalGradient,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QButtonGroup,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
    QDialog,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QScrollArea,
    QHeaderView,
    QGridLayout,
)

# ── Platform constants (also used in DLL registration above) ─────────────
IS_WINDOWS = platform.system() == "Windows"
FFMPEG_BIN = "ffmpeg.exe" if IS_WINDOWS else "ffmpeg"
FFPROBE_BIN = "ffprobe.exe" if IS_WINDOWS else "ffprobe"

MEDIA_EXTENSIONS: set[str] = {
    ".mp3", ".mp4", ".wav", ".flac", ".ogg", ".m4a", ".wma", ".aac",
    ".mkv", ".avi", ".mov", ".webm", ".opus", ".aiff", ".mp2", ".m4b",
    ".3gp", ".3g2", ".mka", ".wv", ".ape", ".oga", ".spx", ".ts",
}

# Curated LTS Starter Models for one-click download: (repo_id, short_name, description, optional_single_filename)
DOWNLOADABLE_MODELS_GGUF: list[tuple[str, str, str, str | None]] = [
    (
        "cstr/parakeet-redux-GGUF",
        "⚡ Parakeet Redux (1.58-bit Q2)",
        "207 MB · Ultra-Light 1.58-bit Ternary (~178 MB weights) · 25 Languages · Fast Dictation (NVIDIA GPU)",
        "parakeet-redux-q2_0.gguf",
    ),
    (
        "cstr/parakeet-tdt-0.6b-v2-GGUF",
        "🔥 Parakeet TDT 0.6B v2 (Q8)",
        "634 MB · ~36 sec / 1-hr clip · ~94.0% Acc · Best English (NVIDIA GPU)",
        "parakeet-tdt-0.6b-v2-q8_0.gguf",
    ),
    (
        "cstr/parakeet-tdt-0.6b-v3-GGUF",
        "🔥 Parakeet TDT 0.6B v3 (Q8)",
        "643 MB · ~38 sec / 1-hr clip · ~93.7% Acc · 25 Languages (NVIDIA GPU)",
        "parakeet-tdt-0.6b-v3-q8_0.gguf",
    ),
    (
        "cstr/parakeet-tdt-1.1b-GGUF",
        "🔥 Parakeet TDT 1.1B (Q8)",
        "1.07 GB · ~65 sec / 1-hr clip · ~93.0% Acc · Deep English Jargon (NVIDIA GPU)",
        "parakeet-tdt-1.1b-q8_0.gguf",
    ),
]

DOWNLOADABLE_MODELS_FASTER: list[tuple[str, str, str, str | None]] = [
    (
        "Systran/faster-whisper-small",
        "🐢 CPU Whisper — Small",
        "465 MB · ~7.5 min / 1-hr clip · ~86.5% Acc · Fast CPU Fallback",
        None,
    ),
    (
        "Systran/faster-whisper-medium",
        "🐢 CPU Whisper — Medium",
        "1.50 GB · ~17 min / 1-hr clip · ~89.0% Acc · Balanced CPU Fallback",
        None,
    ),
    (
        "Systran/faster-whisper-large-v3",
        "🐢 CPU Whisper — Large-v3",
        "3.00 GB · ~40 min / 1-hr clip · ~92.6% Acc · Max Accuracy CPU Fallback",
        None,
    ),
]

# Unified Download Menu: (engine_key, repo_id, short_name, description, optional_single_filename)
DOWNLOADABLE_MODELS_UNIFIED: list[tuple[str, str, str, str, str | None]] = [
    *[("gguf", repo, short, desc, fname) for repo, short, desc, fname in DOWNLOADABLE_MODELS_GGUF],
    *[("faster", repo, short, desc, fname) for repo, short, desc, fname in DOWNLOADABLE_MODELS_FASTER],
]

# ── Logging (portable — bounded rotating logs next to app.py) ─────────────
def _setup_logging() -> logging.Logger:
    logger = logging.getLogger("blaze_asr")
    logger.setLevel(logging.DEBUG)
    if not logger.handlers:
        fh = RotatingFileHandler(
            str(LOG_DIR / "debug.log"),
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        sh = logging.StreamHandler(sys.stderr)
        sh.setLevel(logging.WARNING)
        sh.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger

log = _setup_logging()


# ═══════════════════════════════════════════════════════════════════════════
# 2.  HELPERS
# ═══════════════════════════════════════════════════════════════════════════

# ── Subprocess kwargs (suppress CMD flash on Windows) ─────────────────────
def _popen_kwargs() -> dict:
    """Platform kwargs for subprocess calls — suppresses console window on Windows."""
    if IS_WINDOWS:
        si = subprocess.STARTUPINFO()                    # type: ignore[attr-defined]
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW   # type: ignore[attr-defined]
        si.wShowWindow = 0  # SW_HIDE
        return {"startupinfo": si, "creationflags": 0x08000000}
    return {}


# ── FFmpeg availability (bundled path only) ───────────────────────────────
def ffmpeg_path() -> Path | None:
    """Return path to bundled ffmpeg, or None if not present."""
    p = BIN_DIR / FFMPEG_BIN
    if p.is_file():
        return p
    sys_path = shutil.which(FFMPEG_BIN)
    return Path(sys_path) if sys_path else None

def ffprobe_path() -> Path | None:
    """Return path to bundled ffprobe, or None if not present."""
    p = BIN_DIR / FFPROBE_BIN
    if p.is_file():
        return p
    sys_path = shutil.which(FFPROBE_BIN)
    return Path(sys_path) if sys_path else None


# ── FFmpeg audio decoding ─────────────────────────────────────────────────
def decode_audio_with_ffmpeg(
    filepath: str,
    sample_rate: int = 16000,
    on_proc: Callable[[subprocess.Popen | None], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> np.ndarray:
    """Decode audio using bundled ffmpeg to bypass PyAV format issues."""
    if is_cancelled and is_cancelled():
        return np.empty(0, dtype=np.float32)

    ffmpeg_exe = ffmpeg_path()
    if ffmpeg_exe is None:
        raise RuntimeError("ffmpeg not found in bin/ folder.")
    cmd = [
        str(ffmpeg_exe),
        "-i", filepath,
        "-f", "s16le",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-loglevel", "quiet",
        "-",
    ]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **_popen_kwargs()
    )
    if on_proc:
        on_proc(proc)
    try:
        if is_cancelled and is_cancelled():
            proc.kill()
        stdout_bytes, stderr_bytes = proc.communicate()
    finally:
        if on_proc:
            on_proc(None)

    if is_cancelled and is_cancelled():
        return np.empty(0, dtype=np.float32)
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg decode failed:\n{stderr_bytes.decode('utf-8', errors='ignore')}"
        )
    audio = np.frombuffer(stdout_bytes, dtype=np.int16).astype(np.float32)
    audio *= (1.0 / 32768.0)
    return audio


# ── Media duration via bundled ffprobe ────────────────────────────────────
def get_media_duration(filepath: str) -> float | None:
    """Return duration in seconds using bundled ffprobe. No PATH lookup."""
    probe = ffprobe_path()
    if probe is None:
        return None
    try:
        r = subprocess.run(
            [str(probe), "-v", "quiet", "-show_entries", "format=duration",
             "-of", "json", filepath],
            capture_output=True, text=True, timeout=30,
            **_popen_kwargs(),
        )
        return float(json.loads(r.stdout)["format"]["duration"])
    except Exception as exc:
        log.warning("ffprobe failed for %s: %s", filepath, exc)
        return None


def format_duration(seconds: float) -> str:
    """Human-readable HH:MM:SS or MM:SS."""
    h, m, s = int(seconds // 3600), int((seconds % 3600) // 60), int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# ── GPU detection ─────────────────────────────────────────────────────────
def detect_gpu() -> tuple[str, str, str]:
    """Return (device, compute_type, label)."""
    # 1. Try PyTorch first for a nice named label
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            short = name.replace("NVIDIA ", "").replace("GeForce ", "")
            log.info("GPU detected via PyTorch: %s", name)
            return "cuda", "float16", short
    except Exception as exc:
        log.info("PyTorch GPU detection skipped: %s", exc)

    # 2. Try ctranslate2 as fallback (works even if PyTorch is CPU-only)
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            log.info("GPU detected via ctranslate2")
            return "cuda", "float16", "CUDA GPU"
    except Exception as exc:
        log.info("ctranslate2 GPU detection skipped: %s", exc)

    log.info("No GPU detected. Falling back to CPU.")
    return "cpu", "int8", "CPU"


# ── Local model management & upfront GGUF architecture validation ─────────
_SUPPORTED_CRISPASR_GGUF_ARCHS: set[str] = {
    "whisper",
    "parakeet",
    "parakeet-tdt",
    "nemotron",
    "reazonspeech",
    "canary",
    "canary_qwen",
    "canary-qwen",
    "canary-ctc",
    "canary_ctc",
    "fastconformer-ctc",
    "cohere",
    "cohere-transcribe",
    "qwen3-asr",
    "qwen3asr",
    "qwen3",
    "higgs-stt",
    "voxtral",
    "voxtral4b",
    "arkasr",
    "ark-asr",
    "granite-speech",
    "granite",
    "granite_nle",
    "granite-nle",
    "granite-4.1-nar",
    "wav2vec2",
    "wav2vec2-ctc",
    "wav2vec",
    "xlsr",
    "xls-r",
    "hubert",
    "hubert-ctc",
    "data2vec",
    "data2vec-audio",
    "data2vec_audio",
    "omniasr-ctc",
    "omniasr-llm",
    "omniasr",
    "vibevoice-asr",
    "lfm2-audio",
    "lfm2audio",
    "mini-omni2",
    "moss_audio",
    "moss-audio",
    "moss_transcribe",
    "moss-transcribe",
    "moss_transcribe_diarize",
    "moss-transcribe-diarize",
    "moss_diarize",
    "moss-diarize",
    "funasr",
    "paraformer",
    "sensevoice",
    "moonshine",
    "firered-asr",
    "glm-asr",
    "kyutai-stt",
    "gemma4",
    "mimo-asr",
    "mega-asr",
}

_TEXT_LLM_GGUF_ARCHS: set[str] = {
    "llama", "llama4", "mistral", "mixtral", "qwen", "qwen2", "qwen2moe", "qwen3moe",
    "gemma", "gemma2", "gemma3", "phi", "phi2", "phi3", "nemotron_h", "mamba",
    "falcon", "deepseek", "deepseek2", "starcoder", "command-r", "cohere2",
    "gpt2", "mpt", "bloom", "olmo", "internlm2", "chatglm", "yi", "clip",
}

_GGUF_FIXED_TYPE_SIZES: dict[int, int] = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
}


def _read_gguf_architecture(filepath: Path) -> str | None:
    """Read 'general.architecture' from a GGUF v1/v2/v3 binary header without external deps."""
    try:
        with open(filepath, "rb") as fh:
            hdr = fh.read(8)
            if len(hdr) < 8 or hdr[:4] != b"GGUF":
                return None
            (version,) = struct.unpack("<I", hdr[4:8])
            if version == 1:
                cnt_fmt, cnt_sz = "<I", 4
            elif version in (2, 3):
                cnt_fmt, cnt_sz = "<Q", 8
            else:
                return None

            counts_raw = fh.read(cnt_sz * 2)
            if len(counts_raw) < cnt_sz * 2:
                return None
            _tensor_count, kv_count = struct.unpack("<" + cnt_fmt[1] * 2, counts_raw)

            def _read_uint() -> int | None:
                b = fh.read(cnt_sz)
                return struct.unpack(cnt_fmt, b)[0] if len(b) == cnt_sz else None

            def _read_str() -> str | None:
                slen = _read_uint()
                if slen is None or slen > 1_048_576:
                    return None
                raw = fh.read(slen)
                return raw.decode("utf-8", errors="replace") if len(raw) == slen else None

            def _skip_value(vtype: int, depth: int = 0) -> bool:
                if depth > 4:
                    return False
                fixed = _GGUF_FIXED_TYPE_SIZES.get(vtype)
                if fixed is not None:
                    fh.seek(fixed, os.SEEK_CUR)
                    return True
                if vtype == 8:  # STRING
                    slen = _read_uint()
                    if slen is None:
                        return False
                    fh.seek(slen, os.SEEK_CUR)
                    return True
                if vtype == 9:  # ARRAY
                    tb = fh.read(4)
                    if len(tb) < 4:
                        return False
                    (elem_type,) = struct.unpack("<I", tb)
                    arr_len = _read_uint()
                    if arr_len is None:
                        return False
                    elem_fixed = _GGUF_FIXED_TYPE_SIZES.get(elem_type)
                    if elem_fixed is not None:
                        fh.seek(elem_fixed * arr_len, os.SEEK_CUR)
                        return True
                    for _ in range(min(arr_len, 250_000)):
                        if not _skip_value(elem_type, depth + 1):
                            return False
                    return arr_len <= 250_000
                return False

            for _ in range(min(kv_count, 64)):
                key = _read_str()
                if key is None:
                    return None
                tb = fh.read(4)
                if len(tb) < 4:
                    return None
                (vtype,) = struct.unpack("<I", tb)
                if key == "general.architecture" and vtype == 8:
                    val = _read_str()
                    return val.strip().lower() if val else None
                if not _skip_value(vtype):
                    return None
    except OSError:
        return None
    return None


def validate_model(engine: str, name_or_path: str) -> tuple[bool, str]:
    """Check that a model directory/file is valid and architecture-compatible upfront."""
    cand = Path(name_or_path)
    if engine == "faster":
        d = cand if cand.is_absolute() else (MODELS_FASTER_DIR / name_or_path)
        if not d.exists():
            return False, f"Model folder not found:\n{d}"
        if not d.is_dir():
            if d.suffix.lower() == ".gguf":
                return (
                    False,
                    "Selected file is a GGUF model, not a CPU Whisper (CTranslate2) folder.\n"
                    "Switch the Engine radio button to '🔥 NVIDIA Native GGUF' first.",
                )
            return False, "CPU Whisper requires a CTranslate2 model folder, not a single file."
        if not (d / "model.bin").is_file():
            if any(d.glob("*.gguf")):
                return (
                    False,
                    "This folder contains GGUF (.gguf) model files, not a CPU Whisper model.\n"
                    "Switch the Engine radio button to '🔥 NVIDIA Native GGUF' and select the .gguf file.",
                )
            if any(d.glob("*.safetensors")) or (d / "pytorch_model.bin").is_file():
                return (
                    False,
                    "This folder contains an unquantized HuggingFace PyTorch/Safetensors model "
                    "(missing model.bin).\n\nCPU Whisper requires a CTranslate2-converted model folder.",
                )
            return False, "Missing model.bin — not a valid CTranslate2 Whisper model folder."
        if not (d / "config.json").is_file():
            return False, "Missing config.json — incomplete CTranslate2 Whisper model folder."
        return True, "Compatible CTranslate2 Whisper model."
    elif engine == "gguf":
        f = cand if cand.is_absolute() else (MODELS_GGUF_DIR / name_or_path)
        if f.is_dir():
            return False, "Selected path is a folder. Please select a .gguf model file."
        if not f.is_file():
            return False, f"GGUF file not found:\n{f}"
        if f.suffix.lower() != ".gguf":
            return False, "Selected file is not a .gguf model file."
        try:
            if f.stat().st_size < 16:
                return False, "GGUF file is empty or truncated."
            with open(f, "rb") as fh:
                magic = fh.read(4)
            if magic != b"GGUF":
                return (
                    False,
                    "Invalid GGUF file header (file may be corrupted, an incomplete download, "
                    "or an unpulled Git-LFS pointer).",
                )
        except OSError as exc:
            return False, f"Cannot read GGUF file: {exc}"

        arch = _read_gguf_architecture(f)
        if arch is not None:
            if arch == "asr":
                return (
                    False,
                    "Incompatible GGUF schema ('general.architecture = asr' built for NeMo-Speech.cpp).\n\n"
                    "Blaze ASR's bundled CUDA engine requires a CrispASR-formatted GGUF "
                    "(e.g., 'parakeet', 'nemotron', or 'canary' from cstr/*-GGUF, or click '⬇ Download').",
                )
            if arch in _TEXT_LLM_GGUF_ARCHS:
                return (
                    False,
                    f"Incompatible GGUF model ('{arch}' is a text/chat LLM for llama.cpp/Ollama, "
                    "not an audio speech-to-text model).\n\n"
                    "Please select a supported GGUF ASR model (such as NVIDIA Parakeet or Whisper GGUF).",
                )
            if arch not in _SUPPORTED_CRISPASR_GGUF_ARCHS:
                return (
                    False,
                    f"Unsupported GGUF architecture ('{arch}').\n\n"
                    "This GGUF file is not a supported speech-to-text ASR model in Blaze ASR.",
                )
        return True, f"Compatible GGUF ASR model ({arch or 'gguf'})."
    return False, "Unknown engine."


def scan_models(engine: str) -> list[str]:
    """Scan directory for valid models based on the selected engine."""
    found: list[str] = []
    if engine == "faster":
        if not MODELS_FASTER_DIR.is_dir():
            return found
        for entry in sorted(MODELS_FASTER_DIR.iterdir()):
            if entry.is_dir() and validate_model("faster", entry.name)[0]:
                found.append(entry.name)
    elif engine == "gguf":
        if not MODELS_GGUF_DIR.is_dir():
            return found
        for entry in sorted(MODELS_GGUF_DIR.iterdir()):
            # Scan for .gguf files (BYO) and subdirectories (downloaded repos)
            if entry.is_file() and entry.suffix.lower() == ".gguf":
                if validate_model("gguf", entry.name)[0]:
                    found.append(entry.name)
            elif entry.is_dir():
                for gguf_file in sorted(entry.glob("*.gguf")):
                    rel_name = f"{entry.name}/{gguf_file.name}"
                    if validate_model("gguf", rel_name)[0]:
                        found.append(rel_name)
    return found


def collect_media_files(paths: list[str], recursive: bool = True) -> list[str]:
    """Expand files and folders into a deduplicated, sorted list of supported media file paths."""
    collected: list[str] = []
    seen: set[str] = set()

    def _add_file(p: Path) -> None:
        try:
            resolved = str(p.resolve())
        except OSError:
            resolved = str(p)
        norm = os.path.normcase(resolved)
        if norm not in seen:
            seen.add(norm)
            collected.append(resolved)

    for raw in paths:
        if not raw:
            continue
        p = Path(raw)
        if p.is_file():
            if p.suffix.lower() in MEDIA_EXTENSIONS:
                _add_file(p)
        elif p.is_dir():
            try:
                it = p.rglob("*") if recursive else p.iterdir()
                entries = sorted(
                    (e for e in it if e.is_file() and e.suffix.lower() in MEDIA_EXTENSIONS),
                    key=lambda x: str(x).lower(),
                )
                for entry in entries:
                    _add_file(entry)
            except OSError as exc:
                log.warning("Failed scanning directory %s: %s", p, exc)

    return collected


def _format_bytes(num_bytes: int) -> str:
    """Human-readable byte size (KB / MB / GB)."""
    if num_bytes < 1024 * 1024:
        return f"{max(num_bytes / 1024.0, 0.1):.1f} KB"
    if num_bytes < 1024 * 1024 * 1024:
        return f"{num_bytes / (1024.0 * 1024.0):.1f} MB"
    return f"{num_bytes / (1024.0 * 1024.0 * 1024.0):.2f} GB"


# ── Write permission check ───────────────────────────────────────────────
def _can_write(directory: Path) -> bool:
    try:
        p = directory / ".blaze_asr_test"
        p.touch()
        p.unlink()
        return True
    except (PermissionError, OSError):
        return False


# ── Subtitle & transcript formatting / writing ───────────────────────────
def _ts_srt(seconds: float | None) -> str:
    """Seconds → SRT timestamp HH:MM:SS,mmm (safe against 999.6ms → 1000ms rollover)."""
    if seconds is None or seconds < 0:
        seconds = 0.0
    total_ms = int(round(float(seconds) * 1000.0))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _ts_vtt(seconds: float | None) -> str:
    """Seconds → VTT timestamp HH:MM:SS.mmm"""
    return _ts_srt(seconds).replace(",", ".")


def _ts_hms(seconds: float | None) -> str:
    """Seconds → HH:MM:SS (rounded to nearest second)."""
    if seconds is None or seconds < 0:
        seconds = 0.0
    total_s = int(round(float(seconds)))
    h, rem = divmod(total_s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


MAX_CHARS_PER_FILE = 8_000_000
_SPEAKER_PREFIX_RE = re.compile(r"^\[(Speaker\s+[^\]]+)\]:\s*(.*)$", re.DOTALL)


def _split_stem_ext(path: Path) -> tuple[str, str]:
    """Split filename into (stem, ext), preserving compound '.vtt.txt' suffix."""
    name = path.name
    if name.lower().endswith(".vtt.txt"):
        return name[:-8], name[-8:]
    return path.stem, path.suffix


def _get_part_path(base_path: Path, part_idx: int, total_parts: int) -> Path:
    if total_parts <= 1:
        return base_path
    stem, ext = _split_stem_ext(base_path)
    return base_path.parent / f"{stem}_part_{part_idx:03d}_of_{total_parts:03d}{ext}"


def _extract_speaker(chunk: dict) -> tuple[str | None, str]:
    """Return (speaker_label_or_None, clean_body_without_bracket_prefix)."""
    txt = str(chunk.get("text", "")).strip()
    m = _SPEAKER_PREFIX_RE.match(txt)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    spk = chunk.get("speaker")
    if spk:
        return str(spk).strip(), txt
    return None, txt


def _group_chunks_by_time(chunks: list[dict], max_duration_sec: float) -> list[dict]:
    """Group consecutive chunks within max_duration_sec while never merging different speakers."""
    if not chunks or max_duration_sec <= 0:
        return chunks
    grouped: list[dict] = []
    current_group: dict | None = None
    current_spk: str | None = None

    for c in chunks:
        spk, body = _extract_speaker(c)
        if current_group is None:
            current_group = dict(c)
            if spk and not _SPEAKER_PREFIX_RE.match(str(current_group.get("text", "")).strip()):
                current_group["text"] = f"[{spk}]: {body}"
            if spk:
                current_group["speaker"] = spk
            current_spk = spk
            continue

        same_speaker = (spk == current_spk)
        within_window = (c["end"] <= current_group["start"] + max_duration_sec)
        if same_speaker and within_window:
            append_txt = body if spk else str(c.get("text", "")).strip()
            if append_txt:
                current_group["text"] = current_group["text"].strip() + " " + append_txt
            current_group["end"] = max(float(current_group["end"]), float(c["end"]))
        else:
            grouped.append(current_group)
            current_group = dict(c)
            if spk and not _SPEAKER_PREFIX_RE.match(str(current_group.get("text", "")).strip()):
                current_group["text"] = f"[{spk}]: {body}"
            if spk:
                current_group["speaker"] = spk
            current_spk = spk

    if current_group is not None:
        grouped.append(current_group)
    return grouped


def _split_chunks_by_size(chunks: list[dict], overhead: int = 100) -> list[list[dict]]:
    """Split chunks into batches where each batch stays safely under MAX_CHARS_PER_FILE (<10 MB)."""
    batches: list[list[dict]] = []
    current_batch: list[dict] = []
    current_chars = 0
    for c in chunks:
        chunk_len = len(str(c.get("text", ""))) + overhead
        if current_chars + chunk_len > MAX_CHARS_PER_FILE and current_batch:
            batches.append(current_batch)
            current_batch = []
            current_chars = 0
        current_batch.append(c)
        current_chars += chunk_len
    if current_batch:
        batches.append(current_batch)
    return batches


def _log_split_if_needed(path: Path, total_parts: int) -> None:
    if total_parts > 1:
        log.info(
            "Ingestion guard triggered (>%d chars): splitting %s into %d part files (<10 MB limit).",
            MAX_CHARS_PER_FILE,
            path.name,
            total_parts,
        )


def write_srt(chunks: list[dict], path: Path, grouping_sec: float = 0.0) -> list[str]:
    if grouping_sec > 0:
        chunks = _group_chunks_by_time(chunks, grouping_sec)
    batches = _split_chunks_by_size(chunks)
    _log_split_if_needed(path, len(batches))
    created: list[str] = []
    for i, batch in enumerate(batches, 1):
        lines: list[str] = []
        for idx, c in enumerate(batch, 1):
            lines += [str(idx), f"{_ts_srt(c['start'])} --> {_ts_srt(c['end'])}", c["text"], ""]
        part_path = _get_part_path(path, i, len(batches))
        part_path.write_text("\n".join(lines), encoding="utf-8")
        log.info("Wrote SRT → %s", part_path)
        created.append(str(part_path))
    return created


def write_vtt(chunks: list[dict], path: Path, grouping_sec: float = 0.0) -> list[str]:
    if grouping_sec > 0:
        chunks = _group_chunks_by_time(chunks, grouping_sec)
    batches = _split_chunks_by_size(chunks)
    _log_split_if_needed(path, len(batches))
    created: list[str] = []
    for i, batch in enumerate(batches, 1):
        lines: list[str] = ["WEBVTT", ""]
        for c in batch:
            lines += [f"{_ts_vtt(c['start'])} --> {_ts_vtt(c['end'])}", c["text"], ""]
        part_path = _get_part_path(path, i, len(batches))
        part_path.write_text("\n".join(lines), encoding="utf-8")
        log.info("Wrote VTT → %s", part_path)
        created.append(str(part_path))
    return created


def write_vtt_txt(chunks: list[dict], path: Path, grouping_sec: float = 0.0) -> list[str]:
    """Write timestamped WebVTT cues with a '.vtt.txt' extension for plain-text AI/CRM uploaders."""
    if grouping_sec > 0:
        chunks = _group_chunks_by_time(chunks, grouping_sec)
    batches = _split_chunks_by_size(chunks)
    _log_split_if_needed(path, len(batches))
    created: list[str] = []
    for i, batch in enumerate(batches, 1):
        lines: list[str] = ["WEBVTT", ""]
        for c in batch:
            lines += [f"{_ts_vtt(c['start'])} --> {_ts_vtt(c['end'])}", c["text"], ""]
        part_path = _get_part_path(path, i, len(batches))
        part_path.write_text("\n".join(lines), encoding="utf-8")
        log.info("Wrote VTT.TXT → %s", part_path)
        created.append(str(part_path))
    return created


def write_txt(chunks: list[dict], path: Path, grouping_sec: float = 0.0) -> list[str]:
    """Write clean prose without timestamps."""
    if grouping_sec > 0:
        chunks = _group_chunks_by_time(chunks, grouping_sec)
    batches = _split_chunks_by_size(chunks)
    _log_split_if_needed(path, len(batches))
    created: list[str] = []
    for i, batch in enumerate(batches, 1):
        text = "\n".join(c["text"] for c in batch)
        part_path = _get_part_path(path, i, len(batches))
        part_path.write_text(text.strip(), encoding="utf-8")
        log.info("Wrote TXT → %s", part_path)
        created.append(str(part_path))
    return created


def write_md(
    chunks: list[dict],
    path: Path,
    grouping_sec: float = 0.0,
    metadata: dict | None = None,
) -> list[str]:
    """Write structured Markdown transcript with metadata header and timestamped blocks."""
    if grouping_sec > 0:
        chunks = _group_chunks_by_time(chunks, grouping_sec)
    batches = _split_chunks_by_size(chunks, overhead=140)
    _log_split_if_needed(path, len(batches))
    meta = metadata or {}
    source_name = meta.get("source_file") or path.stem
    engine_str = meta.get("engine") or "ASR"
    model_str = meta.get("model") or "local"
    dur_sec = meta.get("duration_sec")
    is_partial = bool(meta.get("partial", False))
    gen_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    created: list[str] = []
    total_parts = len(batches)
    for i, batch in enumerate(batches, 1):
        header_lines = [
            f"# Transcript: {source_name}" + (" (PARTIAL)" if is_partial else ""),
            "",
            f"- **Generated:** {gen_ts}",
            f"- **Engine / Model:** {engine_str} (`{model_str}`)",
        ]
        if dur_sec is not None and dur_sec > 0:
            header_lines.append(f"- **Audio Duration:** {format_duration(float(dur_sec))}")
        if total_parts > 1:
            header_lines.append(f"- **Part:** {i} of {total_parts}")
        header_lines += ["", "---", ""]

        body_lines: list[str] = []
        for c in batch:
            ts_span = f"**[{_ts_hms(c['start'])} → {_ts_hms(c['end'])}]**"
            spk, body = _extract_speaker(c)
            if spk:
                body_lines.append(f"{ts_span} **{spk}:** {body}")
            else:
                body_lines.append(f"{ts_span} {body}")
            body_lines.append("")

        part_path = _get_part_path(path, i, total_parts)
        part_path.write_text("\n".join(header_lines + body_lines).rstrip() + "\n", encoding="utf-8")
        log.info("Wrote MD → %s", part_path)
        created.append(str(part_path))
    return created


def write_json(
    chunks: list[dict],
    path: Path,
    grouping_sec: float = 0.0,
    metadata: dict | None = None,
) -> list[str]:
    """Write MCP/API-ready structured JSON transcript with timed segments (<10 MB per part)."""
    if grouping_sec > 0:
        chunks = _group_chunks_by_time(chunks, grouping_sec)
    batches = _split_chunks_by_size(chunks, overhead=240)
    _log_split_if_needed(path, len(batches))
    meta = metadata or {}
    source_name = meta.get("source_file") or path.stem
    engine_str = meta.get("engine") or "ASR"
    model_str = meta.get("model") or "local"
    dur_sec = meta.get("duration_sec")
    is_partial = bool(meta.get("partial", False))
    gen_iso = datetime.now().isoformat(timespec="seconds")

    created: list[str] = []
    total_parts = len(batches)
    seg_id = 1
    for i, batch in enumerate(batches, 1):
        segments_payload: list[dict] = []
        for c in batch:
            spk, body = _extract_speaker(c)
            start_f = round(float(c["start"]), 3)
            end_f = round(float(c["end"]), 3)
            segments_payload.append({
                "id": seg_id,
                "start": start_f,
                "end": end_f,
                "start_timestamp": _ts_vtt(start_f),
                "end_timestamp": _ts_vtt(end_f),
                "speaker": spk,
                "text": body,
            })
            seg_id += 1

        payload = {
            "schema": "blaze_asr_transcript_v1",
            "source_file": source_name,
            "generated_at": gen_iso,
            "engine": engine_str,
            "model": model_str,
            "duration_sec": round(float(dur_sec), 3) if dur_sec is not None else None,
            "grouping_sec": float(grouping_sec),
            "partial": is_partial,
            "part": i,
            "total_parts": total_parts,
            "segment_count": len(segments_payload),
            "segments": segments_payload,
        }
        part_path = _get_part_path(path, i, total_parts)
        part_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("Wrote JSON → %s", part_path)
        created.append(str(part_path))
    return created


def _output_path(source: str | Path, ext: str, partial: bool = False) -> Path:
    """Build output path; append timestamp if file or split parts already exist."""
    src = Path(source)
    stem = f"{src.stem}_PARTIAL" if partial else src.stem
    out = src.parent / f"{stem}{ext}"
    part_pattern = f"{glob.escape(stem)}_part_*{ext}"
    if out.exists() or any(src.parent.glob(part_pattern)):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = src.parent / f"{stem}_{ts}{ext}"
    return out


# ── Post-Transcription BYOK AI Analysis (Zero External Dependencies) ─────
BYOK_PROVIDERS: dict[str, dict[str, str]] = {
    "gemini": {
        "label": "Google Gemini API (Free Tier Available)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "default_model": "gemini-3.5-flash-lite",
        "env_key": "GEMINI_API_KEY",
        "requires_key": "1",
        "key_url": "https://aistudio.google.com/apikey",
        "key_btn_label": "🔑 Get Free Gemini Key ↗",
    },
    "fireworks": {
        "label": "Fireworks.ai (Serverless / Fast Inference)",
        "base_url": "https://api.fireworks.ai/inference/v1/chat/completions",
        "default_model": "accounts/fireworks/models/llama-v3p3-70b-instruct",
        "env_key": "FIREWORKS_API_KEY",
        "requires_key": "1",
        "key_url": "https://fireworks.ai/account/api-keys",
        "key_btn_label": "🔑 Get Fireworks Key ↗",
    },
    "nvidia": {
        "label": "NVIDIA NIM (Nemotron / Llama API)",
        "base_url": "https://integrate.api.nvidia.com/v1/chat/completions",
        "default_model": "nvidia/llama-3.3-nemotron-super-49b-v1",
        "env_key": "NVIDIA_API_KEY",
        "requires_key": "1",
        "key_url": "https://build.nvidia.com",
        "key_btn_label": "🔑 Get NVIDIA NIM Key ↗",
    },
    "openai": {
        "label": "OpenAI API (ChatGPT Models)",
        "base_url": "https://api.openai.com/v1/chat/completions",
        "default_model": "gpt-4o-mini",
        "env_key": "OPENAI_API_KEY",
        "requires_key": "1",
        "key_url": "https://platform.openai.com/api-keys",
        "key_btn_label": "🔑 Get OpenAI Key ↗",
    },
    "custom": {
        "label": "Custom OpenAI-Compatible Endpoint",
        "base_url": "https://api.openai.com/v1/chat/completions",
        "default_model": "gpt-4o-mini",
        "env_key": "BLAZE_BYOK_API_KEY",
        "requires_key": "1",
        "key_url": "",
        "key_btn_label": "",
    },
    "local": {
        "label": "Local LLM (Ollama / LM Studio — No Key Required)",
        "base_url": "http://127.0.0.1:11434/v1/chat/completions",
        "default_model": "llama3.2",
        "env_key": "BLAZE_BYOK_API_KEY",
        "requires_key": "0",
        "key_url": "",
        "key_btn_label": "",
    },
}

MAX_INSIGHT_CHARS_PER_CALL = 60_000

_INSIGHTS_SYSTEM_PROMPT = (
    "You are an expert audio transcript analyst. Analyze the provided transcript accurately "
    "without inventing facts not grounded in the text. Respond ONLY with a valid JSON object "
    "matching this exact schema:\n"
    "{\n"
    '  "executive_summary": "Concise, high-signal overview (similar to Gemini email/meeting summaries)",\n'
    '  "speaker_intentions": [{"speaker": "Speaker 1 (or Speaker)", "intent": "Core goal, stance, and underlying motivation"}],\n'
    '  "key_topics_and_claims": ["Important point, decision, or claim made in the recording"],\n'
    '  "action_items": [{"owner": "Person/Speaker or Unassigned", "task": "Concrete follow-up action"}],\n'
    '  "sentiment_and_tone": "Brief description of overall tone and dynamics"\n'
    "}"
)


_SECRET_TOKEN_RE = re.compile(
    r"(AQ\.[0-9A-Za-z\-_.]{12,}|AIza[0-9A-Za-z\-_]{12,}|sk-[0-9A-Za-z\-_]{12,}|"
    r"nvapi-[0-9A-Za-z\-_]{12,}|fw_[0-9A-Za-z\-_]{12,}|gsk_[0-9A-Za-z\-_]{12,}|xai-[0-9A-Za-z\-_]{12,})"
)
_URL_KEY_PARAM_RE = re.compile(r"([?&](?:api_)?key=)[^&\s]+", flags=re.IGNORECASE)
_BEARER_RE = re.compile(r"(Bearer\s+)[^\s\"']+", flags=re.IGNORECASE)


def _redact_secrets(text: str, active_secret: str = "") -> str:
    """Scrub API keys and bearer tokens before any string touches logs, exceptions, or UI popups."""
    if not text:
        return text
    cleaned = text
    secret = (active_secret or "").strip()
    if secret and len(secret) >= 4:
        cleaned = cleaned.replace(secret, "[REDACTED_KEY]")
    cleaned = _URL_KEY_PARAM_RE.sub(r"\1[REDACTED_KEY]", cleaned)
    cleaned = _BEARER_RE.sub(r"\1[REDACTED_KEY]", cleaned)
    cleaned = _SECRET_TOKEN_RE.sub("[REDACTED_KEY]", cleaned)
    return cleaned


def _protect_secret(plain: str) -> str:
    """Encrypt API key at rest on Windows via OS-native DPAPI (unreadable on other PCs/accounts)."""
    val = (plain or "").strip()
    if not val or val.startswith("dpapi:"):
        return val
    if IS_WINDOWS:
        try:
            import ctypes.wintypes

            class _DATA_BLOB(ctypes.Structure):
                _fields_ = [
                    ("cbData", ctypes.wintypes.DWORD),
                    ("pbData", ctypes.POINTER(ctypes.c_char)),
                ]

            raw = val.encode("utf-8")
            buf = ctypes.create_string_buffer(raw, len(raw))
            in_blob = _DATA_BLOB(len(raw), buf)
            out_blob = _DATA_BLOB()
            # 0x1 = CRYPTPROTECT_UI_FORBIDDEN
            if ctypes.windll.crypt32.CryptProtectData(  # type: ignore[attr-defined]
                ctypes.byref(in_blob), None, None, None, None, 1, ctypes.byref(out_blob)
            ):
                try:
                    enc = ctypes.string_at(out_blob.pbData, out_blob.cbData)
                    return "dpapi:" + base64.b64encode(enc).decode("ascii")
                finally:
                    ctypes.windll.kernel32.LocalFree(out_blob.pbData)  # type: ignore[attr-defined]
        except Exception as exc:
            log.debug("DPAPI protect fallback: %s", exc)
    return "b64:" + base64.b64encode(val.encode("utf-8")).decode("ascii")


def _unprotect_secret(stored: str) -> str:
    """Decrypt API key stored by _protect_secret (supports legacy plaintext transparently)."""
    val = (stored or "").strip()
    if not val:
        return ""
    if val.startswith("dpapi:"):
        if not IS_WINDOWS:
            return ""
        try:
            import ctypes.wintypes

            class _DATA_BLOB(ctypes.Structure):
                _fields_ = [
                    ("cbData", ctypes.wintypes.DWORD),
                    ("pbData", ctypes.POINTER(ctypes.c_char)),
                ]

            raw = base64.b64decode(val[len("dpapi:") :])
            buf = ctypes.create_string_buffer(raw, len(raw))
            in_blob = _DATA_BLOB(len(raw), buf)
            out_blob = _DATA_BLOB()
            if ctypes.windll.crypt32.CryptUnprotectData(  # type: ignore[attr-defined]
                ctypes.byref(in_blob), None, None, None, None, 1, ctypes.byref(out_blob)
            ):
                try:
                    return ctypes.string_at(out_blob.pbData, out_blob.cbData).decode("utf-8")
                finally:
                    ctypes.windll.kernel32.LocalFree(out_blob.pbData)  # type: ignore[attr-defined]
        except Exception:
            return ""
        return ""
    if val.startswith("b64:"):
        try:
            return base64.b64decode(val[len("b64:") :]).decode("utf-8")
        except Exception:
            return ""
    return val


def _sanitize_endpoint_url(base_url: str, has_api_key: bool) -> str:
    """Strip accidental URL query keys (?key=...) and block unencrypted HTTP for remote API keys."""
    parsed = urllib.parse.urlsplit(base_url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("https", "http"):
        raise RuntimeError(f"Unsupported endpoint URL scheme '{scheme or '(empty)'}'. Use https://.")
    host = (parsed.hostname or "").lower()
    is_loopback = host in ("127.0.0.1", "localhost", "::1")
    if has_api_key and scheme != "https" and not is_loopback:
        raise RuntimeError(
            f"Refusing to transmit API key over unencrypted http:// to '{host}'. Use https://."
        )
    # Never allow ?key= or ?api_key= in query string (keys belong strictly in TLS headers)
    if parsed.query:
        safe_q = [
            (k, v)
            for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
            if k.lower() not in ("key", "api_key", "apikey", "access_token")
        ]
        new_query = urllib.parse.urlencode(safe_q)
        parsed = parsed._replace(query=new_query)
    return urllib.parse.urlunsplit(parsed)


def resolve_byok_api_key(config: dict) -> str:
    """Resolve API key from portable config or standard environment variables (never logged)."""
    direct = _unprotect_secret(str(config.get("api_key") or "").strip())
    if direct:
        return direct
    provider = str(config.get("provider") or "fireworks")
    env_name = BYOK_PROVIDERS.get(provider, {}).get("env_key", "BLAZE_BYOK_API_KEY")
    for candidate_env in (env_name, "BLAZE_BYOK_API_KEY"):
        val = os.environ.get(candidate_env, "").strip()
        if val:
            return val
    return ""


def _normalize_gemini_root_url(base_url: str) -> str:
    """Normalize Google AI Studio (/v1beta) or Vertex AI Express (/v1/publishers/google) root URLs."""
    parsed = urllib.parse.urlsplit(base_url.strip())
    host = (parsed.hostname or "").lower()
    path = parsed.path.rstrip("/")
    if ":generateContent" in path or ":streamGenerateContent" in path or "/models/" in path:
        path = path.split("/models/")[0]
    elif path.endswith("/models"):
        path = path[: -len("/models")]
    if host.endswith("aiplatform.googleapis.com"):
        if not path or path in ("/v1", "/v1beta1"):
            path = f"{path or '/v1'}/publishers/google"
    elif not path and host.endswith("googleapis.com"):
        path = "/v1beta"
    return urllib.parse.urlunsplit(parsed._replace(path=path, query="", fragment="")).rstrip("/")


def _discover_active_gemini_candidates(
    root_url: str,
    api_key: str,
    failed_models: set[str] | None = None,
    timeout_sec: float = 10.0,
) -> list[str]:
    """Query GET {root_url}/models via header auth and return ranked active Gemini text/chat models."""
    failed_clean = {m.removeprefix("models/").strip().lower() for m in (failed_models or set()) if m}
    req = urllib.request.Request(
        f"{root_url}/models?pageSize=100",
        headers={
            "Accept": "application/json",
            "User-Agent": "BlazeASR/2.0",
            "x-goog-api-key": api_key,
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        log.debug("Gemini ListModels discovery skipped: %s", _redact_secrets(str(exc), api_key))
        return []

    excluded_tags = (
        "tts", "image", "imagen", "veo", "embedding", "aqa", "robotics",
        "computer-use", "vision", "transcribe", "omni", "lyria",
        "antigravity", "deep-research", "customtools", "banana", "argon", "live", "audio",
    )
    preferred_order = (
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.6-flash",
    )
    slug_by_lower: dict[str, str] = {}
    scored: list[tuple[tuple[int, int, int, int], str]] = []

    for item in data.get("models") or []:
        if not isinstance(item, dict):
            continue
        methods = item.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        raw_name = str(item.get("name") or "").strip()
        slug = raw_name.removeprefix("models/")
        slug_l = slug.lower()
        if not slug_l or slug_l in failed_clean:
            continue
        if any(tag in slug_l for tag in excluded_tags):
            continue
        if not slug_l.startswith("gemini"):
            continue
        slug_by_lower[slug_l] = slug

        if "flash" in slug_l and "lite" not in slug_l and not slug_l.endswith("-latest"):
            tier = 4
        elif "flash" in slug_l and not slug_l.endswith("-latest"):
            tier = 3
        elif "flash" in slug_l:
            tier = 2
        else:
            tier = 1
        is_stable = 0 if any(t in slug_l for t in ("preview", "exp", "latest")) else 1
        ver_match = re.search(r"gemini-(\d+)(?:\.(\d+))?", slug_l)
        v_maj = int(ver_match.group(1)) if ver_match else 0
        v_min = int(ver_match.group(2) or 0) if ver_match else 0
        scored.append(((tier, is_stable, v_maj, v_min), slug))

    ordered: list[str] = []
    for pref in preferred_order:
        if pref in slug_by_lower and slug_by_lower[pref] not in ordered:
            ordered.append(slug_by_lower[pref])

    scored.sort(key=lambda pair: pair[0], reverse=True)
    for _score, slug in scored:
        if slug not in ordered:
            ordered.append(slug)
    return ordered


def _discover_active_gemini_model(
    root_url: str,
    api_key: str,
    failed_model: str = "",
    timeout_sec: float = 10.0,
) -> str | None:
    """Return top-ranked replacement Gemini model ID from GET {root_url}/models."""
    cands = _discover_active_gemini_candidates(
        root_url,
        api_key,
        failed_models={failed_model} if failed_model else set(),
        timeout_sec=timeout_sec,
    )
    return cands[0] if cands else None


def _read_http_error_body(exc: urllib.error.HTTPError) -> str:
    """Safely read and cache HTTPError body once so retries never lose the original message."""
    cached = getattr(exc, "_blaze_cached_body", None)
    if isinstance(cached, str):
        return cached
    body = ""
    try:
        body = exc.read().decode("utf-8", errors="replace")[:400]
    except Exception:
        body = ""
    try:
        setattr(exc, "_blaze_cached_body", body)
    except Exception:
        pass
    return body


def _is_timeout_exc(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError):
        return True
    return "timed out" in str(exc).lower()


def byok_chat_completion(
    config: dict,
    system_prompt: str,
    user_prompt: str,
    timeout_sec: float = 180.0,
    is_ping: bool = False,
) -> str:
    """Execute a single chat completion via stdlib urllib (zero extra pip packages)."""
    provider = str(config.get("provider") or "gemini").strip().lower()
    preset = BYOK_PROVIDERS.get(provider, BYOK_PROVIDERS["openai"])
    raw_url = str(config.get("_resolved_base_url") or config.get("base_url") or preset["base_url"]).strip()
    model = str(config.get("_resolved_model") or config.get("model") or preset["default_model"]).strip()
    api_key = resolve_byok_api_key(config)
    requires_key = preset.get("requires_key", "1") == "1"

    if requires_key and not api_key:
        raise RuntimeError(
            f"Missing API key for {preset['label']}. Open '🔑 BYOK…' to enter your API key."
        )

    base_url = _sanitize_endpoint_url(raw_url, has_api_key=bool(api_key))

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "BlazeASR/2.0",
    }

    is_native_gemini = provider == "gemini" and "/chat/completions" not in base_url
    root_url = ""

    # Native Google Gemini generateContent REST path (header auth ONLY — never ?key= URL query)
    if is_native_gemini:
        root_url = _normalize_gemini_root_url(base_url)
        model_slug = model if model.startswith("models/") else f"models/{model}"
        url = f"{root_url}/{model_slug}:generateContent"
        headers["x-goog-api-key"] = api_key
        if is_ping:
            body: dict = {
                "contents": [{"role": "user", "parts": [{"text": "Reply in one word: OK"}]}],
                "generationConfig": {"maxOutputTokens": 64, "temperature": 0.0},
            }
        else:
            body = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.2},
            }
    else:
        url = base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
        }

    payload_bytes = json.dumps(body).encode("utf-8")
    # Use a fast 8s initial probe timeout on Gemini pings so stalled aliases (e.g. gemini-flash-latest)
    # fail over rapidly to active Flash models instead of stalling the user for 30+ seconds.
    primary_timeout = min(timeout_sec, 8.0) if (is_native_gemini and is_ping) else timeout_sec
    req = urllib.request.Request(url, data=payload_bytes, headers=headers, method="POST")
    raw_resp: str | None = None
    last_exc: Exception | None = None

    try:
        with urllib.request.urlopen(req, timeout=primary_timeout) as resp:
            raw_resp = resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        last_exc = exc

    # Self-heal Gemini retired (HTTP 404) OR hung/stalled (Timeout) models via live /models discovery
    if raw_resp is None and is_native_gemini and root_url and last_exc is not None:
        is_404 = isinstance(last_exc, urllib.error.HTTPError) and last_exc.code == 404
        is_to = _is_timeout_exc(last_exc)
        if is_404 or is_to:
            tried_models = {model}
            candidates_to_try = _discover_active_gemini_candidates(
                root_url, api_key, failed_models=tried_models
            )
            per_try_timeout = min(timeout_sec, 10.0) if is_ping else min(timeout_sec, 60.0)
            for alt_model in candidates_to_try[:4]:
                tried_models.add(alt_model)
                alt_slug = alt_model if alt_model.startswith("models/") else f"models/{alt_model}"
                retry_req = urllib.request.Request(
                    f"{root_url}/{alt_slug}:generateContent",
                    data=payload_bytes,
                    headers=headers,
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(retry_req, timeout=per_try_timeout) as retry_resp:
                        raw_resp = retry_resp.read().decode("utf-8", errors="replace")
                    log.info(
                        "Gemini model '%s' (%s) — auto-switched to responsive model '%s'",
                        model,
                        "404" if is_404 else "timeout",
                        alt_model,
                    )
                    config["_resolved_model"] = alt_model
                    config["model"] = alt_model
                    break
                except urllib.error.HTTPError as retry_http:
                    if retry_http.code in (401, 403, 429):
                        last_exc = retry_http
                        break
                    continue
                except Exception:
                    continue

        # Automatic Vertex AI Express Mode failover for Google Cloud AQ. keys rejected by AI Studio
        if (
            raw_resp is None
            and api_key.startswith("AQ.")
            and "generativelanguage.googleapis.com" in root_url.lower()
            and isinstance(last_exc, urllib.error.HTTPError)
            and last_exc.code in (400, 401, 403)
        ):
            vertex_root = "https://aiplatform.googleapis.com/v1/publishers/google"
            for v_mdl in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"):
                v_req = urllib.request.Request(
                    f"{vertex_root}/models/{v_mdl}:generateContent",
                    data=payload_bytes,
                    headers=headers,
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(v_req, timeout=min(timeout_sec, 12.0)) as v_resp:
                        raw_resp = v_resp.read().decode("utf-8", errors="replace")
                    log.info("Auto-routed AQ. key to Vertex AI Express Mode (%s)", v_mdl)
                    config["_resolved_base_url"] = vertex_root
                    config["base_url"] = vertex_root
                    config["_resolved_model"] = v_mdl
                    config["model"] = v_mdl
                    break
                except Exception:
                    continue

    if raw_resp is None and last_exc is not None:
        if isinstance(last_exc, urllib.error.HTTPError):
            err_body = _read_http_error_body(last_exc)
            safe_msg = _redact_secrets(err_body or str(last_exc.reason), api_key)
            raise RuntimeError(f"HTTP {last_exc.code} from {provider} endpoint: {safe_msg}") from None
        if _is_timeout_exc(last_exc):
            raise RuntimeError(
                f"Timed out waiting for {provider} model '{model}'. "
                "Try 'gemini-3.5-flash' or check your internet connection."
            ) from None
        if isinstance(last_exc, urllib.error.URLError):
            safe_reason = _redact_secrets(str(last_exc.reason), api_key)
            raise RuntimeError(f"Network error contacting {provider} endpoint: {safe_reason}") from None
        raise RuntimeError(_redact_secrets(str(last_exc), api_key)) from None

    parsed = json.loads(raw_resp or "{}")
    if is_native_gemini:
        candidates = parsed.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Empty candidates from Gemini API: {_redact_secrets((raw_resp or '')[:300], api_key)}")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        visible_text = "".join(
            str(p.get("text", ""))
            for p in parts
            if isinstance(p, dict) and p.get("thought") is not True
        ).strip()
        if not visible_text:
            visible_text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
        if not visible_text and is_ping:
            return "OK"
        return visible_text

    choices = parsed.get("choices") or []
    if not choices:
        raise RuntimeError(f"Empty choices from API: {_redact_secrets((raw_resp or '')[:300], api_key)}")
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict)).strip()
    return str(content or "").strip()


def _parse_insights_json(raw_reply: str) -> dict:
    """Extract structured insights dict even if wrapped in <think> tags or markdown code fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_reply, flags=re.DOTALL | re.IGNORECASE).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    candidate = fence.group(1) if fence else cleaned
    if not fence:
        brace_start = candidate.find("{")
        brace_end = candidate.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            candidate = candidate[brace_start : brace_end + 1]

    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return {
                "executive_summary": str(obj.get("executive_summary") or "").strip(),
                "speaker_intentions": list(obj.get("speaker_intentions") or []),
                "key_topics_and_claims": list(obj.get("key_topics_and_claims") or []),
                "action_items": list(obj.get("action_items") or []),
                "sentiment_and_tone": str(obj.get("sentiment_and_tone") or "").strip(),
            }
    except Exception:
        pass

    # Graceful fallback when a lightweight local model replies in plain prose/markdown
    return {
        "executive_summary": cleaned or raw_reply.strip(),
        "speaker_intentions": [],
        "key_topics_and_claims": [],
        "action_items": [],
        "sentiment_and_tone": "",
    }


def generate_transcript_insights(
    chunks: list[dict],
    config: dict,
    source_name: str,
    is_cancelled: Callable[[], bool] | None = None,
    on_status: Callable[[str], None] | None = None,
) -> dict:
    """Generate structured post-transcription insights with automatic map-reduce for long files."""
    grouped = _group_chunks_by_time(chunks, 30.0)
    lines = [
        f"[{_ts_hms(c['start'])} -> {_ts_hms(c['end'])}] {c['text']}"
        for c in grouped
        if str(c.get("text", "")).strip()
    ]
    full_text = "\n".join(lines)
    custom_focus = str(config.get("custom_prompt") or "").strip()
    focus_clause = f"\n\nAdditional user focus instructions:\n{custom_focus}\n" if custom_focus else ""

    if len(full_text) <= MAX_INSIGHT_CHARS_PER_CALL:
        if is_cancelled and is_cancelled():
            return {}
        if on_status:
            on_status(f"Generating AI insights ({config.get('provider', 'BYOK')})…")
        user_msg = (
            f"Source recording: {source_name}{focus_clause}\n\n"
            f"Transcript:\n{full_text}"
        )
        raw = byok_chat_completion(config, _INSIGHTS_SYSTEM_PROMPT, user_msg)
        return _parse_insights_json(raw)

    # Map-reduce for marathon recordings (>60k chars)
    slices = [
        full_text[idx : idx + MAX_INSIGHT_CHARS_PER_CALL]
        for idx in range(0, len(full_text), MAX_INSIGHT_CHARS_PER_CALL)
    ]
    partial_summaries: list[str] = []
    map_sys = (
        "Summarize this section of a longer audio transcript concisely, preserving speaker "
        "intentions, key claims, numbers, decisions, and action items."
    )
    for s_idx, part_txt in enumerate(slices, 1):
        if is_cancelled and is_cancelled():
            return {}
        if on_status:
            on_status(f"Analyzing transcript section {s_idx}/{len(slices)}…")
        part_reply = byok_chat_completion(
            config,
            map_sys,
            f"Recording: {source_name} (Section {s_idx} of {len(slices)})\n\n{part_txt}",
        )
        partial_summaries.append(f"### Section {s_idx}\n{part_reply.strip()}")

    if is_cancelled and is_cancelled():
        return {}
    if on_status:
        on_status("Synthesizing final AI insights…")
    reduce_user = (
        f"Source recording: {source_name} (combined notes from {len(slices)} sections)"
        f"{focus_clause}\n\n" + "\n\n".join(partial_summaries)
    )
    final_raw = byok_chat_completion(config, _INSIGHTS_SYSTEM_PROMPT, reduce_user)
    return _parse_insights_json(final_raw)


def write_insights_files(
    source_path: str | Path,
    insights: dict,
    config: dict,
    audio_duration: float | None = None,
) -> list[str]:
    """Write separate <stem>_insights.md and <stem>_insights.json files (raw transcripts stay untouched)."""
    if not insights:
        return []
    src = Path(source_path)
    provider = str(config.get("provider") or "byok")
    model = str(config.get("model") or "")
    gen_iso = datetime.now().isoformat(timespec="seconds")

    md_path = _output_path(src, "_insights.md", partial=False)
    json_path = _output_path(src, "_insights.json", partial=False)

    md_lines = [
        f"# AI Insights: {src.name}",
        "",
        f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Provider / Model:** `{provider}` (`{model}`)",
    ]
    if audio_duration is not None and audio_duration > 0:
        md_lines.append(f"- **Audio Duration:** {format_duration(float(audio_duration))}")
    tone = str(insights.get("sentiment_and_tone") or "").strip()
    if tone:
        md_lines.append(f"- **Tone & Dynamics:** {tone}")
    md_lines += ["", "---", "", "## Executive Summary", "", insights.get("executive_summary") or "_No summary returned._", ""]

    intentions = insights.get("speaker_intentions") or []
    if intentions:
        md_lines += ["## Speaker Intentions", ""]
        for item in intentions:
            if isinstance(item, dict):
                spk = item.get("speaker") or "Speaker"
                intent = item.get("intent") or ""
                md_lines.append(f"- **{spk}:** {intent}")
            else:
                md_lines.append(f"- {item}")
        md_lines.append("")

    claims = insights.get("key_topics_and_claims") or []
    if claims:
        md_lines += ["## Key Topics & Claims", ""]
        for cl in claims:
            md_lines.append(f"- {cl}")
        md_lines.append("")

    actions = insights.get("action_items") or []
    if actions:
        md_lines += ["## Action Items", ""]
        for act in actions:
            if isinstance(act, dict):
                owner = act.get("owner") or "Unassigned"
                task = act.get("task") or ""
                md_lines.append(f"- [ ] **{owner}:** {task}")
            else:
                md_lines.append(f"- [ ] {act}")
        md_lines.append("")

    md_path.write_text("\n".join(md_lines).rstrip() + "\n", encoding="utf-8")

    payload = {
        "schema": "blaze_asr_insights_v1",
        "source_file": src.name,
        "generated_at": gen_iso,
        "provider": provider,
        "model": model,
        "duration_sec": round(float(audio_duration), 3) if audio_duration is not None else None,
        "insights": insights,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Wrote AI Insights → %s, %s", md_path, json_path)
    return [str(md_path), str(json_path)]


def build_mcp_server_entry() -> dict:
    """Build a zero-secret local stdio MCP server entry for Blaze ASR (never includes API keys)."""
    exe_str = str(Path(sys.executable).resolve()).replace("\\", "/")
    if getattr(sys, "frozen", False):
        return {"command": exe_str, "args": ["--mcp-server"]}
    app_str = str((BUNDLE_ROOT / "app.py").resolve()).replace("\\", "/")
    return {"command": exe_str, "args": [app_str, "--mcp-server"]}


def detect_and_register_mcp_clients(
    home_dir: Path | None = None,
    appdata_dir: Path | None = None,
) -> dict:
    """Auto-register Blaze ASR into installed MCP clients (Antigravity, Gemini CLI, Claude, Cursor)."""
    home = home_dir or Path.home()
    if appdata_dir is not None:
        claude_dir = appdata_dir / "Claude"
    elif IS_WINDOWS:
        appdata_env = os.environ.get("APPDATA", "")
        claude_dir = (Path(appdata_env) / "Claude") if appdata_env else (home / "AppData" / "Roaming" / "Claude")
    elif platform.system() == "Darwin":
        claude_dir = home / "Library" / "Application Support" / "Claude"
    else:
        claude_dir = home / ".config" / "Claude"

    candidates: list[tuple[str, Path, Path]] = [
        ("Google Antigravity", home / ".gemini" / "antigravity", home / ".gemini" / "antigravity" / "mcp_config.json"),
        ("Google Gemini CLI", home / ".gemini", home / ".gemini" / "settings.json"),
        ("Claude Desktop", claude_dir, claude_dir / "claude_desktop_config.json"),
        ("Cursor", home / ".cursor", home / ".cursor" / "mcp.json"),
    ]

    entry = build_mcp_server_entry()
    updated: list[tuple[str, str]] = []
    skipped_errors: list[tuple[str, str]] = []

    for label, parent_dir, cfg_path in candidates:
        if not parent_dir.is_dir():
            continue
        doc: dict = {}
        if cfg_path.is_file():
            raw = cfg_path.read_text(encoding="utf-8", errors="replace").strip()
            if raw:
                try:
                    loaded = json.loads(raw)
                    if not isinstance(loaded, dict):
                        skipped_errors.append((label, "Root JSON is not an object"))
                        continue
                    doc = loaded
                except json.JSONDecodeError as exc:
                    skipped_errors.append((label, f"Invalid JSON ({exc.msg})"))
                    continue
            try:
                shutil.copy2(cfg_path, cfg_path.with_suffix(cfg_path.suffix + ".bak"))
            except OSError:
                pass

        mcp_servers = doc.get("mcpServers")
        if not isinstance(mcp_servers, dict):
            mcp_servers = {}
            doc["mcpServers"] = mcp_servers
        mcp_servers["blaze-asr"] = entry

        cfg_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        log.info("Registered Blaze ASR MCP server in %s (%s)", label, cfg_path)
        updated.append((label, str(cfg_path)))

    return {"updated": updated, "skipped": skipped_errors, "entry": entry}


# ═══════════════════════════════════════════════════════════════════════════
# 3.  WORKERS
# ═══════════════════════════════════════════════════════════════════════════

class DownloadWorker(QThread):
    """Downloads a CTranslate2 Whisper folder or single GGUF ASR file from HuggingFace."""

    sig_status = Signal(str)
    sig_progress = Signal(int)
    sig_finished = Signal(str)   # local model folder or filename on success
    sig_error = Signal(str)

    def __init__(
        self,
        repo_id: str,
        target_dir: Path,
        filename: str | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._repo_id = repo_id
        self._target_dir = target_dir
        self._filename = filename
        self._model_name = filename if filename else repo_id.split("/")[-1]

    def run(self) -> None:
        try:
            from huggingface_hub import hf_hub_download, snapshot_download
            import tqdm
        except ImportError:
            self.sig_error.emit(
                "The 'huggingface_hub' package is required to download models.\n\n"
                "Install it with:  pip install huggingface_hub\n\n"
                "Or manually download a compatible model and\n"
                f"place it in:\n{MODELS_DIR}"
            )
            return

        worker_self = self

        class DownloadTqdm(tqdm.tqdm):
            _last_pct = -1

            def update(self, n=1):
                super().update(n)
                total = getattr(self, "total", 0) or 0
                # Ignore outer file-count bars (total < 100) and tiny JSON files (< 1 MB)
                # so small metadata downloads never pin the progress bar at 100% prematurely.
                if total >= 1_000_000:
                    pct = min(int((self.n / total) * 100), 100)
                    if pct != self._last_pct:
                        self._last_pct = pct
                        worker_self.sig_progress.emit(pct)

        self.sig_status.emit(f"Downloading {self._model_name}…")
        try:
            if self._filename:
                self._target_dir.mkdir(parents=True, exist_ok=True)
                log.info(
                    "Downloading single file %s/%s → %s",
                    self._repo_id,
                    self._filename,
                    self._target_dir,
                )
                dl_kwargs: dict = {
                    "repo_id": self._repo_id,
                    "filename": self._filename,
                    "local_dir": str(self._target_dir),
                    "tqdm_class": DownloadTqdm,
                }
                if "local_dir_use_symlinks" in inspect.signature(hf_hub_download).parameters:
                    dl_kwargs["local_dir_use_symlinks"] = False
                hf_hub_download(**dl_kwargs)
                self.sig_finished.emit(self._filename)
            else:
                target = self._target_dir / self._model_name
                log.info("Downloading snapshot %s → %s", self._repo_id, target)
                snap_kwargs: dict = {
                    "repo_id": self._repo_id,
                    "local_dir": str(target),
                    "tqdm_class": DownloadTqdm,
                }
                if "local_dir_use_symlinks" in inspect.signature(snapshot_download).parameters:
                    snap_kwargs["local_dir_use_symlinks"] = False
                snapshot_download(**snap_kwargs)
                self.sig_finished.emit(self._model_name)
        except Exception as exc:
            log.exception("Download failed")
            self.sig_error.emit(f"Download failed:\n{exc}")


class _BaseASRWorker(QThread):
    """Shared batch-ready worker base with instant subprocess cancellation and partial saves."""

    sig_progress = Signal(int)       # 0-100 or -1 for indeterminate
    sig_status = Signal(str)
    sig_error = Signal(str)
    sig_finished = Signal(dict)

    def __init__(
        self,
        filepaths: list[str] | str,
        formats: list[str],
        grouping_sec: float = 0.0,
        engine_label: str = "ASR",
        model_label: str = "",
        byok_config: dict | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        if isinstance(filepaths, str):
            self._filepaths = [filepaths]
        else:
            self._filepaths = list(filepaths)
        self._formats = formats
        self._grouping_sec = grouping_sec
        self._engine_label = engine_label
        self._model_label = model_label
        self._byok_config = byok_config if (byok_config and byok_config.get("enabled")) else None
        self._cancelled = False
        self._proc_lock = threading.Lock()
        self._active_proc: subprocess.Popen | None = None

    def _set_active_proc(self, proc: subprocess.Popen | None) -> None:
        with self._proc_lock:
            self._active_proc = proc

    def _terminate_active_proc(self) -> None:
        with self._proc_lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                if IS_WINDOWS:
                    proc.kill()
                else:
                    proc.terminate()
            except OSError:
                pass

    def cancel(self) -> None:
        self._cancelled = True
        self._terminate_active_proc()

    def _write_outputs_for_file(
        self,
        filepath: str,
        chunks: list[dict],
        partial: bool = False,
        audio_duration: float | None = None,
    ) -> list[str]:
        if not chunks:
            return []
        src = Path(filepath)
        meta = {
            "source_file": src.name,
            "engine": self._engine_label,
            "model": self._model_label,
            "duration_sec": audio_duration if audio_duration is not None else chunks[-1].get("end"),
            "partial": partial,
        }
        created: list[str] = []
        if ".srt" in self._formats:
            p = _output_path(src, ".srt", partial=partial)
            created.extend(write_srt(chunks, p, self._grouping_sec))
        if ".vtt" in self._formats:
            p = _output_path(src, ".vtt", partial=partial)
            created.extend(write_vtt(chunks, p, self._grouping_sec))
        if ".vtt.txt" in self._formats:
            p = _output_path(src, ".vtt.txt", partial=partial)
            created.extend(write_vtt_txt(chunks, p, self._grouping_sec))
        if ".txt" in self._formats:
            p = _output_path(src, ".txt", partial=partial)
            created.extend(write_txt(chunks, p, self._grouping_sec))
        if ".md" in self._formats:
            p = _output_path(src, ".md", partial=partial)
            created.extend(write_md(chunks, p, self._grouping_sec, metadata=meta))
        if ".json" in self._formats:
            p = _output_path(src, ".json", partial=partial)
            created.extend(write_json(chunks, p, self._grouping_sec, metadata=meta))
        return created

    def _run_post_insights(
        self,
        filepath: str,
        chunks: list[dict],
        audio_duration: float | None = None,
        status_prefix: str = "",
    ) -> tuple[list[str], str | None]:
        """Run optional BYOK LLM post-analysis without ever failing or mutating raw transcripts."""
        if not self._byok_config or not chunks or self._cancelled:
            return [], None
        src = Path(filepath)
        try:
            insights = generate_transcript_insights(
                chunks,
                self._byok_config,
                source_name=src.name,
                is_cancelled=lambda: self._cancelled,
                on_status=lambda msg: self.sig_status.emit(f"{status_prefix}{msg}"),
            )
            if self._cancelled or not insights:
                return [], None
            files = write_insights_files(src, insights, self._byok_config, audio_duration=audio_duration)
            return files, None
        except Exception as exc:
            log.warning("BYOK post-analysis failed for %s: %s", filepath, exc)
            return [], str(exc)


class TranscriptionWorker(_BaseASRWorker):
    """Runs faster-whisper transcription in-process across 1+ files with OOM retry chain."""

    def __init__(
        self,
        filepaths: list[str] | str | None = None,
        model_path: str = "",
        device: str = "cpu",
        compute_type: str = "int8",
        formats: list[str] | None = None,
        grouping_sec: float = 0.0,
        filepath: str | None = None,
        byok_config: dict | None = None,
        parent=None,
    ) -> None:
        resolved_paths = filepaths if filepaths is not None else (filepath or "")
        super().__init__(
            resolved_paths,
            formats or [],
            grouping_sec,
            engine_label="Faster Whisper",
            model_label=Path(model_path).name if model_path else "faster-whisper",
            byok_config=byok_config,
            parent=parent,
        )
        self._model_path = model_path
        self._device = device
        self._compute_type = compute_type

    @staticmethod
    def _cuda_cleanup() -> None:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @staticmethod
    def _is_oom(exc: Exception) -> bool:
        err = str(exc)
        return (
            "CUDA out of memory" in err
            or "OutOfMemoryError" in err
            or "torch.cuda.OutOfMemoryError" in err
        )

    def _build_attempts(self) -> list[tuple[str, str]]:
        """Return ordered (device, compute_type) pairs to try."""
        if self._device == "cuda":
            return [
                ("cuda", "float16"),
                ("cuda", "int8_float16"),
                ("cuda", "int8"),
                ("cpu",  "int8"),
            ]
        return [("cpu", "int8")]

    def _load_model_with_fallback(self, WhisperModel, attempts: list[tuple[str, str]], start_idx: int):
        """Load WhisperModel starting from attempts[start_idx], stepping down on OOM."""
        idx = start_idx
        while idx < len(attempts):
            if self._cancelled:
                return None, idx
            device, compute_type = attempts[idx]
            try:
                self.sig_status.emit(f"Loading model  ·  {device} / {compute_type}")
                self.sig_progress.emit(-1)
                model = WhisperModel(
                    self._model_path,
                    device=device,
                    compute_type=compute_type,
                )
                return model, idx
            except Exception as exc:
                self._cuda_cleanup()
                if self._is_oom(exc) and idx < len(attempts) - 1:
                    nxt_d, nxt_c = attempts[idx + 1]
                    msg = f"CUDA OOM loading {device}/{compute_type} — retrying {nxt_d}/{nxt_c}…"
                    self.sig_status.emit(msg)
                    log.warning(msg)
                    idx += 1
                    continue
                raise
        raise RuntimeError("All transcription model load attempts exhausted.")

    def run(self) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            self.sig_error.emit(
                "The 'faster-whisper' package is required for transcription.\n\n"
                "Install it with:  pip install faster-whisper"
            )
            return

        t0 = time.monotonic()
        attempts = self._build_attempts()
        total = len(self._filepaths)
        created_files: list[str] = []
        partial_files: list[str] = []
        failed_files: list[tuple[str, str]] = []
        insight_warnings: list[tuple[str, str]] = []
        empty_files: list[str] = []
        completed_count = 0

        model = None
        attempt_idx = 0
        try:
            try:
                model, attempt_idx = self._load_model_with_fallback(WhisperModel, attempts, 0)
            except Exception as exc:
                log.exception("Failed to load Faster-Whisper model")
                if not self._cancelled:
                    self.sig_error.emit(f"Failed to load model:\n{exc}")
                return

            if model is None or self._cancelled:
                self.sig_finished.emit({
                    "files": [],
                    "partial_files": [],
                    "failed": [],
                    "empty_files": [],
                    "completed_count": 0,
                    "total_count": total,
                    "cancelled": True,
                    "elapsed": time.monotonic() - t0,
                })
                return

            for file_idx, fp in enumerate(self._filepaths):
                if self._cancelled:
                    break

                prefix = f"[{file_idx + 1}/{total}] " if total > 1 else ""
                fname = Path(fp).name
                self.sig_status.emit(f"{prefix}Decoding {fname}…" if total > 1 else "Transcribing…")

                try:
                    audio_data = decode_audio_with_ffmpeg(
                        fp,
                        sample_rate=16000,
                        on_proc=self._set_active_proc,
                        is_cancelled=lambda: self._cancelled,
                    )
                except Exception as exc:
                    if self._cancelled:
                        break
                    log.error("Audio extraction failed for %s: %s", fp, exc)
                    if total == 1:
                        self.sig_error.emit(f"Audio extraction failed:\n{exc}")
                        return
                    failed_files.append((fp, f"Audio extraction failed: {exc}"))
                    continue

                if self._cancelled:
                    break

                # Transcribe this file with in-place OOM fallback if needed
                while True:
                    chunks: list[dict] = []
                    try:
                        segments, info = model.transcribe(audio_data)
                        duration = info.duration if info.duration and info.duration > 0 else 1.0
                        last_pct = -1

                        for seg in segments:
                            if self._cancelled:
                                break
                            txt = seg.text.strip()
                            if txt:
                                chunks.append({"start": seg.start, "end": seg.end, "text": txt})

                            file_pct = min(int((seg.end / duration) * 95), 95)
                            if file_pct != last_pct:
                                last_pct = file_pct
                                overall_pct = int(((file_idx + (file_pct / 100.0)) / total) * 97)
                                self.sig_progress.emit(overall_pct)
                                label = f"{prefix}{fname} — " if total > 1 else ""
                                self.sig_status.emit(f"{label}Transcribing… {file_pct}%")
                        break  # finished or cancelled cleanly
                    except Exception as exc:
                        if self._cancelled:
                            break
                        if self._is_oom(exc) and attempt_idx < len(attempts) - 1:
                            nxt_d, nxt_c = attempts[attempt_idx + 1]
                            cur_d, cur_c = attempts[attempt_idx]
                            msg = f"CUDA OOM on {cur_d}/{cur_c} — retrying {nxt_d}/{nxt_c}…"
                            self.sig_status.emit(msg)
                            log.warning(msg)
                            del model
                            model = None
                            self._cuda_cleanup()
                            model, attempt_idx = self._load_model_with_fallback(
                                WhisperModel, attempts, attempt_idx + 1
                            )
                            if model is None:
                                break
                            continue
                        log.exception("Transcription failed for %s", fp)
                        if total == 1:
                            self.sig_error.emit(f"Transcription failed:\n{exc}")
                            return
                        failed_files.append((fp, str(exc)))
                        chunks = []
                        break

                audio_dur = float(len(audio_data)) / 16000.0 if len(audio_data) else None
                if self._cancelled:
                    if chunks:
                        self.sig_status.emit("Saving partial transcript…")
                        p_files = self._write_outputs_for_file(
                            fp, chunks, partial=True, audio_duration=audio_dur
                        )
                        partial_files.extend(p_files)
                        log.info(
                            "Transcription cancelled by user — saved partial output (%d segments) for %s: %s",
                            len(chunks),
                            fp,
                            p_files,
                        )
                    else:
                        log.info("Transcription cancelled by user before any segments completed for %s.", fp)
                    break

                # Normal file completion (unless recorded in failed_files)
                if not any(f[0] == fp for f in failed_files):
                    if chunks:
                        self.sig_status.emit(f"{prefix}Writing output files…")
                        c_files = self._write_outputs_for_file(
                            fp, chunks, partial=False, audio_duration=audio_dur
                        )
                        created_files.extend(c_files)
                        ins_files, ins_err = self._run_post_insights(
                            fp, chunks, audio_duration=audio_dur, status_prefix=prefix
                        )
                        created_files.extend(ins_files)
                        if ins_err:
                            insight_warnings.append((fp, ins_err))
                    else:
                        empty_files.append(fp)
                        log.info("No speech segments detected in %s.", fp)
                    completed_count += 1
        finally:
            if model is not None:
                del model
            self._cuda_cleanup()

        elapsed = time.monotonic() - t0
        if not self._cancelled:
            self.sig_progress.emit(100)
        self.sig_finished.emit({
            "files": created_files,
            "partial_files": partial_files,
            "failed": failed_files,
            "insight_warnings": insight_warnings,
            "empty_files": empty_files,
            "completed_count": completed_count,
            "total_count": total,
            "cancelled": self._cancelled,
            "elapsed": elapsed,
        })


class GGUFTranscriptionWorker(_BaseASRWorker):
    """Transcribes 1+ audio files using a GGUF ASR model via bundled crispasr.exe.

    Slices long recordings into 30-minute chunks in RAM to prevent attention drift,
    extracts millisecond-accurate segment timestamps via crispasr JSON (-oj) with
    character-proportional fallback for untimed models, supports instant subprocess
    termination on Cancel, and flushes partial outputs.
    """

    def __init__(
        self,
        model_path: str,
        filepaths: list[str] | str | None = None,
        formats: list[str] | None = None,
        diarize: bool = False,
        language: str = "auto",
        no_punctuation: bool = False,
        grouping_sec: float = 0.0,
        filepath: str | None = None,
        byok_config: dict | None = None,
        parent=None,
    ) -> None:
        resolved_paths = filepaths if filepaths is not None else (filepath or "")
        super().__init__(
            resolved_paths,
            formats or [],
            grouping_sec,
            engine_label="GGUF (CrispASR)",
            model_label=Path(model_path).name if model_path else "gguf",
            byok_config=byok_config,
            parent=parent,
        )
        self._model_path = model_path
        self._diarize = diarize
        self._language = language
        self._no_punctuation = no_punctuation

    def run(self) -> None:
        crispasr_bin = "crispasr.exe" if IS_WINDOWS else "crispasr"
        crispasr_exe = BIN_DIR / crispasr_bin
        if not crispasr_exe.exists():
            self.sig_error.emit(
                f"Executable not found: {crispasr_exe}\nPlease place {crispasr_bin} in the bin/ folder."
            )
            return

        t0 = time.monotonic()
        total = len(self._filepaths)
        created_files: list[str] = []
        partial_files: list[str] = []
        failed_files: list[tuple[str, str]] = []
        insight_warnings: list[tuple[str, str]] = []
        empty_files: list[str] = []
        completed_count = 0

        for file_idx, fp in enumerate(self._filepaths):
            if self._cancelled:
                break

            prefix = f"[{file_idx + 1}/{total}] " if total > 1 else ""
            fname = Path(fp).name
            self.sig_status.emit(f"{prefix}Decoding audio…")
            if file_idx == 0:
                self.sig_progress.emit(-1)

            try:
                audio_data = decode_audio_with_ffmpeg(
                    fp,
                    sample_rate=16000,
                    on_proc=self._set_active_proc,
                    is_cancelled=lambda: self._cancelled,
                )
            except Exception as exc:
                if self._cancelled:
                    break
                log.error("Audio extraction failed for %s: %s", fp, exc)
                if total == 1:
                    self.sig_error.emit(f"Audio extraction failed:\n{exc}")
                    return
                failed_files.append((fp, f"Audio extraction failed: {exc}"))
                continue

            if self._cancelled:
                break

            audio_dur = float(len(audio_data)) / 16000.0 if len(audio_data) else None
            try:
                all_chunks = self._transcribe_single_gguf(
                    crispasr_exe, audio_data, file_idx, total, prefix, fname
                )
            except Exception as exc:
                if self._cancelled:
                    break
                log.exception("GGUF transcription failed for %s", fp)
                if total == 1:
                    self.sig_error.emit(f"GGUF Transcription failed:\n{exc}")
                    return
                failed_files.append((fp, str(exc)))
                continue

            if self._cancelled:
                if all_chunks:
                    self.sig_status.emit("Saving partial transcript…")
                    p_files = self._write_outputs_for_file(
                        fp, all_chunks, partial=True, audio_duration=audio_dur
                    )
                    partial_files.extend(p_files)
                    log.info(
                        "GGUF transcription cancelled by user — saved partial output (%d segments) for %s: %s",
                        len(all_chunks),
                        fp,
                        p_files,
                    )
                else:
                    log.info("GGUF transcription cancelled before any segments completed for %s.", fp)
                break

            if all_chunks:
                self.sig_status.emit(f"{prefix}Writing output files…")
                c_files = self._write_outputs_for_file(
                    fp, all_chunks, partial=False, audio_duration=audio_dur
                )
                created_files.extend(c_files)
                ins_files, ins_err = self._run_post_insights(
                    fp, all_chunks, audio_duration=audio_dur, status_prefix=prefix
                )
                created_files.extend(ins_files)
                if ins_err:
                    insight_warnings.append((fp, ins_err))
            else:
                empty_files.append(fp)
                log.info("No speech segments detected in %s.", fp)
            completed_count += 1

        elapsed = time.monotonic() - t0
        if not self._cancelled:
            self.sig_progress.emit(100)
        self.sig_finished.emit({
            "files": created_files,
            "partial_files": partial_files,
            "failed": failed_files,
            "insight_warnings": insight_warnings,
            "empty_files": empty_files,
            "completed_count": completed_count,
            "total_count": total,
            "cancelled": self._cancelled,
            "elapsed": elapsed,
        })

    def _transcribe_single_gguf(
        self,
        crispasr_exe: Path,
        audio_data: np.ndarray,
        file_idx: int,
        total_files: int,
        prefix: str,
        fname: str,
    ) -> list[dict]:
        import soundfile as sf

        # 30 minutes in samples at 16kHz
        chunk_size_samples = 30 * 60 * 16000
        total_samples = len(audio_data)
        if total_samples == 0:
            return []

        all_chunks: list[dict] = []

        for i in range(0, total_samples, chunk_size_samples):
            if self._cancelled:
                break

            chunk_data = audio_data[i : i + chunk_size_samples]
            chunk_offset_sec = float(i) / 16000.0
            chunk_duration_sec = max(float(len(chunk_data)) / 16000.0, 0.1)

            file_pct = int((i / total_samples) * 95)
            overall_pct = int(((file_idx + (file_pct / 100.0)) / total_files) * 97)
            label = f"{prefix}{fname} — " if total_files > 1 else ""
            self.sig_status.emit(f"{label}Transcribing (GGUF)… {file_pct}%")
            self.sig_progress.emit(overall_pct)

            # Create temp WAV without holding an open OS file handle on Windows
            fd, tmp_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            out_txt_path = tmp_path + ".txt"
            out_json_path = tmp_path + ".json"

            try:
                sf.write(tmp_path, chunk_data, 16000, subtype="PCM_16")

                cmd = [
                    str(crispasr_exe),
                    "-m", self._model_path,
                    "-f", tmp_path,
                    "--cache-dir", str(CRISPASR_CACHE_DIR),
                    "--auto-download",
                    "-otxt",
                    "-oj",
                    "-of", tmp_path,  # crispasr writes tmp_path.txt and tmp_path.json
                ]
                if self._language != "auto":
                    cmd.extend(["-l", self._language])
                if self._diarize:
                    cmd.append("--diarize-speakers")
                if self._no_punctuation:
                    cmd.append("--no-punctuation")

                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    **_popen_kwargs(),
                )
                self._set_active_proc(proc)
                try:
                    if self._cancelled:
                        proc.kill()
                    stdout_str, stderr_str = proc.communicate()
                finally:
                    self._set_active_proc(None)

                if self._cancelled:
                    # Salvage any partial JSON or text flushed to disk before termination
                    salvaged_chunks: list[dict] = []
                    if os.path.exists(out_json_path):
                        try:
                            with open(out_json_path, "r", encoding="utf-8", errors="replace") as f:
                                salvaged_chunks = self._parse_crispasr_json(f.read(), chunk_duration_sec)
                        except Exception:
                            pass
                    if not salvaged_chunks and os.path.exists(out_txt_path):
                        try:
                            with open(out_txt_path, "r", encoding="utf-8", errors="replace") as f:
                                salvaged = f.read().strip()
                            if salvaged:
                                salvaged_chunks = self._parse_speaker_output(
                                    salvaged, total_duration_sec=chunk_duration_sec
                                )
                        except OSError:
                            pass
                    for c in salvaged_chunks:
                        c["start"] = round(c["start"] + chunk_offset_sec, 3)
                        c["end"] = round(c["end"] + chunk_offset_sec, 3)
                    all_chunks.extend(salvaged_chunks)
                    break

                if proc.returncode != 0:
                    raise RuntimeError(
                        f"crispasr.exe failed (code {proc.returncode}):\n{stderr_str}"
                    )

                parsed_chunks: list[dict] = []
                if os.path.exists(out_json_path):
                    try:
                        with open(out_json_path, "r", encoding="utf-8", errors="replace") as f:
                            parsed_chunks = self._parse_crispasr_json(f.read(), chunk_duration_sec)
                    except Exception as exc:
                        log.warning("Failed parsing crispasr JSON (%s); falling back to text output.", exc)

                if not parsed_chunks:
                    raw_text = ""
                    if os.path.exists(out_txt_path):
                        with open(out_txt_path, "r", encoding="utf-8", errors="replace") as f:
                            raw_text = f.read()
                    else:
                        raw_text = stdout_str
                    parsed_chunks = self._parse_speaker_output(
                        raw_text, total_duration_sec=chunk_duration_sec
                    )

                for c in parsed_chunks:
                    c["start"] = round(c["start"] + chunk_offset_sec, 3)
                    c["end"] = round(c["end"] + chunk_offset_sec, 3)
                all_chunks.extend(parsed_chunks)
            finally:
                for p in (tmp_path, out_txt_path, out_json_path, tmp_path + ".srt"):
                    if os.path.exists(p):
                        try:
                            os.unlink(p)
                        except OSError:
                            pass

        return all_chunks

    @staticmethod
    def _normalize_speaker_tag(raw_tag: str | None) -> str | None:
        """Normalize '(speaker 0)', '<|SPEAKER_0|>', or '[Speaker 1]' to 'Speaker N' (1-indexed)."""
        if not raw_tag:
            return None
        tag = raw_tag.strip()
        if not tag:
            return None
        m_br = re.match(r"^\[Speaker\s+(\d+)\]$", tag, re.IGNORECASE)
        if m_br:
            return f"Speaker {max(int(m_br.group(1)), 1)}"
        m_num = re.search(r"(\d+)", tag)
        if m_num:
            return f"Speaker {int(m_num.group(1)) + 1}"
        return tag

    @classmethod
    def _interpolate_window(
        cls,
        raw_text: str,
        win_start: float,
        win_end: float,
        default_speaker: str | None = None,
    ) -> list[dict]:
        """Split a text window into speaker/sentence cues with character-proportional timestamps."""
        text_clean = raw_text.strip()
        if not text_clean:
            return []

        speaker_pattern = re.compile(
            r"<\|SPEAKER_(\d+)\|>|\(speaker\s+(\d+)\)|\[Speaker\s+(\d+)\]:?",
            re.IGNORECASE,
        )
        time_pattern = re.compile(r"<\|(\d+\.?\d*)\|>")

        # 1. Extract speaker turns (preserving any leading text before the first speaker token)
        turns: list[tuple[str | None, str]] = []
        if speaker_pattern.search(text_clean):
            parts = speaker_pattern.split(text_clean)
            leading = time_pattern.sub("", (parts[0] or "")).strip()
            if leading:
                turns.append((default_speaker, leading))
            for idx in range(1, len(parts), 4):
                if idx + 3 >= len(parts):
                    break
                g_tok, g_paren, g_bracket, body = (
                    parts[idx],
                    parts[idx + 1],
                    parts[idx + 2],
                    parts[idx + 3],
                )
                if g_tok is not None:
                    spk_lbl = f"Speaker {int(g_tok) + 1}"
                elif g_paren is not None:
                    spk_lbl = f"Speaker {int(g_paren) + 1}"
                elif g_bracket is not None:
                    spk_lbl = f"Speaker {max(int(g_bracket), 1)}"
                else:
                    spk_lbl = default_speaker
                cleaned_body = time_pattern.sub("", body or "").strip()
                if cleaned_body:
                    turns.append((spk_lbl, cleaned_body))
        else:
            cleaned = time_pattern.sub("", text_clean).strip()
            if cleaned:
                turns.append((default_speaker, cleaned))

        # 2. Split each turn at sentence boundaries for readable subtitle cues
        items: list[tuple[str | None, str]] = []
        for spk_lbl, turn_body in turns:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", turn_body) if s.strip()]
            if sentences:
                for s in sentences:
                    items.append((spk_lbl, s))
            elif turn_body.strip():
                items.append((spk_lbl, turn_body.strip()))

        if not items:
            return []

        # 3. Distribute [win_start, win_end] proportionally by character count
        span = max(win_end - win_start, 0.05 * len(items))
        total_weight = sum(max(len(s), 1) for _, s in items)
        cursor = max(0.0, win_start)
        end_target = cursor + span

        chunks: list[dict] = []
        for idx_item, (spk_lbl, s_txt) in enumerate(items):
            if idx_item == len(items) - 1:
                seg_end = max(cursor + 0.01, end_target)
            else:
                seg_dur = span * (max(len(s_txt), 1) / total_weight)
                seg_end = cursor + max(seg_dur, 0.01)

            formatted = f"[{spk_lbl}]: {s_txt}" if spk_lbl else s_txt
            entry: dict = {
                "start": round(cursor, 3),
                "end": round(seg_end, 3),
                "text": formatted,
            }
            if spk_lbl:
                entry["speaker"] = spk_lbl
            chunks.append(entry)
            cursor = seg_end

        return chunks

    @classmethod
    def _parse_crispasr_json(cls, json_str: str, chunk_duration_sec: float) -> list[dict]:
        """Parse crispasr -oj JSON output into timed chunks anchored to real audio offsets."""
        if not json_str or not json_str.strip():
            return []
        data = json.loads(json_str)
        trans_list = data.get("transcription")
        if not isinstance(trans_list, list) or not trans_list:
            return []

        has_real_offsets = False
        for seg in trans_list:
            offsets = seg.get("offsets") or {}
            if (offsets.get("to") or 0) > (offsets.get("from") or 0):
                has_real_offsets = True
                break

        if not has_real_offsets:
            combined_parts: list[str] = []
            for seg in trans_list:
                txt = str(seg.get("text", "")).strip()
                if not txt:
                    continue
                spk = cls._normalize_speaker_tag(seg.get("speaker"))
                combined_parts.append(f"[{spk}]: {txt}" if spk else txt)
            return cls._interpolate_window("\n".join(combined_parts), 0.0, chunk_duration_sec)

        chunks: list[dict] = []
        for seg in trans_list:
            txt = str(seg.get("text", "")).strip()
            if not txt:
                continue
            offsets = seg.get("offsets") or {}
            start_s = max(0.0, float(offsets.get("from", 0)) / 1000.0)
            end_s = max(start_s + 0.05, float(offsets.get("to", 0)) / 1000.0)
            spk = cls._normalize_speaker_tag(seg.get("speaker"))
            chunks.extend(cls._interpolate_window(txt, start_s, end_s, default_speaker=spk))

        return chunks

    @classmethod
    def _parse_speaker_output(
        cls, raw_text: str, total_duration_sec: float | None = None
    ) -> list[dict]:
        """Fallback text parser using character-proportional interpolation across audio duration."""
        if not raw_text or not raw_text.strip():
            return []

        ts_line_re = re.compile(
            r"^\s*\[(\d{2}):(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*"
            r"(\d{2}):(\d{2}):(\d{2})[.,](\d{3})\]\s*(.+)$"
        )
        timed_lines: list[dict] = []
        all_lines = [ln for ln in raw_text.splitlines() if ln.strip()]
        if all_lines and all(ts_line_re.match(ln) for ln in all_lines):
            for ln in all_lines:
                m = ts_line_re.match(ln)
                if not m:
                    continue
                s_sec = (
                    int(m.group(1)) * 3600
                    + int(m.group(2)) * 60
                    + int(m.group(3))
                    + int(m.group(4)) / 1000.0
                )
                e_sec = (
                    int(m.group(5)) * 3600
                    + int(m.group(6)) * 60
                    + int(m.group(7))
                    + int(m.group(8)) / 1000.0
                )
                timed_lines.extend(cls._interpolate_window(m.group(9), s_sec, max(e_sec, s_sec + 0.05)))
            if timed_lines:
                return timed_lines

        if total_duration_sec is None or total_duration_sec <= 0:
            est_sec = max(len(raw_text.strip()) / 15.0, 2.0)
        else:
            est_sec = float(total_duration_sec)

        return cls._interpolate_window(raw_text, 0.0, est_sec)


# ═══════════════════════════════════════════════════════════════════════════
# 4.  DROP ZONE
# ═══════════════════════════════════════════════════════════════════════════

class DropZone(QFrame):
    """Drag-and-drop target supporting single files, multi-file selections, and folders."""

    file_dropped = Signal(str)
    paths_dropped = Signal(list)

    _LBL_STYLE = "border:none;background:transparent;"
    _PALETTES = {
        "dark": {
            "default": "DropZone{border:2px dashed #30363d;border-radius:16px;background:#161b22;}",
            "valid": "DropZone{border:2px solid #00d4aa;border-radius:16px;background:rgba(0,212,170,.08);}",
            "invalid": "DropZone{border:2px solid #ff4757;border-radius:16px;background:rgba(255,71,87,.08);}",
            "loaded": "DropZone{border:2px solid #30363d;border-radius:16px;background:#161b22;}",
            "icon": "#484f58",
            "title": "#e6edf3",
            "sub": "#8b949e",
        },
        "light": {
            "default": "DropZone{border:2px dashed #c8d1da;border-radius:16px;background:#ffffff;}",
            "valid": "DropZone{border:2px solid #09846b;border-radius:16px;background:rgba(9,132,107,.07);}",
            "invalid": "DropZone{border:2px solid #cf222e;border-radius:16px;background:rgba(207,34,46,.07);}",
            "loaded": "DropZone{border:2px solid #d0d7de;border-radius:16px;background:#ffffff;}",
            "icon": "#8c959f",
            "title": "#1f2328",
            "sub": "#57606a",
        },
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.PointingHandCursor)
        self._drag_valid = False
        self._locked = False
        self._loaded_count = 0
        self._theme = "dark"
        self._S_DEFAULT = self._PALETTES["dark"]["default"]
        self._S_VALID = self._PALETTES["dark"]["valid"]
        self._S_INVALID = self._PALETTES["dark"]["invalid"]
        self._S_LOADED = self._PALETTES["dark"]["loaded"]

        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter)
        lay.setSpacing(4)

        self._icon = QLabel("⬇")
        self._icon.setAlignment(Qt.AlignCenter)
        self._icon.setFont(QFont("Segoe UI", 30))

        self._title = QLabel("Drop media files or folders here")
        self._title.setAlignment(Qt.AlignCenter)
        self._title.setFont(QFont("Segoe UI", 13, QFont.DemiBold))

        self._sub = QLabel("or click to select one or more files")
        self._sub.setAlignment(Qt.AlignCenter)
        self._sub.setFont(QFont("Segoe UI", 10))

        for w in (self._icon, self._title, self._sub):
            lay.addWidget(w)
        self.set_theme("dark")

    def set_theme(self, mode: str) -> None:
        self._theme = "light" if mode == "light" else "dark"
        pal = self._PALETTES[self._theme]
        self._S_DEFAULT = pal["default"]
        self._S_VALID = pal["valid"]
        self._S_INVALID = pal["invalid"]
        self._S_LOADED = pal["loaded"]
        self._icon.setStyleSheet(f"color:{pal['icon']};{self._LBL_STYLE}")
        self._title.setStyleSheet(f"color:{pal['title']};{self._LBL_STYLE}")
        self._sub.setStyleSheet(f"color:{pal['sub']};{self._LBL_STYLE}")
        self.setStyleSheet(self._S_LOADED if self._is_file_loaded() else self._S_DEFAULT)

    # ── Public helpers ────────────────────────────────────────────────────
    def lock(self) -> None:
        self._locked = True
        self.setCursor(Qt.ArrowCursor)

    def unlock(self) -> None:
        self._locked = False
        self.setCursor(Qt.PointingHandCursor)

    def set_file_info(self, name: str, dur: str) -> None:
        self.set_queue_info(1, name, f"Duration: {dur}")

    def set_queue_info(
        self, count: int, primary_name: str, detail: str, tooltip: str = ""
    ) -> None:
        self._loaded_count = count
        if count <= 0:
            self.reset_display()
            return
        if count == 1:
            self._icon.setText("📄")
            self._icon.setFont(QFont("Segoe UI", 26))
            self._title.setText(primary_name)
            self._sub.setText(f"{detail}  ·  Drop or click to add more")
        else:
            self._icon.setText("📚")
            self._icon.setFont(QFont("Segoe UI", 26))
            self._title.setText(f"{count} media files queued  ·  {detail}")
            self._sub.setText(f"First: {primary_name} (+{count - 1} more)  ·  Drop more to append")
        self.setToolTip(tooltip)
        self.setStyleSheet(self._S_LOADED)

    def reset_display(self) -> None:
        self._loaded_count = 0
        self._icon.setText("⬇")
        self._icon.setFont(QFont("Segoe UI", 30))
        self._title.setText("Drop media files or folders here")
        self._sub.setText("or click to select one or more files")
        self.setToolTip("")
        self.setStyleSheet(self._S_DEFAULT)

    def _is_file_loaded(self) -> bool:
        return self._loaded_count > 0

    # ── Drag / Drop events ────────────────────────────────────────────────
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._locked:
            event.ignore()
            return
        if event.mimeData().hasUrls():
            valid = False
            for url in event.mimeData().urls():
                local = url.toLocalFile()
                if not local:
                    continue
                p = Path(local)
                if p.is_dir() or (p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS):
                    valid = True
                    break
            self._drag_valid = valid
            self.setStyleSheet(self._S_VALID if self._drag_valid else self._S_INVALID)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self.setStyleSheet(self._S_LOADED if self._is_file_loaded() else self._S_DEFAULT)

    def dropEvent(self, event: QDropEvent) -> None:
        self.setStyleSheet(self._S_LOADED if self._is_file_loaded() else self._S_DEFAULT)
        if self._locked:
            event.ignore()
            return
        if self._drag_valid and event.mimeData().hasUrls():
            paths = [u.toLocalFile() for u in event.mimeData().urls() if u.toLocalFile()]
            if paths:
                self.paths_dropped.emit(paths)
                if len(paths) == 1 and Path(paths[0]).is_file():
                    self.file_dropped.emit(paths[0])
        event.acceptProposedAction()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._locked or event.button() != Qt.LeftButton:
            return
        exts = " ".join(f"*{e}" for e in sorted(MEDIA_EXTENSIONS))
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Media File(s)",
            "",
            f"Media Files ({exts});;All Files (*)",
        )
        if paths:
            self.paths_dropped.emit(paths)
            if len(paths) == 1:
                self.file_dropped.emit(paths[0])


# ═══════════════════════════════════════════════════════════════════════════
# 5.  MAIN WINDOW
# ═══════════════════════════════════════════════════════════════════════════

_CURRENT_THEME = "dark"

_DARK_STYLESHEET = """\
QMainWindow, QDialog, QMessageBox { background-color: #0d1117; }
QWidget {
    font-family: 'Segoe UI', -apple-system, 'Helvetica Neue', 'Inter', sans-serif;
    color: #e6edf3;
}
QToolTip {
    background-color: #161b22; color: #e6edf3;
    border: 1px solid #30363d; padding: 4px 6px;
}
QMessageBox QLabel { color: #e6edf3; }
QLabel { background: transparent; }
QLabel#appTitle { color: #e6edf3; }
QLabel[role="muted"] { color: #8b949e; }
QPushButton {
    background-color: #21262d;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 6px 16px;
}
QPushButton:hover { background-color: #30363d; border-color: #8b949e; }
QPushButton:disabled { background-color: #161b22; color: #484f58; border-color: #21262d; }
QPushButton#infoBtn {
    background-color: #1f2428; color: #58a6ff;
    border: 1px solid #30363d; border-radius: 6px;
    font-weight: bold; font-size: 11px; padding: 4px 12px;
}
QPushButton#infoBtn:hover { background-color: #30363d; border-color: #58a6ff; }
QCheckBox, QRadioButton { spacing: 6px; color: #e6edf3; font-size: 12px; background: transparent; }
QCheckBox:disabled, QRadioButton:disabled, QLabel:disabled { color: #484f58; }
QCheckBox::indicator {
    width: 16px; height: 16px; border-radius: 4px;
    border: 2px solid #30363d; background: #161b22;
}
QCheckBox::indicator:checked { background: #00d4aa; border-color: #00d4aa; }
QCheckBox::indicator:hover { border-color: #484f58; }
QRadioButton::indicator {
    width: 15px; height: 15px; border-radius: 8px;
    border: 2px solid #30363d; background: #161b22;
}
QRadioButton::indicator:checked { background: #00d4aa; border-color: #00d4aa; }
QRadioButton::indicator:hover { border-color: #484f58; }
QComboBox {
    background: #161b22; border: 1px solid #30363d; border-radius: 6px;
    padding: 5px 10px; color: #e6edf3; font-size: 12px; min-width: 120px;
}
QComboBox:disabled { color: #484f58; background: #0d1117; }
QComboBox::drop-down { border: none; width: 24px; }
QComboBox QAbstractItemView {
    background: #161b22; border: 1px solid #30363d; color: #e6edf3;
    selection-background-color: #00d4aa; selection-color: #0d1117;
}
QLineEdit, QPlainTextEdit {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 6px; padding: 6px 8px; color: #e6edf3; font-size: 12px;
}
QTextBrowser#insightsBrowser {
    background-color: #161b22; color: #e6edf3;
    border: 1px solid #30363d; border-radius: 8px; padding: 12px; font-size: 13px;
}
QFrame#mcpCard {
    background-color: #161b22; border: 1px solid #30363d; border-radius: 8px;
}
QTableWidget {
    background-color: #0d1117; gridline-color: #30363d;
    border: 1px solid #30363d; color: #e6edf3;
}
QHeaderView::section {
    background-color: #161b22; color: #e6edf3;
    font-weight: bold; padding: 4px; border: 1px solid #30363d;
}
QScrollArea, QScrollArea > QWidget > QWidget {
    border: 1px solid #30363d; background-color: #0d1117;
}
QPushButton#goBtn {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #00d4aa, stop:1 #00b894);
    color: #0d1117; border: none; border-radius: 10px;
    font-size: 14px; font-weight: bold; padding: 10px 48px;
}
QPushButton#goBtn:hover {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #00e6b8, stop:1 #00cca0);
}
QPushButton#goBtn:disabled { background: #21262d; color: #484f58; }
QPushButton#cancelBtn {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #ff4757, stop:1 #ff6b81);
    color: #fff; border: none; border-radius: 10px;
    font-size: 14px; font-weight: bold; padding: 10px 48px;
}
QPushButton#cancelBtn:hover {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #ff6b81, stop:1 #ff7f93);
}
QPushButton[class="smallBtn"] {
    background: #161b22; border: 1px solid #30363d; border-radius: 6px;
    color: #e6edf3; padding: 5px 12px; font-size: 11px;
}
QPushButton[class="smallBtn"]:hover { border-color: #484f58; background: #1c2333; }
QPushButton[class="smallBtn"]:disabled { color: #484f58; background: #0d1117; border-color: #21262d; }
QProgressBar {
    border: none; border-radius: 6px; background: #161b22;
    height: 12px; text-align: center; color: transparent;
}
QProgressBar::chunk {
    border-radius: 6px;
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #00d4aa, stop:1 #00b894);
}
"""

_LIGHT_STYLESHEET = """\
QMainWindow, QDialog, QMessageBox { background-color: #f6f8fa; }
QWidget {
    font-family: 'Segoe UI', -apple-system, 'Helvetica Neue', 'Inter', sans-serif;
    color: #1f2328;
}
QToolTip {
    background-color: #ffffff; color: #1f2328;
    border: 1px solid #d0d7de; padding: 4px 6px;
}
QMessageBox QLabel { color: #1f2328; }
QLabel { background: transparent; }
QLabel#appTitle { color: #1f2328; }
QLabel[role="muted"] { color: #57606a; }
QPushButton {
    background-color: #ffffff;
    color: #1f2328;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    padding: 6px 16px;
}
QPushButton:hover { background-color: #f3f4f6; border-color: #8c959f; }
QPushButton:disabled { background-color: #eaeef2; color: #8c959f; border-color: #d8dee4; }
QPushButton#infoBtn {
    background-color: #ffffff; color: #0969da;
    border: 1px solid #d0d7de; border-radius: 6px;
    font-weight: bold; font-size: 11px; padding: 4px 12px;
}
QPushButton#infoBtn:hover { background-color: #ddf4ff; border-color: #0969da; }
QCheckBox, QRadioButton { spacing: 6px; color: #1f2328; font-size: 12px; background: transparent; }
QCheckBox:disabled, QRadioButton:disabled, QLabel:disabled { color: #8c959f; }
QCheckBox::indicator {
    width: 16px; height: 16px; border-radius: 4px;
    border: 2px solid #afb8c1; background: #ffffff;
}
QCheckBox::indicator:checked { background: #09846b; border-color: #09846b; }
QCheckBox::indicator:hover { border-color: #57606a; }
QRadioButton::indicator {
    width: 15px; height: 15px; border-radius: 8px;
    border: 2px solid #afb8c1; background: #ffffff;
}
QRadioButton::indicator:checked { background: #09846b; border-color: #09846b; }
QRadioButton::indicator:hover { border-color: #57606a; }
QComboBox {
    background: #ffffff; border: 1px solid #d0d7de; border-radius: 6px;
    padding: 5px 10px; color: #1f2328; font-size: 12px; min-width: 120px;
}
QComboBox:disabled { color: #8c959f; background: #eaeef2; }
QComboBox::drop-down { border: none; width: 24px; }
QComboBox QAbstractItemView {
    background: #ffffff; border: 1px solid #d0d7de; color: #1f2328;
    selection-background-color: #09846b; selection-color: #ffffff;
}
QLineEdit, QPlainTextEdit {
    background: #ffffff; border: 1px solid #d0d7de;
    border-radius: 6px; padding: 6px 8px; color: #1f2328; font-size: 12px;
}
QTextBrowser#insightsBrowser {
    background-color: #ffffff; color: #1f2328;
    border: 1px solid #d0d7de; border-radius: 8px; padding: 12px; font-size: 13px;
}
QFrame#mcpCard {
    background-color: #ffffff; border: 1px solid #d0d7de; border-radius: 8px;
}
QTableWidget {
    background-color: #ffffff; gridline-color: #d0d7de;
    border: 1px solid #d0d7de; color: #1f2328;
}
QHeaderView::section {
    background-color: #f6f8fa; color: #1f2328;
    font-weight: bold; padding: 4px; border: 1px solid #d0d7de;
}
QScrollArea, QScrollArea > QWidget > QWidget {
    border: 1px solid #d0d7de; background-color: #ffffff;
}
QPushButton#goBtn {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #0a9377, stop:1 #09846b);
    color: #ffffff; border: none; border-radius: 10px;
    font-size: 14px; font-weight: bold; padding: 10px 48px;
}
QPushButton#goBtn:hover {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #0ca687, stop:1 #0a9377);
}
QPushButton#goBtn:disabled { background: #eaeef2; color: #8c959f; border: 1px solid #d8dee4; }
QPushButton#cancelBtn {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #cf222e, stop:1 #e5484d);
    color: #ffffff; border: none; border-radius: 10px;
    font-size: 14px; font-weight: bold; padding: 10px 48px;
}
QPushButton#cancelBtn:hover {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #e5484d, stop:1 #f2555a);
}
QPushButton[class="smallBtn"] {
    background: #ffffff; border: 1px solid #d0d7de; border-radius: 6px;
    color: #1f2328; padding: 5px 12px; font-size: 11px;
}
QPushButton[class="smallBtn"]:hover { border-color: #8c959f; background: #f3f4f6; }
QPushButton[class="smallBtn"]:disabled { color: #8c959f; background: #eaeef2; border-color: #d8dee4; }
QProgressBar {
    border: 1px solid #d8dee4; border-radius: 6px; background: #eaeef2;
    height: 12px; text-align: center; color: transparent;
}
QProgressBar::chunk {
    border-radius: 5px;
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #0a9377, stop:1 #09846b);
}
"""

_STYLESHEET = _DARK_STYLESHEET


def _theme_color(kind: str) -> str:
    """Return high-contrast status/accent hex color appropriate for the active theme."""
    is_light = _CURRENT_THEME == "light"
    table = {
        "ok": "#09846b" if is_light else "#00d4aa",
        "info": "#0969da" if is_light else "#58a6ff",
        "err": "#cf222e" if is_light else "#ff6b81",
        "muted": "#57606a" if is_light else "#8b949e",
    }
    return table.get(kind, table["muted"])


def _apply_app_theme(mode: str) -> str:
    """Apply clean Fusion QPalette + QSS stylesheet globally for 'dark' or 'light' mode."""
    global _CURRENT_THEME
    resolved = "light" if str(mode).lower() == "light" else "dark"
    _CURRENT_THEME = resolved
    qapp = QApplication.instance()
    if isinstance(qapp, QApplication):
        pal = QPalette()
        if resolved == "light":
            pal.setColor(QPalette.Window, QColor("#f6f8fa"))
            pal.setColor(QPalette.WindowText, QColor("#1f2328"))
            pal.setColor(QPalette.Base, QColor("#ffffff"))
            pal.setColor(QPalette.AlternateBase, QColor("#f6f8fa"))
            pal.setColor(QPalette.Text, QColor("#1f2328"))
            pal.setColor(QPalette.Button, QColor("#ffffff"))
            pal.setColor(QPalette.ButtonText, QColor("#1f2328"))
            pal.setColor(QPalette.Highlight, QColor("#09846b"))
            pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
        else:
            pal.setColor(QPalette.Window, QColor("#0d1117"))
            pal.setColor(QPalette.WindowText, QColor("#e6edf3"))
            pal.setColor(QPalette.Base, QColor("#161b22"))
            pal.setColor(QPalette.AlternateBase, QColor("#0d1117"))
            pal.setColor(QPalette.Text, QColor("#e6edf3"))
            pal.setColor(QPalette.Button, QColor("#21262d"))
            pal.setColor(QPalette.ButtonText, QColor("#e6edf3"))
            pal.setColor(QPalette.Highlight, QColor("#00d4aa"))
            pal.setColor(QPalette.HighlightedText, QColor("#0d1117"))
        qapp.setPalette(pal)
        qapp.setStyleSheet(_LIGHT_STYLESHEET if resolved == "light" else _DARK_STYLESHEET)
    return resolved

class SpinnerWidget(QWidget):
    def __init__(self, parent=None, size=24, color="#00d4aa"):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self._angle = 0
        self._color = QColor(color)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._rotate)
        self._timer.setInterval(16)
        
    def _rotate(self):
        self._angle = (self._angle + 6) % 360
        self.update()
        
    def start(self):
        self._timer.start()
        self.show()
        
    def stop(self):
        self._timer.stop()
        self.hide()
        
    def paintEvent(self, event):
        if not self._timer.isActive():
            return
            
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        rect = self.rect().adjusted(2, 2, -2, -2)
        
        gradient = QConicalGradient(rect.center(), self._angle)
        gradient.setColorAt(0, self._color)
        gradient.setColorAt(0.8, QColor(0, 0, 0, 0))
        gradient.setColorAt(1, self._color)
        
        pen = QPen(gradient, 3)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        painter.drawArc(rect, 0, 360 * 16)


class EngineInfoDialog(QDialog):
    """Popup FAQ Model Helper Card comparing LTS NVIDIA Parakeet Q8 & CPU Whisper models."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("📋 Model Helper Card — Size, Speed, Accuracy & Fit")
        self.resize(960, 590)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        intro_lbl = QLabel(
            "<b>Starter LTS Model Comparison</b> — Today's benchmark averages across "
            "<b>🔥 NVIDIA Native GGUF</b> (GPU) and <b>🐢 CPU Whisper</b> (Safe-Mode Fallback):"
        )
        intro_lbl.setWordWrap(True)
        intro_lbl.setStyleSheet("font-size: 13px;")
        layout.addWidget(intro_lbl)

        data = [
            (
                "🔥 Parakeet TDT 0.6B v2 (Q8)",
                "634 MB",
                "~100x RTFx\n(~36 sec per 1-hr audio clip)",
                "~94.0%\n(6.05% WER)",
                "Best Everyday English (Recommended). Blistering NVIDIA GPU speed with native punctuation, capitalization & word timestamps.",
            ),
            (
                "🔥 Parakeet TDT 0.6B v3 (Q8)",
                "643 MB",
                "~95x RTFx\n(~38 sec per 1-hr audio clip)",
                "~93.7%\n(6.32% WER)",
                "Best Multilingual Speed. Auto-detects 25 European languages with native punctuation, capitalization & word timestamps.",
            ),
            (
                "🔥 Parakeet TDT 1.1B (Q8)",
                "1.07 GB",
                "~55x RTFx\n(~65 sec per 1-hr audio clip)",
                "~93.0%\n(7.02% WER)",
                "Deep 42-Layer English Jargon. Largest Parakeet encoder for technical terms & tough accents (raw lowercase output natively).",
            ),
            (
                "🐢 CPU Whisper — Small",
                "465 MB",
                "~8x RTFx\n(~7.5 min per 1-hr audio clip)",
                "~86.5%\n(~13.5% WER)",
                "Fast Emergency CPU Fallback. Light RAM footprint for quick offline drafts across 99 languages with zero GPU dependency.",
            ),
            (
                "🐢 CPU Whisper — Medium",
                "1.50 GB",
                "~3.5x RTFx\n(~17 min per 1-hr audio clip)",
                "~89.0%\n(~11.0% WER)",
                "Balanced CPU Fallback. Strong 99-language punctuation and phrasing on standard laptop/desktop CPUs without touching VRAM.",
            ),
            (
                "🐢 CPU Whisper — Large-v3",
                "3.00 GB",
                "~1.5x RTFx\n(~40 min per 1-hr audio clip)",
                "~92.6%\n(7.44% WER)",
                "Max-Accuracy CPU Fallback. Broadcast-grade 99-language vocabulary & heavy-accent resilience when GPU issues arise.",
            ),
        ]

        table = QTableWidget(len(data), 5)
        table.setHorizontalHeaderLabels([
            "Model",
            "Size",
            "Speed (1-Hr Audio Clip)",
            "Accuracy (Avg WER)",
            "Strengths & Fit",
        ])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionMode(QTableWidget.NoSelection)
        table.setWordWrap(True)

        hdr = table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.Stretch)

        for row, row_data in enumerate(data):
            for col, text in enumerate(row_data):
                item = QTableWidgetItem(text)
                if col == 4:
                    item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                else:
                    item.setTextAlignment(Qt.AlignCenter)
                table.setItem(row, col, item)

        table.resizeRowsToContents()
        table.setMinimumHeight(290)
        layout.addWidget(table, stretch=1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(195)

        content = QWidget()
        content_layout = QVBoxLayout(content)

        lbl_use_cases = QLabel(
            "<b>🔥 NVIDIA NATIVE GGUF (Primary Fast GPU Engine)</b><br>"
            "Tailored for NVIDIA RTX / GTX GPUs via bundled CUDA kernels (&lt;2 GB VRAM). "
            "Delivers <b>15x–65x faster throughput</b> than CPU mode, plus optional speaker diarization.<br><br>"
            "<b>🐢 CPU WHISPER (Crash-Proof Safe-Mode Fallback)</b><br>"
            "Runs 100% on your system CPU with zero GPU/CUDA driver dependency. "
            "Noticeably slower, <b>but switch to CPU Whisper as your instant fallback</b> whenever you hit GPU/VRAM issues, "
            "need non-European languages (99 languages supported), or need to transcribe immediately on any machine.<br><br>"
            "<b>📦 STARTER LTS LIST &amp; BYOM (Full F16 or Lighter Q4_K_M Precision)</b><br>"
            "The <b>⬇ Download</b> menu provides our curated Long-Term Support (LTS) starter models. "
            "At your discretion, click <b>BYOM...</b> to load full-precision (<b>F16 / FP32</b>) or lighter quantized "
            "(<b>Q4_K_M / Q5_0</b>) Parakeet, Whisper, and compatible CrispASR GGUF or CTranslate2 models from HuggingFace. "
            "<b>Built-in upfront checks</b> inspect every BYOM model's header and architecture on selection—so unsupported "
            "models are caught immediately and you will never waste time or hit a surprise error when pressing <b>GO</b>."
        )
        lbl_use_cases.setWordWrap(True)
        lbl_use_cases.setStyleSheet("font-size: 12px; line-height: 1.45;")

        content_layout.addWidget(lbl_use_cases)
        content_layout.addStretch()

        scroll.setWidget(content)
        layout.addWidget(scroll)

        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        btn_close.setFixedWidth(100)
        btn_close.setStyleSheet(
            "QPushButton { background-color: #238636; color: white; border-radius: 6px; padding: 5px; font-weight: bold; } "
            "QPushButton:hover { background-color: #2ea043; }"
        )

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        btn_layout.addWidget(btn_close)
        layout.addLayout(btn_layout)


class InsightsViewerDialog(QDialog):
    """Theme-aware in-app viewer for generated _insights.md files."""

    def __init__(self, insight_paths: list[str], parent=None) -> None:
        super().__init__(parent)
        self._paths = [p for p in insight_paths if Path(p).is_file()]
        self.setWindowTitle("✨ AI Post-Analysis Insights")
        self.resize(680, 540)

        lay = QVBoxLayout(self)
        lay.setSpacing(10)

        if len(self._paths) > 1:
            sel_row = QHBoxLayout()
            sel_lbl = QLabel("Recording:")
            sel_lbl.setProperty("role", "muted")
            sel_lbl.setStyleSheet("font-size: 12px;")
            self._file_combo = QComboBox()
            for p in self._paths:
                self._file_combo.addItem(Path(p).name, p)
            self._file_combo.currentIndexChanged.connect(self._load_selected)
            sel_row.addWidget(sel_lbl)
            sel_row.addWidget(self._file_combo, stretch=1)
            lay.addLayout(sel_row)
        else:
            self._file_combo = None

        self._browser = QTextBrowser()
        self._browser.setObjectName("insightsBrowser")
        self._browser.setOpenExternalLinks(True)
        lay.addWidget(self._browser, stretch=1)

        btn_row = QHBoxLayout()
        self._status_lbl = QLabel("")
        self._status_lbl.setStyleSheet(f"color: {_theme_color('ok')}; font-size: 11px;")
        btn_row.addWidget(self._status_lbl)
        btn_row.addStretch()

        btn_copy = QPushButton("📋 Copy Insights")
        btn_copy.setProperty("class", "smallBtn")
        btn_copy.clicked.connect(self._copy_current)
        btn_row.addWidget(btn_copy)

        btn_open_file = QPushButton("📄 Open .md File")
        btn_open_file.setProperty("class", "smallBtn")
        btn_open_file.clicked.connect(self._open_current_file)
        btn_row.addWidget(btn_open_file)

        btn_open_dir = QPushButton("📂 Open Folder")
        btn_open_dir.setProperty("class", "smallBtn")
        btn_open_dir.clicked.connect(self._open_current_folder)
        btn_row.addWidget(btn_open_dir)

        btn_close = QPushButton("Close")
        btn_close.setStyleSheet(
            "QPushButton { background-color: #238636; color: white; border-radius: 6px; "
            "padding: 6px 16px; font-weight: bold; } QPushButton:hover { background-color: #2ea043; }"
        )
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)
        lay.addLayout(btn_row)

        self._raw_md = ""
        self._load_selected()

    def _current_path(self) -> Path | None:
        if not self._paths:
            return None
        if self._file_combo is not None:
            p = str(self._file_combo.currentData() or "")
            return Path(p) if p else Path(self._paths[0])
        return Path(self._paths[0])

    def _load_selected(self) -> None:
        cur = self._current_path()
        if cur and cur.is_file():
            self._raw_md = cur.read_text(encoding="utf-8", errors="replace")
            self._browser.setMarkdown(self._raw_md)
        else:
            self._raw_md = ""
            self._browser.setPlainText("Insights file not found.")

    def _copy_current(self) -> None:
        if self._raw_md:
            QApplication.clipboard().setText(self._raw_md)
            self._status_lbl.setText("✓ Copied Markdown to clipboard")

    def _open_current_file(self) -> None:
        cur = self._current_path()
        if cur and cur.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(cur)))

    def _open_current_folder(self) -> None:
        cur = self._current_path()
        if cur and cur.parent.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(cur.parent)))


_ACTIVE_BG_THREADS: set[QThread] = set()


class _BYOKTestWorker(QThread):
    """Background verifier so BYOK key/endpoint checks never block or freeze the Qt GUI thread."""

    sig_done = Signal(bool, str, dict)

    def __init__(self, cfg: dict, timeout_sec: float = 45.0) -> None:
        super().__init__(None)
        self._cfg = dict(cfg)
        self._timeout_sec = timeout_sec

    def run(self) -> None:
        try:
            reply = byok_chat_completion(
                self._cfg,
                "Reply in 5 words or fewer.",
                "Confirm connection is active.",
                timeout_sec=self._timeout_sec,
                is_ping=True,
            )
            self.sig_done.emit(True, reply, self._cfg)
        except Exception as exc:
            safe_err = _redact_secrets(str(exc), str(self._cfg.get("api_key") or ""))
            self.sig_done.emit(False, safe_err, self._cfg)


class BYOKSettingsDialog(QDialog):
    """Portable dialog for BYOK API setup (1-click Gemini / Fireworks / NIM / Custom) & 1-click MCP."""

    def __init__(self, settings: QSettings, parent=None) -> None:
        super().__init__(parent)
        self._settings = settings
        self._testing = False
        self.setWindowTitle("AI Post-Analysis (BYOK) & Local MCP Bridge")
        self.resize(610, 520)

        root = QVBoxLayout(self)
        root.setSpacing(10)

        intro = QLabel(
            "Set up anytime before or after transcribing: Blaze ASR calls your chosen LLM after GPU "
            "transcription to write separate <b>_insights.md</b> and <b>_insights.json</b> files. "
            "Keys are OS-encrypted locally (Windows DPAPI) and never logged."
        )
        intro.setWordWrap(True)
        intro.setProperty("role", "muted")
        intro.setStyleSheet("font-size: 11px;")
        root.addWidget(intro)

        # ── Feature A: 1-Click Google Gemini & Provider Key Portal Bar ────
        quick_bar = QHBoxLayout()
        quick_bar.setSpacing(8)
        self._btn_gemini_quick = QPushButton("✨ 1-Click Google Gemini Setup")
        self._btn_gemini_quick.setStyleSheet(
            "QPushButton { background-color: #1f6feb; color: white; border-radius: 6px; "
            "padding: 5px 12px; font-weight: bold; font-size: 11px; } "
            "QPushButton:hover { background-color: #388bfd; }"
        )
        self._btn_gemini_quick.setToolTip(
            "Select Google Gemini 3.5 Flash-Lite and open Google AI Studio to grab a free API key"
        )
        self._btn_gemini_quick.clicked.connect(self._on_quick_gemini_setup)
        quick_bar.addWidget(self._btn_gemini_quick)

        self._btn_get_key = QPushButton("🔑 Get API Key ↗")
        self._btn_get_key.setProperty("class", "smallBtn")
        self._btn_get_key.clicked.connect(self._on_open_key_portal)
        quick_bar.addWidget(self._btn_get_key)
        quick_bar.addStretch()
        root.addLayout(quick_bar)

        form = QFormLayout()
        form.setSpacing(9)

        self._provider_combo = QComboBox()
        for key, info in BYOK_PROVIDERS.items():
            self._provider_combo.addItem(info["label"], key)
        form.addRow("Provider:", self._provider_combo)

        self._url_edit = QLineEdit()
        self._url_edit.setPlaceholderText("https://generativelanguage.googleapis.com/v1beta")
        form.addRow("Endpoint URL:", self._url_edit)

        self._model_edit = QLineEdit()
        self._model_edit.setPlaceholderText("Model ID (e.g. gemini-3.5-flash-lite)")
        form.addRow("Model ID:", self._model_edit)

        key_row = QHBoxLayout()
        key_row.setSpacing(6)
        self._key_edit = QLineEdit()
        self._key_edit.setEchoMode(QLineEdit.Password)
        self._key_edit.setPlaceholderText("Paste API key (DPAPI-encrypted in local settings.ini)")
        self._btn_paste_verify = QPushButton("📋 Paste & Verify")
        self._btn_paste_verify.setProperty("class", "smallBtn")
        self._btn_paste_verify.setToolTip(
            "Paste API key from clipboard, auto-detect provider, verify connection, and encrypt"
        )
        self._btn_paste_verify.clicked.connect(self._on_paste_and_verify)
        self._btn_toggle_key = QPushButton("Show")
        self._btn_toggle_key.setProperty("class", "smallBtn")
        self._btn_toggle_key.setFixedWidth(56)
        self._btn_toggle_key.clicked.connect(self._toggle_key_visibility)
        key_row.addWidget(self._key_edit, stretch=1)
        key_row.addWidget(self._btn_paste_verify)
        key_row.addWidget(self._btn_toggle_key)
        form.addRow("API Key:", key_row)

        self._prompt_edit = QPlainTextEdit()
        self._prompt_edit.setPlaceholderText(
            "Optional focus instructions (e.g. 'Focus on customer objections, pricing numbers, and next steps')"
        )
        self._prompt_edit.setFixedHeight(68)
        form.addRow("Custom Focus:", self._prompt_edit)

        root.addLayout(form)

        # ── Feature B: 1-Click Local MCP Agent Bridge (Zero API Keys) ─────
        mcp_frame = QFrame()
        mcp_frame.setObjectName("mcpCard")
        mcp_lay = QVBoxLayout(mcp_frame)
        mcp_lay.setContentsMargins(12, 8, 12, 8)
        mcp_lay.setSpacing(6)

        mcp_hdr = QHBoxLayout()
        mcp_title = QLabel(
            "<b>🔌 Local MCP Bridge</b>  "
            f"<span style='color:{_theme_color('muted')}; font-size:11px;'>"
            "(Exposes local transcription & bundles to AI agents — zero API keys exposed)</span>"
        )
        mcp_title.setStyleSheet("border: none; background: transparent;")
        mcp_hdr.addWidget(mcp_title)
        mcp_lay.addLayout(mcp_hdr)

        mcp_btns = QHBoxLayout()
        mcp_btns.setSpacing(8)
        self._btn_mcp_connect = QPushButton("🔌 1-Click Connect MCP (Antigravity / Gemini CLI / Claude / Cursor)")
        self._btn_mcp_connect.setProperty("class", "smallBtn")
        self._btn_mcp_connect.clicked.connect(self._on_connect_mcp)
        mcp_btns.addWidget(self._btn_mcp_connect)

        self._btn_mcp_copy = QPushButton("📋 Copy MCP JSON")
        self._btn_mcp_copy.setProperty("class", "smallBtn")
        self._btn_mcp_copy.setToolTip("Copy MCP config JSON snippet for ChatGPT / Windsurf / Cline / other tools")
        self._btn_mcp_copy.clicked.connect(self._on_copy_mcp_json)
        mcp_btns.addWidget(self._btn_mcp_copy)
        mcp_btns.addStretch()
        mcp_lay.addLayout(mcp_btns)
        root.addWidget(mcp_frame)

        self._test_lbl = QLabel("")
        self._test_lbl.setWordWrap(True)
        self._test_lbl.setStyleSheet(f"color: {_theme_color('muted')}; font-size: 11px;")
        root.addWidget(self._test_lbl)
        root.addStretch()

        # Load current portable settings before connecting provider preset auto-fill
        saved_prov = str(self._settings.value("byok/provider", "gemini"))
        prov_idx = self._provider_combo.findData(saved_prov)
        if prov_idx >= 0:
            self._provider_combo.setCurrentIndex(prov_idx)
        preset = BYOK_PROVIDERS.get(saved_prov, BYOK_PROVIDERS["gemini"])
        saved_url = str(self._settings.value("byok/base_url", preset["base_url"]))
        self._url_edit.setText(saved_url)
        saved_mdl = str(self._settings.value("byok/model", preset["default_model"]))
        if (
            saved_prov == "gemini"
            and "aiplatform.googleapis.com" not in saved_url.lower()
            and saved_mdl in (
                "gemini-1.5-flash",
                "gemini-2.0-flash",
                "gemini-2.5-flash",
                "gemini-flash-latest",
                "gemini-3.8-flash",
                "gemini-3.7-flash",
            )
        ):
            saved_mdl = preset["default_model"]
        self._model_edit.setText(saved_mdl)
        self._key_edit.setText(_unprotect_secret(str(self._settings.value("byok/api_key", ""))))
        self._prompt_edit.setPlainText(str(self._settings.value("byok/custom_prompt", "")))
        self._refresh_key_portal_button(saved_prov)

        self._provider_combo.currentIndexChanged.connect(self._on_provider_changed)

        btns = QHBoxLayout()
        self._btn_test = QPushButton("⚡ Test Connection")
        self._btn_test.clicked.connect(self._on_test_connection)
        btns.addWidget(self._btn_test)
        btns.addStretch()

        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        btn_save = QPushButton("Save")
        btn_save.setStyleSheet(
            "QPushButton { background-color: #238636; color: white; border-radius: 6px; "
            "padding: 6px 18px; font-weight: bold; } QPushButton:hover { background-color: #2ea043; }"
        )
        btn_save.clicked.connect(self._on_save)
        btns.addWidget(btn_cancel)
        btns.addWidget(btn_save)
        root.addLayout(btns)

    def _refresh_key_portal_button(self, prov: str) -> None:
        preset = BYOK_PROVIDERS.get(prov, BYOK_PROVIDERS["gemini"])
        key_url = preset.get("key_url", "")
        lbl = preset.get("key_btn_label") or "🔑 Get API Key ↗"
        self._btn_get_key.setText(lbl)
        self._btn_get_key.setVisible(bool(key_url))

    def _on_quick_gemini_setup(self) -> None:
        idx = self._provider_combo.findData("gemini")
        if idx >= 0:
            self._provider_combo.setCurrentIndex(idx)
        self._on_provider_changed()
        QDesktopServices.openUrl(QUrl("https://aistudio.google.com/apikey"))
        self._test_lbl.setStyleSheet(f"color: {_theme_color('info')}; font-size: 11px;")
        self._test_lbl.setText(
            "Opened Google AI Studio in your browser → click 'Create API Key', copy it, then click '📋 Paste & Verify'."
        )

    def _on_open_key_portal(self) -> None:
        prov = str(self._provider_combo.currentData())
        key_url = BYOK_PROVIDERS.get(prov, {}).get("key_url", "")
        if key_url:
            QDesktopServices.openUrl(QUrl(key_url))

    def _on_paste_and_verify(self) -> None:
        raw_clip = (QApplication.clipboard().text() or "").strip()
        clip = raw_clip
        # Gracefully extract API key even if the user clicked "Copy cURL quickstart" instead of "Copy key"
        if "\n" in raw_clip or "curl " in raw_clip.lower():
            hdr_match = re.search(
                r"(?:x-goog-api-key|authorization\s*:\s*bearer)\s*[:=]?\s*['\"]?([A-Za-z0-9._\-]{16,})",
                raw_clip,
                flags=re.IGNORECASE,
            )
            tok_match = _SECRET_TOKEN_RE.search(raw_clip)
            if hdr_match:
                clip = hdr_match.group(1).strip()
            elif tok_match:
                clip = tok_match.group(1).strip()

        if not clip or "\n" in clip or " " in clip or len(clip) > 512:
            self._test_lbl.setStyleSheet(f"color: {_theme_color('err')}; font-size: 11px;")
            self._test_lbl.setText("✕ Clipboard does not contain a valid API key.")
            return

        # Auto-select matching provider preset for unambiguous vendor key prefixes (including Google AQ. auth keys)
        cur_prov = str(self._provider_combo.currentData())
        detected_prov: str | None = None
        if clip.startswith(("AIza", "AQ.")) and cur_prov != "gemini":
            detected_prov = "gemini"
        elif clip.startswith("nvapi-") and cur_prov not in ("nvidia", "custom"):
            detected_prov = "nvidia"
        elif clip.startswith("fw_") and cur_prov not in ("fireworks", "custom"):
            detected_prov = "fireworks"
        elif clip.startswith("sk-") and cur_prov in ("gemini", "fireworks", "nvidia", "local"):
            detected_prov = "openai"

        if detected_prov:
            d_idx = self._provider_combo.findData(detected_prov)
            if d_idx >= 0:
                self._provider_combo.setCurrentIndex(d_idx)

        active_prov = detected_prov or cur_prov
        if (
            active_prov == "gemini"
            and "aiplatform.googleapis.com" not in self._url_edit.text().lower()
            and self._model_edit.text().strip() in (
                "gemini-1.5-flash",
                "gemini-2.0-flash",
                "gemini-2.5-flash",
                "gemini-flash-latest",
                "gemini-3.8-flash",
                "gemini-3.7-flash",
            )
        ):
            self._model_edit.setText(BYOK_PROVIDERS["gemini"]["default_model"])

        self._key_edit.setText(clip)
        if self._on_test_connection():
            self._persist_settings_quietly()
            self._test_lbl.setText(self._test_lbl.text() + " (Saved & DPAPI-encrypted)")

    def _on_connect_mcp(self) -> None:
        res = detect_and_register_mcp_clients()
        updated = res.get("updated", [])
        skipped = res.get("skipped", [])
        if updated:
            names = ", ".join(lbl for lbl, _p in updated)
            msg = f"✓ Connected Blaze ASR MCP to: {names}. Restart your AI client to load tools."
            if skipped:
                msg += " (Skipped: " + ", ".join(f"{l}: {e}" for l, e in skipped) + ")"
            self._test_lbl.setStyleSheet(f"color: {_theme_color('ok')}; font-size: 11px;")
            self._test_lbl.setText(msg)
        else:
            self._on_copy_mcp_json()
            self._test_lbl.setStyleSheet(f"color: {_theme_color('info')}; font-size: 11px;")
            self._test_lbl.setText(
                "No local Antigravity / Gemini CLI / Claude / Cursor folder detected — copied MCP JSON to clipboard instead."
            )

    def _on_copy_mcp_json(self) -> None:
        snippet = json.dumps({"mcpServers": {"blaze-asr": build_mcp_server_entry()}}, indent=2)
        QApplication.clipboard().setText(snippet)
        self._test_lbl.setStyleSheet(f"color: {_theme_color('ok')}; font-size: 11px;")
        self._test_lbl.setText("✓ Copied Blaze ASR MCP config JSON to clipboard (zero API keys included).")

    def _toggle_key_visibility(self) -> None:
        if self._key_edit.echoMode() == QLineEdit.Password:
            self._key_edit.setEchoMode(QLineEdit.Normal)
            self._btn_toggle_key.setText("Hide")
        else:
            self._key_edit.setEchoMode(QLineEdit.Password)
            self._btn_toggle_key.setText("Show")

    def _on_provider_changed(self) -> None:
        prov = str(self._provider_combo.currentData())
        preset = BYOK_PROVIDERS.get(prov, BYOK_PROVIDERS["gemini"])
        if prov != "custom":
            self._url_edit.setText(preset["base_url"])
            self._model_edit.setText(preset["default_model"])
        self._refresh_key_portal_button(prov)
        env_hint = preset.get("env_key", "BLAZE_BYOK_API_KEY")
        if preset.get("requires_key") == "0":
            self._key_edit.setPlaceholderText("Optional for local Ollama / LM Studio")
        else:
            self._key_edit.setPlaceholderText(f"Paste API key (or set {env_hint} env var)")

    def _collect_draft_config(self) -> dict:
        prov = str(self._provider_combo.currentData())
        preset = BYOK_PROVIDERS.get(prov, BYOK_PROVIDERS["gemini"])
        return {
            "enabled": True,
            "provider": prov,
            "base_url": self._url_edit.text().strip() or preset["base_url"],
            "model": self._model_edit.text().strip() or preset["default_model"],
            "api_key": self._key_edit.text().strip(),
            "custom_prompt": self._prompt_edit.toPlainText().strip(),
        }

    def _on_test_connection(self) -> bool:
        if self._testing:
            return False
        cfg = self._collect_draft_config()
        self._testing = True
        self._btn_test.setEnabled(False)
        self._btn_paste_verify.setEnabled(False)
        self._test_lbl.setStyleSheet(f"color: {_theme_color('muted')}; font-size: 11px;")
        self._test_lbl.setText("⏳ Verifying API key & endpoint…")

        outcome: dict[str, object] = {"done": False, "ok": False, "msg": "", "cfg": cfg}
        loop = QEventLoop(self)
        worker = _BYOKTestWorker(cfg, timeout_sec=45.0)
        _ACTIVE_BG_THREADS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_BG_THREADS.discard(w))

        def _handle_done(ok: bool, msg: str, updated_cfg: dict) -> None:
            outcome["done"] = True
            outcome["ok"] = ok
            outcome["msg"] = msg
            outcome["cfg"] = updated_cfg
            if loop.isRunning():
                loop.quit()

        worker.sig_done.connect(_handle_done)
        self.finished.connect(loop.quit)
        worker.start()
        if not outcome["done"]:
            loop.exec()
        try:
            self.finished.disconnect(loop.quit)
        except Exception:
            pass

        self._testing = False
        if not outcome["done"]:
            return False

        self._btn_test.setEnabled(True)
        self._btn_paste_verify.setEnabled(True)
        updated_cfg = outcome["cfg"] if isinstance(outcome["cfg"], dict) else cfg
        if outcome["ok"]:
            resolved_url = str(updated_cfg.get("_resolved_base_url") or "").strip()
            if resolved_url and resolved_url != self._url_edit.text().strip():
                self._url_edit.setText(resolved_url)
            resolved_mdl = str(updated_cfg.get("_resolved_model") or "").strip()
            if resolved_mdl and resolved_mdl != self._model_edit.text().strip():
                self._model_edit.setText(resolved_mdl)
            preview = _redact_secrets(str(outcome["msg"]).replace("\n", " ")[:90], cfg["api_key"])
            self._test_lbl.setStyleSheet(f"color: {_theme_color('ok')}; font-size: 11px;")
            mdl_note = f" [{resolved_mdl}]" if resolved_mdl else ""
            self._test_lbl.setText(f"✓ Connected!{mdl_note} Model replied: {preview}")
            return True

        self._test_lbl.setStyleSheet(f"color: {_theme_color('err')}; font-size: 11px;")
        self._test_lbl.setText(
            f"✕ Connection failed: {_redact_secrets(str(outcome['msg']), cfg['api_key'])}"
        )
        return False

    def _persist_settings_quietly(self) -> bool:
        cfg = self._collect_draft_config()
        try:
            clean_url = _sanitize_endpoint_url(cfg["base_url"], has_api_key=bool(cfg["api_key"]))
        except Exception as exc:
            self._test_lbl.setStyleSheet(f"color: {_theme_color('err')}; font-size: 11px;")
            self._test_lbl.setText(f"✕ Invalid endpoint: {_redact_secrets(str(exc), cfg['api_key'])}")
            return False
        self._settings.setValue("byok/provider", cfg["provider"])
        self._settings.setValue("byok/base_url", clean_url)
        self._settings.setValue("byok/model", cfg["model"])
        self._settings.setValue("byok/api_key", _protect_secret(cfg["api_key"]))
        self._settings.setValue("byok/custom_prompt", cfg["custom_prompt"])
        self._settings.sync()
        if not IS_WINDOWS:
            try:
                os.chmod(str(RUNTIME_ROOT / "settings.ini"), 0o600)
            except OSError:
                pass
        return True

    def _on_save(self) -> None:
        if self._persist_settings_quietly():
            self.accept()



class BlazeASRApp(QMainWindow):
    """Main application window."""

    def __init__(self) -> None:
        super().__init__()
        settings_path = RUNTIME_ROOT / "settings.ini"
        first_portable_init = (not settings_path.exists()) or (settings_path.stat().st_size == 0)
        self.settings = QSettings(str(settings_path), QSettings.IniFormat)
        if first_portable_init:
            self._migrate_legacy_registry_settings()

        self.setWindowTitle("Blaze ASR")

        # Load and set window icon
        icon_path = BUNDLE_ROOT / "logo.ico"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self.resize(830, 595)
        self.setMinimumSize(QSize(720, 540))

        self._filepath: str | None = None
        self._filepaths: list[str] = []
        self._batch_finished_prev: bool = False
        self._worker: TranscriptionWorker | GGUFTranscriptionWorker | None = None
        self._dl_worker: DownloadWorker | None = None
        self._dl_target_engine: str | None = None
        self._progress_anim: QPropertyAnimation | None = None
        self._cancelling: bool = False
        self._closing: bool = False
        self._force_quit: bool = False
        self._vtt_ctrl = None
        self._last_insights_files: list[str] = []
        self._last_output_dir: str | None = None

        self._device, self._compute_type, self._device_label = detect_gpu()
        self._theme = "light" if str(self.settings.value("ui/theme", "dark")).lower() == "light" else "dark"
        _apply_app_theme(self._theme)

        self._build_ui()
        self.apply_theme(self._theme)
        self._refresh_models()
        self._startup_checks()

    def _migrate_legacy_registry_settings(self) -> None:
        """One-time read-only copy of BYOM model paths from legacy QSettings if present."""
        try:
            legacy = QSettings("BlazeASR", "BlazeASR")
            for eng in ("faster", "gguf"):
                key = f"external_models_{eng}"
                vals = legacy.value(key, [])
                if isinstance(vals, str):
                    vals = [vals]
                valid = [v for v in vals if isinstance(v, str) and validate_model(eng, v)[0]]
                if valid:
                    self.settings.setValue(key, valid)
            self.settings.sync()
        except Exception as exc:
            log.debug("Legacy settings migration skipped: %s", exc)

    # ══════════════════════════════════════════════════════════════════════
    # UI CONSTRUCTION
    # ══════════════════════════════════════════════════════════════════════
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(28, 20, 28, 20)
        root.setSpacing(0)

        # ── Header: title + device badge + theme toggle ───────────────────
        header = QHBoxLayout()
        title_layout = QVBoxLayout()
        title_layout.setSpacing(2)
        title_layout.setContentsMargins(0, 0, 0, 0)

        title = QLabel("Blaze ASR")
        title.setObjectName("appTitle")
        title.setFont(QFont("Segoe UI", 18, QFont.Bold))
        title_layout.addWidget(title)

        subtitle = QLabel("The fastest GPU Transcriber GUI on earth")
        subtitle.setFont(QFont("Segoe UI", 9, QFont.Medium))
        subtitle.setProperty("role", "muted")
        title_layout.addWidget(subtitle)

        header.addLayout(title_layout)
        header.addStretch()

        self._device_lbl = QLabel(
            f'<span style="color:{_theme_color("ok")};">●</span>  {self._device_label}'
        )
        self._device_lbl.setFont(QFont("Segoe UI", 11))
        self._device_lbl.setProperty("role", "muted")
        header.addWidget(self._device_lbl)

        header.addSpacing(10)
        self._btn_vtt = QPushButton("🎙 Voice-to-Text")
        self._btn_vtt.setProperty("class", "smallBtn")
        self._btn_vtt.setToolTip(
            "Switch to compact floating Voice-to-Text bar (Speak → Hold → Paste into any active window)"
        )
        self._btn_vtt.clicked.connect(self.switch_to_voice_to_text)
        header.addWidget(self._btn_vtt)

        header.addSpacing(6)
        chrome_linked = (
            str(self.settings.value("chrome/native_linked", "false")).lower() == "true"
            and (RUNTIME_ROOT / "extension" / "com.blazeasr.native.json").is_file()
        )
        self._btn_takeover_chrome = QPushButton(
            "⚡ Chrome Linked" if chrome_linked else "⚡ Take Over Chrome"
        )
        self._btn_takeover_chrome.setProperty("class", "smallBtn")
        self._btn_takeover_chrome.setToolTip(
            "Link Blaze Desktop to the Chrome Extension so Chrome's toolbar button calls your "
            "powerful local Desktop GPU / 1 GB+ model instead of the lightweight in-browser model"
        )
        self._btn_takeover_chrome.clicked.connect(self.connect_chrome_extension)
        header.addWidget(self._btn_takeover_chrome)

        header.addSpacing(4)
        self._btn_chrome_store = QPushButton("🧩")
        self._btn_chrome_store.setProperty("class", "smallBtn")
        self._btn_chrome_store.setFixedWidth(34)
        self._btn_chrome_store.setToolTip(
            "Install the Blaze ASR Chrome Extension from the Chrome Web Store"
        )
        self._btn_chrome_store.clicked.connect(self._open_chrome_web_store)
        header.addWidget(self._btn_chrome_store)

        header.addSpacing(6)
        self._btn_theme = QPushButton("☀️ Light")
        self._btn_theme.setProperty("class", "smallBtn")
        self._btn_theme.setToolTip("Switch between Dark and Light appearance")
        self._btn_theme.clicked.connect(self._toggle_theme)
        header.addWidget(self._btn_theme)
        root.addLayout(header)
        root.addSpacing(14)

        # ── Engine Selection ──────────────────────────────────────────────
        engine_row = QHBoxLayout()
        engine_lbl = QLabel("Engine:")
        engine_lbl.setFont(QFont("Segoe UI", 11))
        engine_lbl.setProperty("role", "muted")
        engine_lbl.setFixedWidth(50)
        engine_row.addWidget(engine_lbl)
        
        self._engine_group = QButtonGroup(self)
        self._rb_gguf = QRadioButton("🔥 NVIDIA Native GGUF")
        self._rb_gguf.setFont(QFont("Segoe UI", 11))
        self._rb_gguf.setToolTip(
            "Fastest NVIDIA GPU transcription via bundled CUDA engine (Parakeet Q8, etc.).\n"
            "Supports speaker diarization and millisecond word/segment timestamps.\n"
            "Use ⬇ Download for LTS models or BYOM... for validated F16 / Q4_K_M GGUF files."
        )
        self._rb_faster = QRadioButton("🐢 CPU Whisper")
        self._rb_faster.setFont(QFont("Segoe UI", 11))
        self._rb_faster.setToolTip(
            "Safe-mode INT8 CPU fallback using Faster-Whisper (CTranslate2).\n"
            "Slower than NVIDIA GGUF, but bypasses GPU drivers completely — switch to this\n"
            "if you encounter GPU/VRAM issues or need 99-language fallback immediately."
        )
        if self._device == "cuda":
            self._rb_gguf.setChecked(True)
        else:
            self._rb_faster.setChecked(True)

        self._engine_group.addButton(self._rb_gguf, 0)
        self._engine_group.addButton(self._rb_faster, 1)

        self._btn_engine_info = QPushButton("📋 Model Helper Card")
        self._btn_engine_info.setObjectName("infoBtn")
        self._btn_engine_info.clicked.connect(self._show_engine_info)
        self._btn_engine_info.setToolTip("Compare Size, Speed (per 1-hr clip), Accuracy & BYOM guidance")

        engine_row.addWidget(self._rb_gguf)
        engine_row.addWidget(self._rb_faster)
        engine_row.addSpacing(10)
        engine_row.addWidget(self._btn_engine_info)
        engine_row.addStretch()
        root.addLayout(engine_row)
        root.addSpacing(14)
        
        self._engine_group.buttonClicked.connect(self._refresh_models)

        # ── Model row: combo + folder + download ──────────────────────────
        model_row = QHBoxLayout()
        model_row.setSpacing(8)

        model_lbl = QLabel("Model:")
        model_lbl.setFont(QFont("Segoe UI", 11))
        model_lbl.setProperty("role", "muted")
        model_lbl.setFixedWidth(50)
        model_row.addWidget(model_lbl)

        self._model_combo = QComboBox()
        self._model_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self._model_combo.setMinimumContentsLength(18)
        self._model_combo.currentTextChanged.connect(self._model_combo.setToolTip)
        model_row.addWidget(self._model_combo, stretch=1)

        self._folder_btn = QPushButton("BYOM...")
        self._folder_btn.setProperty("class", "smallBtn")
        self._folder_btn.setToolTip("Bring Your Own Model: Select an external model file or folder")
        self._folder_btn.clicked.connect(self._open_models_folder)
        model_row.addWidget(self._folder_btn)

        self._refresh_btn = QPushButton("🔄")
        self._refresh_btn.setProperty("class", "smallBtn")
        self._refresh_btn.setToolTip("Rescan models folder")
        self._refresh_btn.setFixedWidth(36)
        self._refresh_btn.clicked.connect(self._refresh_models)
        model_row.addWidget(self._refresh_btn)

        self._dl_btn = QPushButton("⬇ Download")
        self._dl_btn.setProperty("class", "smallBtn")
        self._dl_btn.setToolTip("Download LTS 🔥 NVIDIA Parakeet (Q8) or 🐢 CPU Whisper models from HuggingFace")
        self._dl_btn.clicked.connect(self._on_download)
        model_row.addWidget(self._dl_btn)

        root.addLayout(model_row)
        root.addSpacing(14)

        # ── Drop zone + Batch Queue controls ─────────────────────────────
        self._drop = DropZone()
        self._drop.paths_dropped.connect(self._on_paths_dropped)

        shadow = QGraphicsDropShadowEffect(self._drop)
        shadow.setBlurRadius(30)
        shadow.setColor(QColor(0, 0, 0, 80))
        shadow.setOffset(0, 4)
        self._drop.setGraphicsEffect(shadow)
        self._drop_shadow = shadow
        root.addWidget(self._drop, stretch=1)
        root.addSpacing(8)

        queue_row = QHBoxLayout()
        queue_row.setSpacing(8)
        self._queue_lbl = QLabel("Queue empty")
        self._queue_lbl.setFont(QFont("Segoe UI", 10))
        self._queue_lbl.setProperty("role", "muted")
        queue_row.addWidget(self._queue_lbl)
        queue_row.addStretch()

        self._add_files_btn = QPushButton("+ Add Files…")
        self._add_files_btn.setProperty("class", "smallBtn")
        self._add_files_btn.setToolTip("Append one or more media files to the batch queue")
        self._add_files_btn.clicked.connect(self._on_add_files_clicked)
        queue_row.addWidget(self._add_files_btn)

        self._add_folder_btn = QPushButton("📁 Add Folder…")
        self._add_folder_btn.setProperty("class", "smallBtn")
        self._add_folder_btn.setToolTip("Recursively scan a folder for media files and add them to the queue")
        self._add_folder_btn.clicked.connect(self._on_add_folder_clicked)
        queue_row.addWidget(self._add_folder_btn)

        self._clear_queue_btn = QPushButton("✕ Clear")
        self._clear_queue_btn.setProperty("class", "smallBtn")
        self._clear_queue_btn.setToolTip("Clear all queued media files")
        self._clear_queue_btn.setEnabled(False)
        self._clear_queue_btn.clicked.connect(self._clear_queue)
        queue_row.addWidget(self._clear_queue_btn)

        root.addLayout(queue_row)
        root.addSpacing(12)

        # ── Format checkboxes & Grouping ─────────────────────────────────
        fmt_row = QHBoxLayout()
        fmt_row.setSpacing(10)
        fmt_lbl = QLabel("Formats:")
        fmt_lbl.setFont(QFont("Segoe UI", 11))
        fmt_lbl.setProperty("role", "muted")
        fmt_lbl.setFixedWidth(56)
        fmt_row.addWidget(fmt_lbl)

        self._chk_srt = QCheckBox(".srt")
        self._chk_srt.setToolTip("SubRip subtitle file with HH:MM:SS,mmm timestamps")
        self._chk_vtt = QCheckBox(".vtt")
        self._chk_vtt.setToolTip("WebVTT subtitle file with HH:MM:SS.mmm timestamps")
        self._chk_vtt_txt = QCheckBox(".vtt.txt")
        self._chk_vtt_txt.setToolTip(
            "Timestamped WebVTT saved with a .vtt.txt plain-text extension "
            "(for AI/CRM apps that reject .vtt uploads)"
        )
        self._chk_txt = QCheckBox(".txt")
        self._chk_txt.setToolTip("Clean raw prose transcript without timestamps")
        self._chk_md = QCheckBox(".md")
        self._chk_md.setToolTip("Markdown document with metadata header and timestamped speaker blocks")
        self._chk_json = QCheckBox(".json")
        self._chk_json.setToolTip("Structured JSON segments & metadata for APIs, RAG, and MCP pipelines")

        self._format_checkboxes: list[tuple[QCheckBox, str]] = [
            (self._chk_srt, ".srt"),
            (self._chk_vtt, ".vtt"),
            (self._chk_vtt_txt, ".vtt.txt"),
            (self._chk_txt, ".txt"),
            (self._chk_md, ".md"),
            (self._chk_json, ".json"),
        ]
        saved_fmts = self.settings.value("output_formats", None)
        if isinstance(saved_fmts, str):
            saved_fmts = [saved_fmts] if saved_fmts else []
        default_fmts = {".srt", ".vtt", ".txt"}
        active_fmts = set(saved_fmts) if isinstance(saved_fmts, list) and saved_fmts else default_fmts

        for cb, ext in self._format_checkboxes:
            cb.setChecked(ext in active_fmts)
            cb.toggled.connect(self._save_format_preferences)
            fmt_row.addWidget(cb)
        fmt_row.addStretch()

        root.addLayout(fmt_row)
        root.addSpacing(10)

        grp_row = QHBoxLayout()
        grp_row.setSpacing(8)
        grp_lbl = QLabel("Grouping:")
        grp_lbl.setFont(QFont("Segoe UI", 11))
        grp_lbl.setProperty("role", "muted")
        grp_lbl.setToolTip("Timestamp interval grouping for subtitle, Markdown, JSON, and text outputs")
        self._combo_grouping = QComboBox()
        self._combo_grouping.setFont(QFont("Segoe UI", 11))
        self._combo_grouping.addItem("None (Raw)", 0.0)
        self._combo_grouping.addItem("1 sec", 1.0)
        self._combo_grouping.addItem("5 sec", 5.0)
        self._combo_grouping.addItem("10 sec", 10.0)
        self._combo_grouping.addItem("30 sec", 30.0)
        self._combo_grouping.addItem("60 sec", 60.0)
        self._combo_grouping.addItem("120 sec", 120.0)
        self._combo_grouping.addItem("30 min", 1800.0)
        self._combo_grouping.setToolTip(
            "Group sentences into timestamped blocks (never merges different speakers)"
        )
        saved_grp = self.settings.value("grouping_sec", None)
        if saved_grp is not None:
            try:
                grp_val = float(saved_grp)
                for i_grp in range(self._combo_grouping.count()):
                    if abs(float(self._combo_grouping.itemData(i_grp)) - grp_val) < 0.01:
                        self._combo_grouping.setCurrentIndex(i_grp)
                        break
            except (TypeError, ValueError):
                pass
        self._combo_grouping.currentIndexChanged.connect(self._save_format_preferences)
        grp_row.addWidget(grp_lbl)
        grp_row.addWidget(self._combo_grouping)
        grp_row.addStretch()

        self._chk_byok = QCheckBox("✨ AI Insights")
        byok_enabled_raw = self.settings.value("byok/enabled", False)
        byok_enabled = (
            byok_enabled_raw.lower() in ("true", "1", "yes")
            if isinstance(byok_enabled_raw, str)
            else bool(byok_enabled_raw)
        )
        self._chk_byok.setChecked(byok_enabled)
        self._chk_byok.setToolTip(
            "After raw transcription completes, summarize intentions, claims & action items "
            "into separate _insights.md and _insights.json files via BYOK or local LLM"
        )
        self._chk_byok.toggled.connect(self._on_byok_toggled)
        grp_row.addWidget(self._chk_byok)

        self._btn_byok_cfg = QPushButton("🔑 BYOK…")
        self._btn_byok_cfg.setProperty("class", "smallBtn")
        self._btn_byok_cfg.setToolTip(
            "Configure Fireworks.ai, NVIDIA NIM (Nemotron), Gemini, OpenAI, or Local Ollama/LM Studio"
        )
        self._btn_byok_cfg.clicked.connect(self._open_byok_settings)
        grp_row.addWidget(self._btn_byok_cfg)
        self._grp_row = grp_row

        root.addLayout(grp_row)
        root.addSpacing(12)

        # ── GGUF Options ───────────────────────────────────────────
        self._gguf_opts_widget = QWidget()
        gguf_opts_row = QHBoxLayout(self._gguf_opts_widget)
        gguf_opts_row.setContentsMargins(0, 0, 0, 0)
        gguf_opts_row.setSpacing(14)

        self._chk_diarize = QCheckBox("Diarize")
        self._chk_diarize.setFont(QFont("Segoe UI", 11))
        
        lang_lbl = QLabel("Language:")
        lang_lbl.setFont(QFont("Segoe UI", 11))
        lang_lbl.setProperty("role", "muted")
        
        self._combo_lang = QComboBox()
        self._combo_lang.setFont(QFont("Segoe UI", 11))
        self._combo_lang.addItems(["Auto", "en", "es", "fr", "de", "it", "pt", "nl", "ru", "zh", "ja"])
        
        self._chk_punct = QCheckBox("Enable Punctuation")
        self._chk_punct.setChecked(True)
        self._chk_punct.setFont(QFont("Segoe UI", 11))

        gguf_opts_row.addWidget(self._chk_diarize)
        
        lang_layout = QHBoxLayout()
        lang_layout.setSpacing(6)
        lang_layout.addWidget(lang_lbl)
        lang_layout.addWidget(self._combo_lang)
        gguf_opts_row.addLayout(lang_layout)
        
        gguf_opts_row.addWidget(self._chk_punct)
        gguf_opts_row.addStretch()
        
        root.addWidget(self._gguf_opts_widget)
        root.addSpacing(14)
        
        self._engine_group.buttonClicked.connect(self._toggle_gguf_options)
        self._toggle_gguf_options()

        # ── GO / Cancel button ───────────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.setAlignment(Qt.AlignCenter)
        self._go_btn = QPushButton("GO")
        self._go_btn.setObjectName("goBtn")
        self._go_btn.setFixedWidth(200)
        self._go_btn.setEnabled(False)
        self._go_btn.clicked.connect(self._on_go)
        btn_row.addWidget(self._go_btn)
        root.addLayout(btn_row)
        root.addSpacing(12)

        # ── Progress area (hidden until needed) ──────────────────────────
        self._prog_widget = QWidget()
        prog_lay = QVBoxLayout(self._prog_widget)
        prog_lay.setContentsMargins(0, 0, 0, 0)
        prog_lay.setSpacing(6)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setFixedHeight(12)
        prog_lay.addWidget(self._progress_bar)

        status_lay = QHBoxLayout()
        status_lay.setContentsMargins(0, 0, 0, 0)
        
        self._spinner = SpinnerWidget(size=18, color="#00d4aa")
        self._spinner.hide()
        status_lay.addWidget(self._spinner)
        
        self._status_lbl = QLabel("")
        self._status_lbl.setFont(QFont("Segoe UI", 10))
        self._status_lbl.setProperty("role", "muted")
        self._status_lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        status_lay.addWidget(self._status_lbl)
        status_lay.addStretch()

        self._btn_view_insights = QPushButton("✨ View Insights")
        self._btn_view_insights.setStyleSheet(
            "QPushButton { background-color: #1f6feb; color: white; border: none; "
            "border-radius: 5px; padding: 3px 10px; font-size: 11px; font-weight: bold; } "
            "QPushButton:hover { background-color: #388bfd; }"
        )
        self._btn_view_insights.setToolTip("View AI Summary, Speaker Intentions & Action Items")
        self._btn_view_insights.hide()
        self._btn_view_insights.clicked.connect(self._open_last_insights)
        status_lay.addWidget(self._btn_view_insights)

        self._btn_open_out_dir = QPushButton("📂 Open Folder")
        self._btn_open_out_dir.setProperty("class", "smallBtn")
        self._btn_open_out_dir.setToolTip("Open folder containing generated transcript & insights files")
        self._btn_open_out_dir.hide()
        self._btn_open_out_dir.clicked.connect(self._open_last_output_folder)
        status_lay.addWidget(self._btn_open_out_dir)

        prog_lay.addLayout(status_lay)

        self._prog_widget.setVisible(True)
        root.addWidget(self._prog_widget)

    # ══════════════════════════════════════════════════════════════════════
    # APPEARANCE (DARK / LIGHT THEME)
    # ══════════════════════════════════════════════════════════════════════
    def apply_theme(self, mode: str) -> None:
        resolved = _apply_app_theme(mode)
        self._theme = resolved
        self._drop.set_theme(resolved)
        self._drop_shadow.setColor(QColor(0, 0, 0, 22 if resolved == "light" else 80))
        self._spinner._color = QColor(_theme_color("ok"))
        self._spinner.update()
        self._device_lbl.setText(
            f'<span style="color:{_theme_color("ok")};">●</span>  {self._device_label}'
        )
        self._btn_theme.setText("🌙 Dark" if resolved == "light" else "☀️ Light")
        if self._vtt_ctrl is not None:
            self._vtt_ctrl.apply_theme(resolved)

    def _set_theme_mode(self, next_mode: str) -> None:
        self.settings.setValue("ui/theme", next_mode)
        self.settings.sync()
        self.apply_theme(next_mode)

    def _toggle_theme(self) -> None:
        next_mode = "light" if self._theme == "dark" else "dark"
        self._set_theme_mode(next_mode)

    # ══════════════════════════════════════════════════════════════════════
    # REFRESH / MODELS
    # ══════════════════════════════════════════════════════════════════════
    def _show_engine_info(self) -> None:
        dialog = EngineInfoDialog(self)
        dialog.exec()
        
    def _toggle_gguf_options(self) -> None:
        is_gguf = self._get_active_engine() == "gguf"
        self._gguf_opts_widget.setEnabled(is_gguf)

    def _get_active_engine(self) -> str:
        return "faster" if self._rb_faster.isChecked() else "gguf"

    def _refresh_models(self) -> None:
        self._model_combo.clear()
        engine = self._get_active_engine()
        models = scan_models(engine)

        # Inject validated external models from portable settings.ini
        external_models = self.settings.value(f"external_models_{engine}", [])
        if isinstance(external_models, str):
            external_models = [external_models]
        elif external_models is None:
            external_models = []
        valid_external = [
            m for m in external_models
            if isinstance(m, str) and validate_model(engine, m)[0]
        ]
        if len(valid_external) != len(external_models):
            self.settings.setValue(f"external_models_{engine}", valid_external)
            self.settings.sync()
        models.extend(valid_external)

        if models:
            self._model_combo.addItems(sorted(list(set(models))))
            self._model_combo.setEnabled(True)
        else:
            self._model_combo.addItem(f"No {engine} models found")
            self._model_combo.setEnabled(False)
        self._update_go_state()

    def _open_models_folder(self) -> None:
        engine = self._get_active_engine()

        if engine == "faster":
            selected = QFileDialog.getExistingDirectory(
                self,
                "Select Faster-Whisper (CTranslate2) Model Folder",
                "",
            )
            if not selected:
                return
            candidate_path = str(Path(selected).resolve())
        else:
            selected, _ = QFileDialog.getOpenFileName(
                self,
                "Select GGUF ASR Model File",
                "",
                "GGUF Models (*.gguf);;All Files (*.*)",
            )
            if not selected:
                return
            candidate_path = str(Path(selected).resolve())

        is_valid, reason = validate_model(engine, candidate_path)
        if not is_valid:
            log.warning("BYOM validation rejected %s (%s): %s", candidate_path, engine, reason)
            QMessageBox.warning(self, "Incompatible Model", reason)
            return

        external_models = self.settings.value(f"external_models_{engine}", [])
        if isinstance(external_models, str):
            external_models = [external_models]
        elif external_models is None:
            external_models = []

        if candidate_path not in external_models:
            external_models.append(candidate_path)
            self.settings.setValue(f"external_models_{engine}", external_models)
            self.settings.sync()

        self._refresh_models()
        idx = self._model_combo.findText(candidate_path)
        if idx >= 0:
            self._model_combo.setCurrentIndex(idx)
        if self._vtt_ctrl is not None:
            self._vtt_ctrl.refresh_after_download()

    def _save_format_preferences(self) -> None:
        selected = [ext for cb, ext in self._format_checkboxes if cb.isChecked()]
        self.settings.setValue("output_formats", selected)
        self.settings.setValue("grouping_sec", float(self._combo_grouping.currentData()))
        self.settings.sync()

    # ══════════════════════════════════════════════════════════════════════
    # DOWNLOADER  (Unified 🔥 NVIDIA GGUF + 🐢 CPU Whisper LTS menu)
    # ══════════════════════════════════════════════════════════════════════
    def _on_download(self) -> None:
        items = [
            f"{short}  |  {desc}  ({repo})"
            for _eng, repo, short, desc, _fname in DOWNLOADABLE_MODELS_UNIFIED
        ]
        default_idx = 0 if self._get_active_engine() == "gguf" else len(DOWNLOADABLE_MODELS_GGUF)
        item, ok = QInputDialog.getItem(
            self,
            "Download Starter LTS Model",
            "Select an 🔥 NVIDIA GPU (Q8) or 🐢 CPU Fallback model to download:",
            items,
            min(default_idx, max(len(items) - 1, 0)),
            False,
        )
        if not ok or not item:
            return

        idx = items.index(item)
        target_engine, repo_id, _short, _desc, single_file = DOWNLOADABLE_MODELS_UNIFIED[idx]
        display_name = single_file if single_file else repo_id.split("/")[-1]
        target_dir = MODELS_FASTER_DIR if target_engine == "faster" else MODELS_GGUF_DIR

        already_exists = (
            (target_dir / single_file).is_file()
            if single_file
            else (target_dir / display_name).is_dir()
        )
        if already_exists:
            reply = QMessageBox.question(
                self, "Model Exists",
                f"'{display_name}' already exists. Re-download and overwrite?",
            )
            if reply != QMessageBox.Yes:
                return

        self._dl_target_engine = target_engine

        # Lock download UI and reset progress bar before pulsing
        if self._progress_anim and self._progress_anim.state() == QPropertyAnimation.Running:
            self._progress_anim.stop()
        self._dl_btn.setEnabled(False)
        self._dl_btn.setText("⬇ Downloading…")
        self._prog_widget.setVisible(True)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setRange(0, 0)   # indeterminate pulsing until >1 MB file begins
        self._status_lbl.setText(f"Downloading {display_name}…")

        self._dl_worker = DownloadWorker(repo_id, target_dir, filename=single_file)
        self._dl_worker.sig_status.connect(self._on_status)
        self._dl_worker.sig_progress.connect(self._on_progress)
        self._dl_worker.sig_finished.connect(self._on_download_done)
        self._dl_worker.sig_error.connect(self._on_download_error)
        self._prog_widget.setVisible(True)
        self._spinner.start()
        self._dl_worker.start()

    def _on_download_done(self, model_name: str) -> None:
        self._spinner.stop()
        log.info("Download complete: %s", model_name)
        self._dl_btn.setEnabled(True)
        self._dl_btn.setText("⬇ Download")
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(100)
        self._status_lbl.setText(f"✓  Downloaded {model_name}")

        # Auto-switch radio button to match the downloaded model's engine
        if self._dl_target_engine == "gguf" and not self._rb_gguf.isChecked():
            self._rb_gguf.setChecked(True)
            self._toggle_gguf_options()
        elif self._dl_target_engine == "faster" and not self._rb_faster.isChecked():
            self._rb_faster.setChecked(True)
            self._toggle_gguf_options()
        self._dl_target_engine = None

        self._refresh_models()
        # Auto-select the newly downloaded model (with prefix fallback for subfolder GGUFs)
        idx = self._model_combo.findText(model_name)
        if idx < 0:
            idx = self._model_combo.findText(model_name, Qt.MatchStartsWith)
        if idx < 0:
            idx = self._model_combo.findText(model_name, Qt.MatchContains)
        if idx >= 0:
            self._model_combo.setCurrentIndex(idx)
        if self._vtt_ctrl is not None:
            self._vtt_ctrl.refresh_after_download()

    def _on_download_error(self, msg: str) -> None:
        self._spinner.stop()
        log.error("Download error: %s", msg)
        self._dl_target_engine = None
        self._dl_btn.setEnabled(True)
        self._dl_btn.setText("⬇ Download")
        self._progress_bar.setRange(0, 100)
        QMessageBox.critical(self, "Download Failed", msg)

    # ══════════════════════════════════════════════════════════════════════
    # STARTUP CHECKS
    # ══════════════════════════════════════════════════════════════════════
    def _startup_checks(self) -> None:
        """Check for bundled ffmpeg and warn if missing."""
        if ffmpeg_path() is None:
            expected = BIN_DIR / FFMPEG_BIN
            QTimer.singleShot(300, lambda: QMessageBox.warning(
                self, "FFmpeg Not Found",
                f"FFmpeg was not found at the expected location:\n\n"
                f"{expected}\n\n"
                f"Place ffmpeg (and ffprobe) in the bin/ folder\n"
                f"next to app.py for full functionality.",
            ))

    # ══════════════════════════════════════════════════════════════════════
    # FILE & BATCH QUEUE HANDLING
    # ══════════════════════════════════════════════════════════════════════
    def _on_file_dropped(self, path: str) -> None:
        self._on_paths_dropped([path])

    def _on_paths_dropped(self, raw_paths: list[str]) -> None:
        # If the previous batch already completed, replace the finished queue on next drop/click
        replace_existing = self._batch_finished_prev
        self._add_paths_to_queue(raw_paths, replace=replace_existing)

    def _on_add_files_clicked(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(MEDIA_EXTENSIONS))
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Media Files to Queue",
            "",
            f"Media Files ({exts});;All Files (*)",
        )
        if paths:
            self._add_paths_to_queue(paths, replace=False)

    def _on_add_folder_clicked(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Folder of Media Files (Scans Subfolders)",
            "",
        )
        if folder:
            self._add_paths_to_queue([folder], replace=False)

    def _clear_queue(self) -> None:
        self._filepaths.clear()
        self._filepath = None
        self._batch_finished_prev = False
        self._drop.reset_display()
        self._queue_lbl.setText("Queue empty")
        self._clear_queue_btn.setEnabled(False)
        self._update_go_state()

    def _add_paths_to_queue(self, raw_paths: list[str], replace: bool = False) -> None:
        discovered = collect_media_files(raw_paths, recursive=True)
        if not discovered:
            QMessageBox.information(
                self,
                "No Media Files Found",
                "No supported audio or video files were found in the selected path(s).",
            )
            return

        if replace:
            self._filepaths.clear()
        self._batch_finished_prev = False

        existing_norm = {os.path.normcase(p) for p in self._filepaths}
        added = 0
        for p in discovered:
            norm = os.path.normcase(p)
            if norm not in existing_norm:
                existing_norm.add(norm)
                self._filepaths.append(p)
                added += 1

        self._filepath = self._filepaths[0] if self._filepaths else None
        log.info(
            "Queue updated (+%d new, %d total): first=%s",
            added,
            len(self._filepaths),
            self._filepath,
        )
        self._refresh_queue_display()
        self._update_go_state()

    def _refresh_queue_display(self) -> None:
        count = len(self._filepaths)
        if count == 0:
            self._drop.reset_display()
            self._queue_lbl.setText("Queue empty")
            self._clear_queue_btn.setEnabled(False)
            return

        first_path = Path(self._filepaths[0])
        first_name = first_path.name
        if len(first_name) > 46:
            first_name = first_name[:43] + "…"

        if count == 1:
            dur = get_media_duration(self._filepaths[0])
            dur_str = format_duration(dur) if dur else "unknown"
            self._drop.set_queue_info(
                1,
                first_name,
                f"Duration: {dur_str}",
                tooltip=self._filepaths[0],
            )
            self._queue_lbl.setText("1 file queued")
        else:
            total_bytes = 0
            for fp in self._filepaths:
                try:
                    total_bytes += Path(fp).stat().st_size
                except OSError:
                    pass
            size_str = _format_bytes(total_bytes)
            preview_lines = [Path(fp).name for fp in self._filepaths[:15]]
            if count > 15:
                preview_lines.append(f"…and {count - 15} more files")
            tooltip = "Queued files:\n" + "\n".join(preview_lines)
            self._drop.set_queue_info(count, first_name, size_str, tooltip=tooltip)
            self._queue_lbl.setText(f"{count} files queued ({size_str})")

        processing = self._worker is not None and self._worker.isRunning()
        self._clear_queue_btn.setEnabled(not processing and not self._cancelling)

    def _update_go_state(self) -> None:
        """Enable GO only when we have at least one file and a valid model."""
        count = len(self._filepaths)
        has_file = count > 0 or (self._filepath is not None)
        has_model = self._model_combo.isEnabled() and self._model_combo.count() > 0
        processing = self._worker is not None and self._worker.isRunning()
        if not processing and not self._cancelling:
            self._go_btn.setText(f"GO ({count} files)" if count > 1 else "GO")
        self._go_btn.setEnabled(has_file and has_model and not processing and not self._cancelling)

    # ══════════════════════════════════════════════════════════════════════
    # TRANSCRIPTION  (GO / CANCEL)
    # ══════════════════════════════════════════════════════════════════════
    def _on_go(self) -> None:
        if self._worker and self._worker.isRunning():
            self._cancel_worker()
            return
        self._start_transcription()

    def _start_transcription(self) -> None:
        queue = list(self._filepaths) if self._filepaths else ([self._filepath] if self._filepath else [])
        if not queue:
            return

        model_name = self._model_combo.currentText()
        engine = self._get_active_engine()

        ok, reason = validate_model(engine, model_name)
        if not ok:
            QMessageBox.warning(self, "Invalid Model", reason)
            self._refresh_models()
            return

        # Check write permissions across all target output directories
        checked_dirs: set[Path] = set()
        for fp in queue:
            src_dir = Path(fp).parent
            if src_dir not in checked_dirs:
                checked_dirs.add(src_dir)
                if not _can_write(src_dir):
                    QMessageBox.critical(
                        self,
                        "Permission Denied",
                        f"Cannot write output files to:\n{src_dir}\n\nCheck folder permissions.",
                    )
                    return

        # Gather formats
        fmts = [ext for cb, ext in self._format_checkboxes if cb.isChecked()]
        if not fmts:
            QMessageBox.information(self, "No Formats", "Select at least one output format.")
            return

        byok_cfg: dict | None = None
        if self._chk_byok.isChecked():
            byok_cfg = self._get_byok_config()
            preset = BYOK_PROVIDERS.get(byok_cfg["provider"], BYOK_PROVIDERS["fireworks"])
            if preset.get("requires_key", "1") == "1" and not resolve_byok_api_key(byok_cfg):
                dlg = BYOKSettingsDialog(self.settings, self)
                if dlg.exec() != QDialog.Accepted:
                    return
                byok_cfg = self._get_byok_config()
                if not resolve_byok_api_key(byok_cfg):
                    QMessageBox.warning(
                        self,
                        "API Key Required",
                        "Enter a BYOK API key (or switch Provider to Local LLM) to run AI Insights.",
                    )
                    return

        # Yield any warm Voice-to-Text VRAM before loading a bulk transcription model
        if self._vtt_ctrl is not None:
            if self._vtt_ctrl.recorder.is_recording:
                QMessageBox.information(
                    self,
                    "Voice-to-Text Recording Active",
                    "Stop your active Voice-to-Text recording before starting a batch transcription.",
                )
                return
            if self._vtt_ctrl.engine.is_warm:
                self._vtt_ctrl.engine.unload_vram_sync()

        # ── Switch to Cancel mode & lock controls ─────────────────────────
        self._cancelling = False
        self._btn_view_insights.hide()
        self._btn_open_out_dir.hide()
        self._go_btn.setText("Cancel")
        self._go_btn.setObjectName("cancelBtn")
        self._go_btn.setStyle(self._go_btn.style())  # re-polish for stylesheet
        self._go_btn.setEnabled(True)
        self._drop.lock()
        self._add_files_btn.setEnabled(False)
        self._add_folder_btn.setEnabled(False)
        self._clear_queue_btn.setEnabled(False)
        for cb, _ext in self._format_checkboxes:
            cb.setEnabled(False)
        self._combo_grouping.setEnabled(False)
        self._chk_byok.setEnabled(False)
        self._btn_byok_cfg.setEnabled(False)
        self._model_combo.setEnabled(False)
        self._folder_btn.setEnabled(False)
        self._dl_btn.setEnabled(False)
        self._refresh_btn.setEnabled(False)
        self._rb_faster.setEnabled(False)
        self._rb_gguf.setEnabled(False)
        self._gguf_opts_widget.setEnabled(False)

        # Reset progress cleanly
        if self._progress_anim and self._progress_anim.state() == QPropertyAnimation.Running:
            self._progress_anim.stop()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)

        cand = Path(model_name)
        if engine == "faster":
            # 🐢 CPU Whisper runs strictly on INT8 CPU as a crash-proof safe-mode fallback
            model_path = str(cand if cand.is_absolute() else (MODELS_FASTER_DIR / model_name))
            self._worker = TranscriptionWorker(
                filepaths=queue,
                model_path=model_path,
                device="cpu",
                compute_type="int8",
                formats=fmts,
                grouping_sec=float(self._combo_grouping.currentData()),
                byok_config=byok_cfg,
            )
        else:
            model_path = str(cand if cand.is_absolute() else (MODELS_GGUF_DIR / model_name))
            lang = self._combo_lang.currentText().lower()
            if lang == "auto":
                lang = "auto"

            self._worker = GGUFTranscriptionWorker(
                model_path=model_path,
                filepaths=queue,
                formats=fmts,
                diarize=self._chk_diarize.isChecked(),
                language=lang,
                no_punctuation=not self._chk_punct.isChecked(),
                grouping_sec=float(self._combo_grouping.currentData()),
                byok_config=byok_cfg,
            )

        self._worker.sig_progress.connect(self._on_progress)
        self._worker.sig_status.connect(self._on_status)
        self._worker.sig_error.connect(self._on_error)
        self._worker.sig_finished.connect(self._on_finished)
        self._worker.finished.connect(self._on_worker_thread_finished)
        self._spinner.start()
        self._worker.start()

    def _cancel_worker(self) -> None:
        if self._worker and self._worker.isRunning() and not self._cancelling:
            self._cancelling = True
            self._go_btn.setText("Cancelling…")
            self._go_btn.setEnabled(False)
            self._on_status("Cancelling — saving partial progress…")
            self._worker.cancel()

    def _on_worker_thread_finished(self) -> None:
        worker = self._worker
        self._worker = None
        self._cancelling = False
        if worker is not None:
            worker.deleteLater()
        if not self._closing:
            self._reset_ui()

    # ══════════════════════════════════════════════════════════════════════
    # WORKER SIGNAL SLOTS
    # ══════════════════════════════════════════════════════════════════════
    def _on_progress(self, value: int) -> None:
        if value < 0:
            self._progress_bar.setRange(0, 0)  # indeterminate
        else:
            if self._progress_bar.maximum() == 0:
                self._progress_bar.setRange(0, 100)
            self._smooth_progress(value)

    def _smooth_progress(self, target: int) -> None:
        """Animate the progress bar smoothly via QPropertyAnimation."""
        if target <= 0:
            if self._progress_anim and self._progress_anim.state() == QPropertyAnimation.Running:
                self._progress_anim.stop()
            self._progress_bar.setValue(0)
            return
        current = self._progress_bar.value()
        if target <= current and target != 100:
            return
        if self._progress_anim and self._progress_anim.state() == QPropertyAnimation.Running:
            self._progress_anim.stop()
        self._progress_anim = QPropertyAnimation(self._progress_bar, b"value")
        self._progress_anim.setDuration(300)
        self._progress_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._progress_anim.setStartValue(current)
        self._progress_anim.setEndValue(target)
        self._progress_anim.start()

    def _on_status(self, text: str) -> None:
        self._status_lbl.setText(text)
        log.info("Status: %s", text)

    def _on_error(self, text: str) -> None:
        log.error("Error: %s", text)
        self._progress_bar.setRange(0, 100)
        self._status_lbl.setText("Error during transcription.")
        if not self._closing:
            QTimer.singleShot(50, lambda: QMessageBox.critical(self, "Transcription Error", text))

    def _on_byok_toggled(self, checked: bool) -> None:
        self.settings.setValue("byok/enabled", bool(checked))
        self.settings.sync()

    def _open_byok_settings(self) -> None:
        had_key_before = bool(resolve_byok_api_key(self._get_byok_config()))
        dlg = BYOKSettingsDialog(self.settings, self)
        accepted = dlg.exec() == QDialog.Accepted
        cfg_after = self._get_byok_config()
        has_key_after = bool(resolve_byok_api_key(cfg_after))
        if (accepted or (not had_key_before and has_key_after)) and (
            has_key_after or cfg_after["provider"] == "local"
        ):
            if not self._chk_byok.isChecked():
                self._chk_byok.setChecked(True)

    def _get_byok_config(self) -> dict:
        prov = str(self.settings.value("byok/provider", "gemini"))
        preset = BYOK_PROVIDERS.get(prov, BYOK_PROVIDERS["gemini"])
        base_url = str(self.settings.value("byok/base_url", preset["base_url"]))
        model = str(self.settings.value("byok/model", preset["default_model"]))
        if (
            prov == "gemini"
            and "aiplatform.googleapis.com" not in base_url.lower()
            and model in (
                "gemini-1.5-flash",
                "gemini-2.0-flash",
                "gemini-2.5-flash",
                "gemini-flash-latest",
                "gemini-3.8-flash",
                "gemini-3.7-flash",
            )
        ):
            model = preset["default_model"]
        return {
            "enabled": self._chk_byok.isChecked(),
            "provider": prov,
            "base_url": base_url,
            "model": model,
            "api_key": _unprotect_secret(str(self.settings.value("byok/api_key", ""))),
            "custom_prompt": str(self.settings.value("byok/custom_prompt", "")),
        }

    def _on_finished(self, result: dict) -> None:
        files: list[str] = result.get("files", [])
        partial_files: list[str] = result.get("partial_files", [])
        failed: list[tuple[str, str]] = result.get("failed", [])
        insight_warnings: list[tuple[str, str]] = result.get("insight_warnings", [])
        empty_files: list[str] = result.get("empty_files", [])
        completed_count: int = int(result.get("completed_count", 0))
        total_count: int = int(result.get("total_count", 1))
        cancelled: bool = bool(result.get("cancelled", False))
        elapsed: float = float(result.get("elapsed", 0.0))

        self._progress_bar.setRange(0, 100)

        if cancelled:
            all_saved = files + partial_files
            if all_saved:
                log.info("Cancelled after %.1fs — saved outputs: %s", elapsed, all_saved)
                self._on_status(f"✓  Cancelled — saved {len(all_saved)} file(s)")
                shown = [Path(f).name for f in all_saved[:12]]
                if len(all_saved) > 12:
                    shown.append(f"…and {len(all_saved) - 12} more files")
                names = "\n".join(shown)
                batch_line = (
                    f"Completed {completed_count} of {total_count} queued files before cancel.\n\n"
                    if total_count > 1 else ""
                )
                if not self._closing:
                    QTimer.singleShot(
                        100,
                        lambda: QMessageBox.information(
                            self,
                            "Transcription Cancelled (Progress Saved)",
                            f"Cancelled after {format_duration(elapsed)}.\n\n"
                            f"{batch_line}Saved output files:\n{names}",
                        ),
                    )
            else:
                log.info("Cancelled after %.1fs (no segments produced yet).", elapsed)
                self._progress_bar.setValue(0)
                self._on_status("Cancelled.")
            return

        self._batch_finished_prev = True
        log.info("Done in %.1fs → files=%s, failed=%s", elapsed, files, failed)
        self._smooth_progress(100)

        if not files and not failed:
            self._on_status(f"Done in {format_duration(elapsed)} (no speech detected)")
            if not self._closing:
                QTimer.singleShot(
                    100,
                    lambda: QMessageBox.information(
                        self,
                        "No Speech Detected",
                        f"Finished scanning {total_count} file(s) in {format_duration(elapsed)}, "
                        "but no speech was detected.\n\nNo output files were created.",
                    ),
                )
            return

        if total_count > 1:
            self._on_status(
                f"✓  Batch done ({completed_count}/{total_count} files) in {format_duration(elapsed)}"
            )
        else:
            self._on_status(f"✓  Done in {format_duration(elapsed)}")

        shown_files = [Path(f).name for f in files[:12]]
        if len(files) > 12:
            shown_files.append(f"…and {len(files) - 12} more files")
        names = "\n".join(shown_files) if shown_files else "(none)"

        extra_notes: list[str] = []
        if empty_files:
            extra_notes.append(f"No speech detected in {len(empty_files)} file(s).")
        if failed:
            fail_lines = "\n".join(f"• {Path(fp).name}: {err}" for fp, err in failed[:5])
            if len(failed) > 5:
                fail_lines += f"\n• …and {len(failed) - 5} more"
            extra_notes.append(f"Failed ({len(failed)}):\n{fail_lines}")
        if insight_warnings:
            warn_lines = "\n".join(f"• {Path(fp).name}: {err}" for fp, err in insight_warnings[:3])
            if len(insight_warnings) > 3:
                warn_lines += f"\n• …and {len(insight_warnings) - 3} more"
            extra_notes.append(f"AI Insights skipped (raw transcripts saved safely):\n{warn_lines}")
        notes_block = ("\n\n" + "\n\n".join(extra_notes)) if extra_notes else ""

        header = (
            f"Batch finished: {completed_count} of {total_count} media files transcribed "
            f"in {format_duration(elapsed)} ({len(files)} output files)."
            if total_count > 1
            else f"Finished in {format_duration(elapsed)}."
        )

        self._last_insights_files = [
            f for f in files if f.lower().endswith(".md") and "_insights" in Path(f).stem.lower()
        ]
        self._last_output_dir = str(Path(files[0]).parent) if files else None
        self._btn_view_insights.setVisible(bool(self._last_insights_files))
        self._btn_open_out_dir.setVisible(bool(self._last_output_dir))

        if not self._closing:
            QTimer.singleShot(
                100,
                lambda: self._show_completion_dialog(header, names, notes_block),
            )

    def _open_last_insights(self) -> None:
        if self._last_insights_files:
            dlg = InsightsViewerDialog(self._last_insights_files, self)
            dlg.exec()

    def _open_last_output_folder(self) -> None:
        if self._last_output_dir and Path(self._last_output_dir).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._last_output_dir))

    def _show_completion_dialog(self, header: str, names: str, notes_block: str) -> None:
        if self._closing:
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Information)
        box.setWindowTitle("Transcription Complete")
        insight_hint = (
            "\n\n✨ AI Insights saved next to your audio file — click '✨ View AI Insights' below to read them now."
            if self._last_insights_files
            else ""
        )
        box.setText(f"{header}\n\nFiles created:\n{names}{notes_block}{insight_hint}")
        btn_insights = (
            box.addButton("✨ View AI Insights", QMessageBox.ActionRole)
            if self._last_insights_files
            else None
        )
        btn_folder = (
            box.addButton("📂 Open Folder", QMessageBox.ActionRole)
            if self._last_output_dir
            else None
        )
        box.addButton(QMessageBox.Ok)
        box.exec()
        clicked = box.clickedButton()
        if btn_insights is not None and clicked == btn_insights:
            self._open_last_insights()
        elif btn_folder is not None and clicked == btn_folder:
            self._open_last_output_folder()

    # ══════════════════════════════════════════════════════════════════════
    # RESET & CLOSE
    # ══════════════════════════════════════════════════════════════════════
    def _reset_ui(self) -> None:
        self._spinner.stop()
        self._go_btn.setObjectName("goBtn")
        self._go_btn.setStyle(self._go_btn.style())
        self._drop.unlock()
        self._add_files_btn.setEnabled(True)
        self._add_folder_btn.setEnabled(True)
        self._clear_queue_btn.setEnabled(bool(self._filepaths))
        for cb, _ext in self._format_checkboxes:
            cb.setEnabled(True)
        self._combo_grouping.setEnabled(True)
        self._chk_byok.setEnabled(True)
        self._btn_byok_cfg.setEnabled(True)
        self._folder_btn.setEnabled(True)
        self._dl_btn.setEnabled(True)
        self._refresh_btn.setEnabled(True)
        self._rb_faster.setEnabled(True)
        self._rb_gguf.setEnabled(True)
        self._toggle_gguf_options()
        self._refresh_models()
        self._update_go_state()

    # ══════════════════════════════════════════════════════════════════════
    # VOICE-TO-TEXT HAND-OFF & LIFECYCLE
    # ══════════════════════════════════════════════════════════════════════
    def _ensure_vtt_controller(self):
        if self._vtt_ctrl is None:
            from voice_to_text import VoiceToTextController

            icon_path = BUNDLE_ROOT / "logo.ico"
            self._vtt_ctrl = VoiceToTextController(
                settings=self.settings,
                bin_dir=BIN_DIR,
                models_faster_dir=MODELS_FASTER_DIR,
                models_gguf_dir=MODELS_GGUF_DIR,
                crispasr_cache_dir=CRISPASR_CACHE_DIR,
                icon_path=icon_path if icon_path.exists() else None,
                scan_models_fn=scan_models,
                validate_model_fn=validate_model,
                detect_gpu_fn=detect_gpu,
                popen_kwargs_fn=_popen_kwargs,
                on_theme_change=self._set_theme_mode,
                on_quit_requested=self._quit_entire_app,
                parent=self,
            )
            self._vtt_ctrl.sig_open_full_app.connect(self.restore_from_voice_to_text)
            self._vtt_ctrl.sig_download_model.connect(self._open_for_vtt_download)
            self._vtt_ctrl.sig_connect_chrome.connect(self.connect_chrome_extension)
        return self._vtt_ctrl

    def _open_chrome_web_store(self) -> None:
        """Open the official Blaze ASR Chrome Web Store listing in the default browser."""
        from chrome_native_host import CHROME_WEB_STORE_URL

        QDesktopServices.openUrl(QUrl(CHROME_WEB_STORE_URL))

    def connect_chrome_extension(self) -> None:
        """1-click auto-registration of the Chrome / Edge / Brave Native Messaging host with coaching."""
        from chrome_native_host import (
            CHROME_WEB_STORE_URL,
            OFFICIAL_CHROME_EXT_ID,
            detect_installed_chrome_extension_details,
            register_chrome_native_host,
        )

        installed_in, detected_ids = detect_installed_chrome_extension_details(OFFICIAL_CHROME_EXT_ID)
        ext_ids = [OFFICIAL_CHROME_EXT_ID]
        for eid in detected_ids:
            if eid not in ext_ids:
                ext_ids.append(eid)
        # If developer copied a custom unpacked Extension ID to clipboard, authorize it automatically too
        try:
            cb_txt = QApplication.clipboard().text().strip().lower()
            if len(cb_txt) == 32 and all("a" <= ch <= "p" for ch in cb_txt) and cb_txt not in ext_ids:
                ext_ids.append(cb_txt)
        except Exception:
            pass
        prev_id = str(self.settings.value("chrome/extension_id", "")).strip()
        if prev_id and prev_id not in ext_ids:
            ext_ids.append(prev_id)

        try:
            manifest_path, browsers = register_chrome_native_host(RUNTIME_ROOT, ext_ids)
            self.settings.setValue("chrome/extension_id", OFFICIAL_CHROME_EXT_ID)
            self.settings.setValue("chrome/native_linked", True)
            self.settings.sync()
            if hasattr(self, "_btn_takeover_chrome"):
                self._btn_takeover_chrome.setText("⚡ Chrome Linked")

            b_list = ", ".join(browsers) if browsers else "Local manifest written"

            if installed_in:
                QMessageBox.information(
                    self,
                    "Chrome Extension Linked",
                    f"✓ Blaze Desktop is now ready to take over your Chrome Extension!\n\n"
                    f"Extension detected in: {', '.join(installed_in)}\n"
                    f"Native Host registered for: {b_list}\n\n"
                    "Next step:\n"
                    "Open the Blaze ASR extension Options in Chrome and click "
                    "\"⚡ Use Blaze Desktop Model\" (below Get Desktop App) so Chrome's "
                    "1-click toolbar button calls your local Desktop GPU / 1 GB+ model.",
                )
            else:
                box = QMessageBox(self)
                box.setIcon(QMessageBox.Information)
                box.setWindowTitle("Take Over Chrome — Install Extension")
                box.setText(
                    "✓ Blaze Desktop is pre-linked and ready for Chrome!\n\n"
                    "We didn't detect the Blaze ASR Chrome Extension installed yet.\n"
                    "To use Chrome's 1-click voice button powered by your local Desktop "
                    "GPU / 1 GB+ model:\n\n"
                    "1. Click 'Install Chrome Extension' below to add Blaze ASR from the Chrome Web Store.\n"
                    "2. Open the extension's Options page and click '⚡ Use Blaze Desktop Model'."
                )
                btn_install = box.addButton("🧩 Install Chrome Extension", QMessageBox.AcceptRole)
                box.addButton("Done", QMessageBox.RejectRole)
                box.exec()
                if box.clickedButton() == btn_install:
                    QDesktopServices.openUrl(QUrl(CHROME_WEB_STORE_URL))
        except Exception as exc:
            QMessageBox.warning(self, "Chrome Connection Failed", str(exc))

    def switch_to_voice_to_text(self) -> None:
        """Hide bulk window and open the compact floating Voice-to-Text bar + System Tray."""
        if self._worker and self._worker.isRunning():
            QMessageBox.information(
                self,
                "Batch Transcription Running",
                "Wait for the active batch transcription to finish (or press Cancel) "
                "before switching GPU VRAM to Voice-to-Text mode.",
            )
            return
        qapp = QApplication.instance()
        if isinstance(qapp, QApplication):
            qapp.setQuitOnLastWindowClosed(False)
        ctrl = self._ensure_vtt_controller()
        self.hide()
        gc.collect()
        ctrl.show_voice_to_text()

    def restore_from_voice_to_text(self) -> None:
        """Re-open the full Blaze ASR batch transcriber window."""
        self.show()
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _open_for_vtt_download(self) -> None:
        self.restore_from_voice_to_text()
        QTimer.singleShot(100, self._on_download)

    def _quit_entire_app(self) -> None:
        self._force_quit = True
        if self._vtt_ctrl is not None:
            self._vtt_ctrl.shutdown()
        self.close()
        qapp = QApplication.instance()
        if isinstance(qapp, QApplication):
            qapp.quit()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._force_quit and self._dl_worker and self._dl_worker.isRunning():
            reply = QMessageBox.question(
                self,
                "Download in Progress",
                "A model download is still running. Close Blaze ASR anyway?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                event.ignore()
                return
            self._dl_worker.wait(2000)

        # If Floating Voice-to-Text bar is actively on screen and user just closed the bulk window,
        # keep Voice-to-Text alive smoothly instead of killing their dictation session.
        if (
            not self._force_quit
            and self._vtt_ctrl is not None
            and self._vtt_ctrl.widget.isVisible()
            and not (self._worker and self._worker.isRunning())
        ):
            event.ignore()
            self.hide()
            return

        self._closing = True
        if self._worker and self._worker.isRunning():
            log.info("Window closing — cancelling worker and flushing partial output.")
            self._worker.cancel()
            self._worker.wait(5000)
        if self._vtt_ctrl is not None:
            self._vtt_ctrl.shutdown()
        event.accept()
        qapp = QApplication.instance()
        if isinstance(qapp, QApplication):
            qapp.quit()


# ═══════════════════════════════════════════════════════════════════════════
# 6.  MCP SERVER (--mcp-server) & GUI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def run_mcp_stdio_server() -> int:
    """Zero-dependency JSON-RPC 2.0 MCP stdio server exposing Blaze ASR tools to AI agents."""
    if sys.stdin is None:
        return 0
    try:
        sys.stdin.reconfigure(encoding="utf-8")   # type: ignore[attr-defined]
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

    tools_manifest = [
        {
            "name": "list_local_models",
            "description": "List locally installed Faster-Whisper (CTranslate2) and GGUF (CrispASR) models.",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "read_transcript_bundle",
            "description": "Read structured JSON/text transcripts and AI insights associated with a media or transcript file.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to audio/video file or transcript file."}
                },
                "required": ["path"],
            },
        },
        {
            "name": "transcribe_media",
            "description": "Transcribe a local audio/video file using Blaze ASR's local GPU/CPU engine.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string", "description": "Path to local audio/video file."},
                    "engine": {"type": "string", "enum": ["faster", "gguf"], "default": "faster"},
                    "model": {"type": "string", "description": "Optional model name or path (defaults to first installed)."},
                },
                "required": ["filepath"],
            },
        },
    ]

    def _send(msg: dict) -> None:
        sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue

        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        # Notifications (no id) require no response
        if req_id is None:
            continue

        try:
            if method == "initialize":
                _send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "blaze-asr-mcp", "version": "2.0.0"},
                    },
                })
            elif method == "ping":
                _send({"jsonrpc": "2.0", "id": req_id, "result": {}})
            elif method == "tools/list":
                _send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools_manifest}})
            elif method == "tools/call":
                tname = params.get("name")
                targs = params.get("arguments") or {}
                if tname == "list_local_models":
                    payload = {
                        "faster_whisper": scan_models("faster"),
                        "gguf": scan_models("gguf"),
                    }
                    _send({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]},
                    })
                elif tname == "read_transcript_bundle":
                    target = Path(str(targs.get("path", "")))
                    stem = target.stem
                    for suffix_tag in ("_insights",):
                        if stem.endswith(suffix_tag):
                            stem = stem[: -len(suffix_tag)]
                    parent = target.parent
                    bundle: dict = {"requested_path": str(target)}
                    for key_lbl, candidate in (
                        ("transcript_json", parent / f"{stem}.json"),
                        ("insights_json", parent / f"{stem}_insights.json"),
                        ("transcript_md", parent / f"{stem}.md"),
                        ("insights_md", parent / f"{stem}_insights.md"),
                        ("transcript_txt", parent / f"{stem}.txt"),
                    ):
                        if candidate.is_file():
                            txt_val = candidate.read_text(encoding="utf-8", errors="replace")
                            bundle[key_lbl] = json.loads(txt_val) if key_lbl.endswith("_json") else txt_val
                    _send({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": json.dumps(bundle, ensure_ascii=False, indent=2)}]},
                    })
                elif tname == "transcribe_media":
                    fp = str(targs.get("filepath", ""))
                    if not Path(fp).is_file():
                        raise RuntimeError(f"Media file not found: {fp}")
                    eng = str(targs.get("engine") or "faster")
                    mdl = str(targs.get("model") or "")
                    if not mdl:
                        avail = scan_models(eng)
                        if not avail:
                            raise RuntimeError(f"No local {eng} models installed in {MODELS_DIR}")
                        mdl = avail[0]
                    ok_m, reason_m = validate_model(eng, mdl)
                    if not ok_m:
                        raise RuntimeError(reason_m)
                    cand_m = Path(mdl)
                    audio = decode_audio_with_ffmpeg(fp, sample_rate=16000)
                    dur_s = float(len(audio)) / 16000.0
                    if eng == "faster":
                        from faster_whisper import WhisperModel
                        dev, ctype, _lbl = detect_gpu()
                        mpath = str(cand_m if cand_m.is_absolute() else (MODELS_FASTER_DIR / mdl))
                        wmodel = WhisperModel(mpath, device=dev, compute_type=ctype)
                        segs, _info = wmodel.transcribe(audio)
                        segs_out = [
                            {"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()}
                            for s in segs if s.text.strip()
                        ]
                        del wmodel
                    else:
                        mpath = str(cand_m if cand_m.is_absolute() else (MODELS_GGUF_DIR / mdl))
                        gworker = GGUFTranscriptionWorker(model_path=mpath, filepaths=[fp], formats=[])
                        crisp_exe = BIN_DIR / ("crispasr.exe" if IS_WINDOWS else "crispasr")
                        segs_out = gworker._transcribe_single_gguf(crisp_exe, audio, 0, 1, "", Path(fp).name)
                    out_json = write_json(
                        segs_out,
                        _output_path(fp, ".json"),
                        grouping_sec=0.0,
                        metadata={"source_file": Path(fp).name, "engine": eng, "model": Path(mpath).name, "duration_sec": dur_s},
                    )
                    res_obj = {
                        "source_file": Path(fp).name,
                        "duration_sec": round(dur_s, 3),
                        "saved_json_files": out_json,
                        "segment_count": len(segs_out),
                        "segments": segs_out[:200],
                    }
                    _send({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": json.dumps(res_obj, ensure_ascii=False, indent=2)}]},
                    })
                else:
                    raise RuntimeError(f"Unknown MCP tool: {tname}")
            else:
                _send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                })
        except Exception as exc:
            _send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                },
            })
    return 0


def _attach_parent_console_for_cli() -> None:
    """Re-bind stdout/stderr to caller terminal when frozen BlazeASR.exe (console=False) runs CLI flags."""
    if not IS_WINDOWS or not getattr(sys, "frozen", False):
        return
    try:
        if ctypes.windll.kernel32.AttachConsole(-1):  # ATTACH_PARENT_PROCESS
            sys.stdout = open("CONOUT$", "w", encoding="utf-8", buffering=1)
            sys.stderr = open("CONOUT$", "w", encoding="utf-8", buffering=1)
    except Exception:
        pass


def run_headless_cli(argv: list[str]) -> int:
    """Zero-GUI headless CLI for listing local models and batch-transcribing media files/folders."""
    import argparse

    _attach_parent_console_for_cli()
    parser = argparse.ArgumentParser(
        prog="BlazeASR",
        description="Blaze ASR — Headless Local GPU/CPU Transcription & Voice-to-Text Launcher",
    )
    parser.add_argument(
        "--voice-to-text",
        "--vtt",
        action="store_true",
        help="Launch directly into the compact floating Voice-to-Text bar + System Tray (no main window).",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List locally installed GGUF (CrispASR) and Faster-Whisper models as JSON and exit.",
    )
    parser.add_argument(
        "--transcribe",
        nargs="+",
        metavar="PATH",
        help="Headless transcription of one or more media files or folders (zero GUI).",
    )
    parser.add_argument(
        "--engine",
        choices=["auto", "gguf", "faster"],
        default="auto",
        help="ASR engine for --transcribe (default: auto based on CUDA availability & installed models).",
    )
    parser.add_argument(
        "--model",
        default="",
        help="Model name or path for --transcribe (defaults to first installed model for selected engine).",
    )
    parser.add_argument(
        "--formats",
        default="txt,srt",
        help="Comma-separated output formats: txt,srt,vtt,vtt.txt,md,json (default: txt,srt).",
    )
    parser.add_argument(
        "--grouping",
        type=float,
        default=0.0,
        help="Timestamp grouping interval in seconds (default: 0 = raw).",
    )
    parser.add_argument(
        "--language",
        default="auto",
        help="Spoken language code, e.g. 'en', 'es', or 'auto' (default: auto).",
    )
    parser.add_argument(
        "--diarize",
        action="store_true",
        help="Enable speaker diarization (GGUF CrispASR engine).",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Print raw plain-text transcript directly to stdout.",
    )
    args = parser.parse_args(argv)

    if args.list_models:
        dev, ctype, lbl = detect_gpu()
        payload = {
            "device": dev,
            "compute_type": ctype,
            "device_label": lbl,
            "gguf_models": scan_models("gguf"),
            "faster_whisper_models": scan_models("faster"),
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if not args.transcribe:
        parser.print_help()
        return 0

    files = collect_media_files(args.transcribe, recursive=True)
    if not files:
        sys.stderr.write("Error: No supported audio/video files found in provided path(s).\n")
        return 1

    dev, ctype, _lbl = detect_gpu()
    eng = args.engine
    if eng == "auto":
        if dev == "cuda" and scan_models("gguf"):
            eng = "gguf"
        elif scan_models("faster"):
            eng = "faster"
        elif scan_models("gguf"):
            eng = "gguf"
        else:
            sys.stderr.write(f"Error: No local models installed in {MODELS_DIR}.\n")
            return 1

    mdl = args.model
    if not mdl:
        avail = scan_models(eng)
        if not avail:
            sys.stderr.write(f"Error: No local '{eng}' models found in {MODELS_DIR}.\n")
            return 1
        mdl = avail[0]

    ok_m, reason_m = validate_model(eng, mdl)
    if not ok_m:
        sys.stderr.write(f"Error: {reason_m}\n")
        return 1

    fmt_tokens = [
        ("." + f.strip().lstrip("."))
        for f in str(args.formats).split(",")
        if f.strip()
    ]
    valid_exts = {".txt", ".srt", ".vtt", ".vtt.txt", ".md", ".json"}
    fmts = [f for f in fmt_tokens if f in valid_exts]

    cand_m = Path(mdl)
    wmodel = None
    if eng == "faster":
        from faster_whisper import WhisperModel

        mpath = str(cand_m if cand_m.is_absolute() else (MODELS_FASTER_DIR / mdl))
        wmodel = WhisperModel(mpath, device="cpu", compute_type="int8")
    else:
        mpath = str(cand_m if cand_m.is_absolute() else (MODELS_GGUF_DIR / mdl))

    exit_code = 0
    for idx, fp in enumerate(files, 1):
        if not args.stdout:
            print(f"[{idx}/{len(files)}] Transcribing {Path(fp).name} ({eng}: {Path(mpath).name})…", flush=True)
        try:
            audio = decode_audio_with_ffmpeg(fp, sample_rate=16000)
            dur_s = float(len(audio)) / 16000.0
            if eng == "faster":
                kw = {} if args.language == "auto" else {"language": args.language}
                segs, _info = wmodel.transcribe(audio, **kw)
                chunks = [
                    {"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()}
                    for s in segs
                    if s.text and s.text.strip()
                ]
            else:
                gworker = GGUFTranscriptionWorker(
                    model_path=mpath,
                    filepaths=[fp],
                    formats=[],
                    diarize=args.diarize,
                    language=args.language,
                )
                crisp_exe = BIN_DIR / ("crispasr.exe" if IS_WINDOWS else "crispasr")
                chunks = gworker._transcribe_single_gguf(crisp_exe, audio, 0, 1, "", Path(fp).name)

            written: list[str] = []
            for ext in fmts:
                out_p = _output_path(fp, ext)
                if ext == ".srt":
                    written.extend(write_srt(chunks, out_p, grouping_sec=args.grouping))
                elif ext == ".vtt":
                    written.extend(write_vtt(chunks, out_p, grouping_sec=args.grouping))
                elif ext == ".vtt.txt":
                    written.extend(write_vtt_txt(chunks, out_p, grouping_sec=args.grouping))
                elif ext == ".txt":
                    written.extend(write_txt(chunks, out_p, grouping_sec=args.grouping))
                elif ext == ".md":
                    written.extend(
                        write_md(
                            chunks,
                            out_p,
                            grouping_sec=args.grouping,
                            metadata={"source_file": Path(fp).name, "engine": eng, "model": Path(mpath).name, "duration_sec": dur_s},
                        )
                    )
                elif ext == ".json":
                    written.extend(
                        write_json(
                            chunks,
                            out_p,
                            grouping_sec=args.grouping,
                            metadata={"source_file": Path(fp).name, "engine": eng, "model": Path(mpath).name, "duration_sec": dur_s},
                        )
                    )
            if args.stdout:
                print(" ".join(str(c.get("text", "")).strip() for c in chunks if str(c.get("text", "")).strip()))
            else:
                print(f"    ✓ Saved: {', '.join(Path(w).name for w in written)}", flush=True)
        except Exception as exc:
            exit_code = 1
            sys.stderr.write(f"    ✗ Failed {fp}: {exc}\n")

    del wmodel
    return exit_code


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--native-host" in sys.argv:
        from chrome_native_host import run_native_messaging_host

        sys.exit(
            run_native_messaging_host(
                runtime_root=RUNTIME_ROOT,
                bin_dir=BIN_DIR,
                models_faster_dir=MODELS_FASTER_DIR,
                models_gguf_dir=MODELS_GGUF_DIR,
                crispasr_cache_dir=CRISPASR_CACHE_DIR,
                scan_models_fn=scan_models,
                validate_model_fn=validate_model,
                detect_gpu_fn=detect_gpu,
                popen_kwargs_fn=_popen_kwargs,
            )
        )
    if "--register-chrome" in sys.argv:
        _attach_parent_console_for_cli()
        from chrome_native_host import OFFICIAL_CHROME_EXT_ID, register_chrome_native_host

        idx = sys.argv.index("--register-chrome")
        ext_ids = [a for a in sys.argv[idx + 1 :] if not a.startswith("-")] or [OFFICIAL_CHROME_EXT_ID]
        try:
            mpath, browsers = register_chrome_native_host(RUNTIME_ROOT, ext_ids)
            print(f"Registered Chrome Native Host: {mpath} ({', '.join(browsers)})")
            sys.exit(0)
        except Exception as exc:
            sys.stderr.write(f"Error: {exc}\n")
            sys.exit(1)
    if "--mcp-server" in sys.argv:
        sys.exit(run_mcp_stdio_server())
    _cli_triggers = {"--transcribe", "--list-models", "--help", "-h", "--cli-help"}
    if any(arg in _cli_triggers for arg in sys.argv[1:]):
        _clean_argv = ["--" + "help" if a == "--cli-help" else a for a in sys.argv[1:]]
        sys.exit(run_headless_cli(_clean_argv))

    _vtt_only = ("--voice-to-text" in sys.argv[1:]) or ("--vtt" in sys.argv[1:])
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    _apply_app_theme("dark")
    window = BlazeASRApp()
    if _vtt_only:
        window.switch_to_voice_to_text()
    else:
        window.show()
    sys.exit(app.exec())
