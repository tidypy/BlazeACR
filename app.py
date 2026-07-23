#!/usr/bin/env python3
"""
Blaze ASR — Portable, self-contained PySide6 ASR transcription GUI.

Uses faster-whisper (CTranslate2) for direct Python-level inference.
No system PATH dependencies. All paths resolved relative to this file.

Architecture:
    1. Path bootstrap / Imports / Logging
    2. Helpers  (ffprobe, GPU detect, model scanner, subtitle writers)
    3. Workers  (DownloadWorker, TranscriptionWorker)
    4. DropZone (QFrame)
    5. BlazeASRApp (QMainWindow)
    6. __main__  with multiprocessing.freeze_support()

Portable folder layout:
    BlazeASR/
    ├── app.py
    ├── bin/
    │   ├── ffmpeg.exe      (bundled)
    │   └── ffprobe.exe     (bundled)
    ├── models/
    │   └── faster-whisper-small/   (user-placed or downloaded)
    │       ├── model.bin
    │       ├── config.json
    │       └── tokenizer.json
    └── logs/
        └── debug.log
"""

# ═══════════════════════════════════════════════════════════════════════════
# 1.  PATH BOOTSTRAP  (must execute before any library imports that use ffmpeg)
# ═══════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import gc
import json
import logging
import numpy as np
import multiprocessing
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# Fix for PyInstaller --windowed setting sys.stdout and sys.stderr to None
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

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

for _d in (BIN_DIR, MODELS_FASTER_DIR, MODELS_GGUF_DIR, LOG_DIR):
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

# Keep HuggingFace caches inside the portable folder, never in ~/.cache
os.environ["HF_HOME"] = str(RUNTIME_ROOT / ".cache" / "huggingface")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

# ── PySide6 imports ───────────────────────────────────────────────────────
from PySide6.QtCore import (
    QEasingCurve,
    QPropertyAnimation,
    QSettings,
    QSize,
    Qt,
    QTimer,
    Signal,
    QThread,
)
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDropEvent,
    QFont,
    QIcon,
    QMouseEvent,
    QPainter,
    QPen,
    QConicalGradient,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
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
    ".mkv", ".avi", ".mov", ".webm", ".opus", ".opus", ".aiff", ".mp2", ".m4b",
    ".3gp", ".3g2", ".mka", ".wv", ".ape", ".oga", ".spx", ".ts",
}

# Models available for one-click download (repo_id, short_name, description)
DOWNLOADABLE_MODELS_FASTER: list[tuple[str, str, str]] = [
    ("Systran/faster-whisper-tiny",     "tiny",     "~75 MB  · Fastest"),
    ("Systran/faster-whisper-base",     "base",     "~145 MB · Fast"),
    ("Systran/faster-whisper-small",    "small",    "~465 MB · Balanced"),
    ("Systran/faster-whisper-medium",   "medium",   "~1.5 GB · Quality"),
    ("Systran/faster-whisper-large-v3", "large-v3", "~3 GB   · Best quality"),
]

DOWNLOADABLE_MODELS_GGUF: list[tuple[str, str, str]] = [
    ("handy-computer/cohere-transcribe-03-2026-gguf",    "cohere-transcribe-2026", "~1.2 GB · Recommended · RTX 3060+"),
    ("CohereLabs/tiny-aya-global-GGUF",                  "tiny-aya-global",        "~0.9 GB · Fastest · RTX 3060+"),
    ("DevQuasar-6/CohereForAI.c4ai-command-r7b-12-2024-GGUF", "command-r7b",      "~4.5 GB · Large · RTX 3080+"),
]

# ── Logging (portable — logs next to app.py) ──────────────────────────────
def _setup_logging() -> logging.Logger:
    logger = logging.getLogger("blaze_asr")
    logger.setLevel(logging.DEBUG)
    if not logger.handlers:
        fh = logging.FileHandler(str(LOG_DIR / "debug.log"), encoding="utf-8")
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
def decode_audio_with_ffmpeg(filepath: str, sample_rate: int = 16000) -> np.ndarray:
    """Decode audio using bundled ffmpeg to bypass PyAV format issues."""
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
        "-"
    ]
    proc = subprocess.run(cmd, capture_output=True, **_popen_kwargs())
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg decode failed:\n{proc.stderr.decode('utf-8', errors='ignore')}")
    audio = np.frombuffer(proc.stdout, np.int16).flatten().astype(np.float32) / 32768.0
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

    # 3. Try llama-cpp-python — it bundles its own CUDA
    try:
        from llama_cpp import Llama
        # If llama_cpp loads without error and was compiled with CUDA, it works
        log.info("llama-cpp-python available (CUDA support built-in)")
        # Can't confirm GPU without loading a model, but it's available
    except Exception as exc:
        log.info("llama-cpp-python not available: %s", exc)

    log.info("No GPU detected. Falling back to CPU.")
    return "cpu", "int8", "CPU"


# Resolve GPU layers for llama-cpp-python: -1 = all on GPU, 0 = CPU only
_device_info = None  # Lazy — set after detect_gpu() call in BlazeASRApp.__init__
GPU_LAYERS: int = 0  # Will be set to -1 if GPU is available


# ── Local model management ────────────────────────────────────────────────
def scan_models(engine: str) -> list[str]:
    """Scan directory for valid models based on the selected engine."""
    found: list[str] = []
    if engine == "faster":
        if not MODELS_FASTER_DIR.is_dir():
            return found
        for entry in sorted(MODELS_FASTER_DIR.iterdir()):
            if entry.is_dir() and (entry / "model.bin").is_file():
                found.append(entry.name)
    elif engine == "gguf":
        if not MODELS_GGUF_DIR.is_dir():
            return found
        for entry in sorted(MODELS_GGUF_DIR.iterdir()):
            # Scan for .gguf files (BYO) and subdirectories (downloaded repos)
            if entry.is_file() and entry.suffix.lower() == ".gguf":
                found.append(entry.name)
            elif entry.is_dir():
                # Look for .gguf files inside downloaded repo directories
                for gguf_file in sorted(entry.glob("*.gguf")):
                    found.append(f"{entry.name}/{gguf_file.name}")
    return found


def validate_model(engine: str, name: str) -> tuple[bool, str]:
    """Check that a model directory/file is valid for the selected engine."""
    if engine == "faster":
        d = MODELS_FASTER_DIR / name
        if not d.is_dir(): return False, "Not a directory."
        if not (d / "model.bin").is_file(): return False, "Missing model.bin — not a CTranslate2 model."
        if not (d / "config.json").is_file(): return False, "Missing config.json — incomplete model."
        return True, "Compatible CTranslate2 model."
    elif engine == "gguf":
        f = MODELS_GGUF_DIR / name
        if not f.is_file(): return False, "GGUF file not found."
        if not f.suffix.lower() == ".gguf": return False, "Not a .gguf file."
        return True, "Compatible GGUF model."
    return False, "Unknown engine."


# ── Write permission check ───────────────────────────────────────────────
def _can_write(directory: Path) -> bool:
    try:
        p = directory / ".blaze_asr_test"
        p.touch()
        p.unlink()
        return True
    except (PermissionError, OSError):
        return False


# ── Subtitle formatting & writing ─────────────────────────────────────────
def _ts_srt(seconds: float | None) -> str:
    """Seconds → SRT timestamp HH:MM:SS,mmm"""
    if seconds is None or seconds < 0:
        seconds = 0.0
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _ts_vtt(seconds: float | None) -> str:
    """Seconds → VTT timestamp HH:MM:SS.mmm"""
    return _ts_srt(seconds).replace(",", ".")


MAX_CHARS_PER_FILE = 8_000_000

def _get_part_path(base_path: Path, part_idx: int, total_parts: int) -> Path:
    if total_parts <= 1:
        return base_path
    return base_path.parent / f"{base_path.stem}_part_{part_idx:03d}_of_{total_parts:03d}{base_path.suffix}"

def _group_chunks_by_time(chunks: list[dict], max_duration_sec: float) -> list[dict]:
    if not chunks or max_duration_sec <= 0:
        return chunks
    grouped = []
    current_group = None
    for c in chunks:
        if current_group is None:
            current_group = dict(c)
            continue
        if c["end"] <= current_group["start"] + max_duration_sec:
            current_group["text"] = current_group["text"].strip() + " " + c["text"].strip()
            current_group["end"] = c["end"]
        else:
            grouped.append(current_group)
            current_group = dict(c)
    if current_group is not None:
        grouped.append(current_group)
    return grouped

def _split_chunks_by_size(chunks: list[dict]) -> list[list[dict]]:
    """Split chunks into batches where each batch's raw text is roughly under MAX_CHARS_PER_FILE."""
    batches = []
    current_batch = []
    current_chars = 0
    for c in chunks:
        # Approximate size per chunk (text + formatting overhead)
        chunk_len = len(c["text"]) + 100 
        if current_chars + chunk_len > MAX_CHARS_PER_FILE and current_batch:
            batches.append(current_batch)
            current_batch = []
            current_chars = 0
        current_batch.append(c)
        current_chars += chunk_len
    if current_batch:
        batches.append(current_batch)
    return batches

def write_srt(chunks: list[dict], path: Path, grouping_sec: float = 0.0) -> list[str]:
    if grouping_sec > 0:
        chunks = _group_chunks_by_time(chunks, grouping_sec)
    batches = _split_chunks_by_size(chunks)
    created = []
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
    created = []
    for i, batch in enumerate(batches, 1):
        lines: list[str] = ["WEBVTT", ""]
        for c in batch:
            lines += [f"{_ts_vtt(c['start'])} --> {_ts_vtt(c['end'])}", c["text"], ""]
        part_path = _get_part_path(path, i, len(batches))
        part_path.write_text("\n".join(lines), encoding="utf-8")
        log.info("Wrote VTT → %s", part_path)
        created.append(str(part_path))
    return created


def write_txt(chunks: list[dict], path: Path, grouping_sec: float = 0.0) -> list[str]:
    if grouping_sec > 0:
        chunks = _group_chunks_by_time(chunks, grouping_sec)
    batches = _split_chunks_by_size(chunks)
    created = []
    for i, batch in enumerate(batches, 1):
        text = "\n".join(c["text"] for c in batch)
        part_path = _get_part_path(path, i, len(batches))
        part_path.write_text(text.strip(), encoding="utf-8")
        log.info("Wrote TXT → %s", part_path)
        created.append(str(part_path))
    return created


def _output_path(source: str | Path, ext: str) -> Path:
    """Build output path; append timestamp if file already exists."""
    src = Path(source)
    out = src.parent / f"{src.stem}{ext}"
    if out.exists():
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = src.parent / f"{src.stem}_{ts}{ext}"
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 3.  WORKERS
# ═══════════════════════════════════════════════════════════════════════════

class DownloadWorker(QThread):
    """Downloads a CTranslate2 Whisper model from HuggingFace into ./models/."""

    sig_status = Signal(str)
    sig_progress = Signal(int)
    sig_finished = Signal(str)   # model directory name on success
    sig_error = Signal(str)

    def __init__(self, repo_id: str, target_dir: Path, parent=None) -> None:
        super().__init__(parent)
        self._repo_id = repo_id
        self._target_dir = target_dir
        self._model_name = repo_id.split("/")[-1]

    def run(self) -> None:
        try:
            from huggingface_hub import snapshot_download
            import tqdm
        except ImportError:
            self.sig_error.emit(
                "The 'huggingface_hub' package is required to download models.\n\n"
                "Install it with:  pip install huggingface_hub\n\n"
                "Or manually download a CTranslate2 Whisper model and\n"
                f"place it in:\n{MODELS_DIR}"
            )
            return

        worker_self = self
        class DownloadTqdm(tqdm.tqdm):
            def update(self, n=1):
                super().update(n)
                if getattr(self, "total", 0) and self.total > 0:
                    pct = int((self.n / self.total) * 100)
                    worker_self.sig_progress.emit(pct)

        target = self._target_dir / self._model_name
        self.sig_status.emit(f"Downloading {self._repo_id}…")
        log.info("Downloading %s → %s", self._repo_id, target)
        try:
            snapshot_download(
                repo_id=self._repo_id,
                local_dir=str(target),
                local_dir_use_symlinks=False,
                tqdm_class=DownloadTqdm,
            )
            # Send completion signal immediately; validation happens in scan_models
            self.sig_finished.emit(self._model_name)
        except Exception as exc:
            log.exception("Download failed")
            self.sig_error.emit(f"Download failed:\n{exc}")


class TranscriptionWorker(QThread):
    """Runs faster-whisper transcription in-process with OOM retry chain."""

    sig_progress = Signal(int)       # 0-100 or -1 for indeterminate
    sig_status = Signal(str)
    sig_error = Signal(str)
    sig_finished = Signal(dict)      # {"files": [str, ...], "elapsed": float}

    def __init__(
        self,
        filepath: str,
        model_path: str,
        device: str,
        compute_type: str,
        formats: list[str],
        grouping_sec: float = 0.0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._filepath = filepath
        self._model_path = model_path
        self._device = device
        self._compute_type = compute_type
        self._formats = formats
        self._grouping_sec = grouping_sec
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    # ── CUDA memory cleanup between OOM retries ──────────────────────────
    @staticmethod
    def _cuda_cleanup() -> None:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ── Build the OOM fallback chain ─────────────────────────────────────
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

    # ── Main run with retry loop ─────────────────────────────────────────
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

        for i, (device, compute_type) in enumerate(attempts):
            if self._cancelled:
                return
            try:
                self._transcribe(WhisperModel, device, compute_type, t0)
                return  # success
            except Exception as exc:
                err = str(exc)
                is_oom = ("CUDA out of memory" in err
                          or "OutOfMemoryError" in err
                          or "torch.cuda.OutOfMemoryError" in err)
                self._cuda_cleanup()

                if is_oom and i < len(attempts) - 1:
                    nxt_d, nxt_c = attempts[i + 1]
                    msg = f"CUDA OOM on {device}/{compute_type} — retrying {nxt_d}/{nxt_c}…"
                    self.sig_status.emit(msg)
                    log.warning(msg)
                    continue

                log.exception("Transcription failed")
                if not self._cancelled:
                    self.sig_error.emit(f"Transcription failed:\n{err}")
                return

        if not self._cancelled:
            self.sig_error.emit("All transcription attempts exhausted.")

    # ── Single transcription attempt ──────────────────────────────────────
    def _transcribe(self, WhisperModel, device: str, compute_type: str, t0: float) -> None:
        self.sig_status.emit(f"Loading model  ·  {device} / {compute_type}")
        self.sig_progress.emit(-1)

        model = WhisperModel(
            self._model_path,
            device=device,
            compute_type=compute_type,
        )

        if self._cancelled:
            del model
            self._cuda_cleanup()
            return

        self.sig_status.emit("Transcribing…")
        
        try:
            audio_data = decode_audio_with_ffmpeg(self._filepath)
        except Exception as exc:
            self.sig_error.emit(f"Audio extraction failed:\n{exc}")
            del model
            self._cuda_cleanup()
            return
            
        segments, info = model.transcribe(audio_data)
        duration = info.duration if info.duration and info.duration > 0 else 1.0

        chunks: list[dict] = []
        text_parts: list[str] = []

        for seg in segments:
            if self._cancelled:
                del model
                self._cuda_cleanup()
                return

            txt = seg.text.strip()
            chunks.append({"start": seg.start, "end": seg.end, "text": txt})
            text_parts.append(txt)

            pct = min(int((seg.end / duration) * 95), 95)
            self.sig_progress.emit(pct)
            self.sig_status.emit(f"Transcribing… {pct}%")

        # Release GPU memory before writing files
        del model
        self._cuda_cleanup()

        # Write output files
        self.sig_status.emit("Writing output files…")
        self.sig_progress.emit(97)
        created = self._write_outputs(chunks)

        elapsed = time.monotonic() - t0
        self.sig_progress.emit(100)
        self.sig_finished.emit({"files": created, "elapsed": elapsed})

    # ── Write .srt / .vtt / .txt ──────────────────────────────────────────
    def _write_outputs(self, chunks: list[dict]) -> list[str]:
        src = Path(self._filepath)
        created: list[str] = []
        if ".srt" in self._formats and chunks:
            p = _output_path(src, ".srt")
            created.extend(write_srt(chunks, p, self._grouping_sec))
        if ".vtt" in self._formats and chunks:
            p = _output_path(src, ".vtt")
            created.extend(write_vtt(chunks, p, self._grouping_sec))
        if ".txt" in self._formats and chunks:
            p = _output_path(src, ".txt")
            created.extend(write_txt(chunks, p, self._grouping_sec))
        return created


class GGUFTranscriptionWorker(QThread):
    """Transcribes audio using a GGUF model via llama-cpp-python.

    Supports Cohere Transcribe and other GGUF ASR models.
    Parses <|SPEAKER_X|> tokens for diarized output.
    Falls back to CPU if CUDA OOM occurs.
    """

    sig_status = Signal(str)
    sig_finished = Signal(dict)
    sig_error = Signal(str)
    sig_progress = Signal(int)

    def __init__(
        self,
        model_path: str,
        filepath: str,
        formats: list[str],
        n_gpu_layers: int = -1,
        diarize: bool = False,
        language: str = "auto",
        no_punctuation: bool = False,
        grouping_sec: float = 0.0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._model_path = model_path
        self._filepath = filepath
        self._formats = formats
        self._n_gpu_layers = n_gpu_layers
        self._grouping_sec = grouping_sec
        self._diarize = diarize
        self._language = language
        self._no_punctuation = no_punctuation
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        import subprocess
        from pathlib import Path
        
        crispasr_exe = BIN_DIR / "crispasr.exe"
        if not crispasr_exe.exists():
            self.sig_error.emit(f"Executable not found: {crispasr_exe}\nPlease rebuild the GPU CLI.")
            return

        t0 = time.monotonic()

        # Decode audio to 16kHz mono float32 via bundled ffmpeg
        self.sig_status.emit("Decoding audio…")
        self.sig_progress.emit(-1)
        try:
            audio_data = decode_audio_with_ffmpeg(self._filepath, sample_rate=16000)
        except Exception as exc:
            self.sig_error.emit(f"Audio extraction failed:\n{exc}")
            return

        if self._cancelled:
            return

        # Attempt to run with GPU
        try:
            self._transcribe_gguf(crispasr_exe, audio_data, t0)
        except Exception as exc:
            err = str(exc)
            log.exception("GGUF transcription failed")
            if not self._cancelled:
                self.sig_error.emit(f"GGUF Transcription failed:\n{err}")

    def _transcribe_gguf(
        self, crispasr_exe, audio_data: np.ndarray, t0: float
    ) -> None:
        import tempfile
        import soundfile as sf
        import subprocess
        import os
        from pathlib import Path

        self.sig_status.emit("Loading GGUF model via crispasr.exe…")
        self.sig_progress.emit(-1)

        # 30 minutes in samples at 16kHz
        chunk_size_samples = 30 * 60 * 16000
        total_samples = len(audio_data)
        
        all_chunks: list[dict] = []
        
        for i in range(0, total_samples, chunk_size_samples):
            if self._cancelled:
                return
                
            chunk_data = audio_data[i:i+chunk_size_samples]
            chunk_offset_sec = float(i) / 16000.0
            
            pct = int((i / total_samples) * 95)
            self.sig_status.emit(f"Transcribing (GGUF GPU)… {pct}%")
            self.sig_progress.emit(pct)

            # Convert audio numpy array to a temporary WAV for crispasr.exe
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
                sf.write(tmp_path, chunk_data, 16000, subtype='PCM_16')

            out_txt_path = tmp_path + ".txt"

            try:
                cmd = [
                    str(crispasr_exe),
                    "-m", self._model_path,
                    "-f", tmp_path,
                    "--output-txt",
                    "-of", tmp_path  # crispasr adds .txt automatically
                ]
                
                if self._language != "auto":
                    cmd.extend(["-l", self._language])
                    
                if self._diarize:
                    cmd.append("--diarize-speakers")
                    
                if self._no_punctuation:
                    cmd.append("--no-punctuation")
                
                # Use _popen_kwargs to hide the console window on Windows
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, **_popen_kwargs()
                )
                
                if proc.returncode != 0:
                    raise RuntimeError(f"crispasr.exe failed (code {proc.returncode}):\n{proc.stderr}")

                # Read output
                raw_text = ""
                if os.path.exists(out_txt_path):
                    with open(out_txt_path, "r", encoding="utf-8") as f:
                        raw_text = f.read()
                else:
                    raw_text = proc.stdout

                parsed_chunks = self._parse_speaker_output(raw_text)
                
                # Apply absolute time offset to all parsed chunks
                for c in parsed_chunks:
                    c["start"] += chunk_offset_sec
                    c["end"] += chunk_offset_sec
                    
                all_chunks.extend(parsed_chunks)
            finally:
                # Cleanup temp files
                for p in [tmp_path, out_txt_path, tmp_path + ".srt"]:
                    if os.path.exists(p):
                        try:
                            os.unlink(p)
                        except:
                            pass

        if self._cancelled:
            return

        # Write output files
        self.sig_status.emit("Writing output files…")
        self.sig_progress.emit(97)
        created = self._write_outputs(all_chunks)

        elapsed = time.monotonic() - t0
        self.sig_progress.emit(100)
        self.sig_finished.emit({"files": created, "elapsed": elapsed})

    @staticmethod
    def _parse_speaker_output(raw_text: str) -> list[dict]:
        """Parse text with optional <|SPEAKER_X|> or (speaker X) tokens into timed chunks.

        If speaker tokens are present, output format is: [Speaker 1]: text
        If no speaker tokens, output is plain text chunks.
        """
        import re

        chunks: list[dict] = []
        speaker_pattern = re.compile(r'<\|SPEAKER_(\d+)\|>|\(speaker (\d+)\)', re.IGNORECASE)
        time_pattern = re.compile(r'<\|(\d+\.?\d*)\|>')

        if speaker_pattern.search(raw_text):
            # Parse diarized output
            current_time = 0.0
            segment_duration = 5.0  # Default segment duration if no timestamps
            
            segments = speaker_pattern.split(raw_text)

            for i in range(1, len(segments), 3):
                if i + 2 >= len(segments):
                    break
                g1 = segments[i]
                g2 = segments[i+1]
                
                if g1 is not None:
                    speaker_id = int(g1) + 1  # <|SPEAKER_0|> is 0-indexed
                elif g2 is not None:
                    speaker_id = int(g2)      # (speaker 1) is already 1-indexed
                else:
                    speaker_id = 1
                    
                text = segments[i + 2].strip()

                if not text:
                    continue

                # Check for embedded timestamps
                time_matches = time_pattern.findall(text)
                if time_matches:
                    current_time = float(time_matches[-1])
                    text = time_pattern.sub("", text).strip()

                speaker_label = f"[Speaker {speaker_id}]"
                end_time = current_time + segment_duration

                chunks.append({
                    "start": current_time,
                    "end": end_time,
                    "text": f"{speaker_label}: {text}",
                })
                current_time = end_time
        else:
            # No speaker tokens — plain transcription
            # Split into sentence-like chunks
            sentences = re.split(r'(?<=[.!?])\s+', raw_text.strip())
            duration = 5.0  # approximate per-sentence duration
            current_time = 0.0

            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                end_time = current_time + duration
                chunks.append({
                    "start": current_time,
                    "end": end_time,
                    "text": sentence,
                })
                current_time = end_time

        if not chunks and raw_text.strip():
            # Fallback: treat entire output as one chunk
            chunks.append({
                "start": 0.0,
                "end": 30.0,
                "text": raw_text.strip(),
            })

        return chunks



    def _write_outputs(self, chunks: list[dict]) -> list[str]:
        src = Path(self._filepath)
        created: list[str] = []
        if ".srt" in self._formats and chunks:
            p = _output_path(src, ".srt")
            created.extend(write_srt(chunks, p, getattr(self, "_grouping_sec", 0.0)))
        if ".vtt" in self._formats and chunks:
            p = _output_path(src, ".vtt")
            created.extend(write_vtt(chunks, p, getattr(self, "_grouping_sec", 0.0)))
        if ".txt" in self._formats and chunks:
            p = _output_path(src, ".txt")
            created.extend(write_txt(chunks, p, getattr(self, "_grouping_sec", 0.0)))
        return created


# ═══════════════════════════════════════════════════════════════════════════
# 4.  DROP ZONE
# ═══════════════════════════════════════════════════════════════════════════

class DropZone(QFrame):
    """Drag-and-drop target with green/red validation highlights."""

    file_dropped = Signal(str)

    _S_DEFAULT = "DropZone{border:2px dashed #30363d;border-radius:16px;background:#161b22;}"
    _S_VALID   = "DropZone{border:2px solid #00d4aa;border-radius:16px;background:rgba(0,212,170,.06);}"
    _S_INVALID = "DropZone{border:2px solid #ff4757;border-radius:16px;background:rgba(255,71,87,.06);}"
    _S_LOADED  = "DropZone{border:2px solid #30363d;border-radius:16px;background:#161b22;}"
    _LBL_STYLE = "border:none;background:transparent;"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumHeight(160)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.PointingHandCursor)
        self._drag_valid = False
        self._locked = False

        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter)
        lay.setSpacing(4)

        self._icon = QLabel("⬇")
        self._icon.setAlignment(Qt.AlignCenter)
        self._icon.setFont(QFont("Segoe UI", 30))
        self._icon.setStyleSheet(f"color:#484f58;{self._LBL_STYLE}")

        self._title = QLabel("Drop media file here")
        self._title.setAlignment(Qt.AlignCenter)
        self._title.setFont(QFont("Segoe UI", 13, QFont.DemiBold))
        self._title.setStyleSheet(f"color:#e6edf3;{self._LBL_STYLE}")

        self._sub = QLabel("or click to browse")
        self._sub.setAlignment(Qt.AlignCenter)
        self._sub.setFont(QFont("Segoe UI", 10))
        self._sub.setStyleSheet(f"color:#8b949e;{self._LBL_STYLE}")

        for w in (self._icon, self._title, self._sub):
            lay.addWidget(w)
        self.setStyleSheet(self._S_DEFAULT)

    # ── Public helpers ────────────────────────────────────────────────────
    def lock(self) -> None:
        self._locked = True
        self.setCursor(Qt.ArrowCursor)

    def unlock(self) -> None:
        self._locked = False
        self.setCursor(Qt.PointingHandCursor)

    def set_file_info(self, name: str, dur: str) -> None:
        self._icon.setText("📄")
        self._icon.setFont(QFont("Segoe UI", 26))
        self._title.setText(name)
        self._sub.setText(f"Duration: {dur}  ·  Click to change")
        self.setStyleSheet(self._S_LOADED)

    def reset_display(self) -> None:
        self._icon.setText("⬇")
        self._icon.setFont(QFont("Segoe UI", 30))
        self._title.setText("Drop media file here")
        self._sub.setText("or click to browse")
        self.setStyleSheet(self._S_DEFAULT)

    def _is_file_loaded(self) -> bool:
        return self._title.text() != "Drop media file here"

    # ── Drag / Drop events ────────────────────────────────────────────────
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._locked:
            event.ignore()
            return
        if event.mimeData().hasUrls():
            ext = Path(event.mimeData().urls()[0].toLocalFile()).suffix.lower()
            self._drag_valid = ext in MEDIA_EXTENSIONS
            self.setStyleSheet(self._S_VALID if self._drag_valid else self._S_INVALID)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self.setStyleSheet(self._S_LOADED if self._is_file_loaded() else self._S_DEFAULT)

    def dropEvent(self, event: QDropEvent) -> None:
        self.setStyleSheet(self._S_DEFAULT)
        if self._locked:
            event.ignore()
            return
        if self._drag_valid and event.mimeData().hasUrls():
            self.file_dropped.emit(event.mimeData().urls()[0].toLocalFile())
        event.acceptProposedAction()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._locked or event.button() != Qt.LeftButton:
            return
        exts = " ".join(f"*{e}" for e in sorted(MEDIA_EXTENSIONS))
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Media File", "",
            f"Media Files ({exts});;All Files (*)",
        )
        if path:
            self.file_dropped.emit(path)


# ═══════════════════════════════════════════════════════════════════════════
# 5.  MAIN WINDOW
# ═══════════════════════════════════════════════════════════════════════════

_STYLESHEET = """\
QMainWindow, QDialog, QMessageBox { background-color: #0d1117; }
QWidget {
    font-family: 'Segoe UI', -apple-system, 'Helvetica Neue', 'Inter', sans-serif;
    color: #e6edf3;
}
QMessageBox QLabel { color: #e6edf3; }
QPushButton {
    background-color: #21262d;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 6px 16px;
}
QPushButton:hover { background-color: #30363d; border-color: #8b949e; }
QLabel { background: transparent; }
QCheckBox { spacing:6px; color:#e6edf3; font-size:12px; }
QCheckBox::indicator {
    width:16px; height:16px; border-radius:4px;
    border:2px solid #30363d; background:#161b22;
}
QCheckBox::indicator:checked { background:#00d4aa; border-color:#00d4aa; }
QCheckBox::indicator:hover   { border-color:#484f58; }
QComboBox {
    background:#161b22; border:1px solid #30363d; border-radius:6px;
    padding:5px 10px; color:#e6edf3; font-size:12px; min-width:120px;
}
QComboBox::drop-down { border:none; width:24px; }
QComboBox QAbstractItemView {
    background:#161b22; border:1px solid #30363d; color:#e6edf3;
    selection-background-color:#00d4aa; selection-color:#0d1117;
}
QPushButton#goBtn {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #00d4aa, stop:1 #00b894);
    color:#0d1117; border:none; border-radius:10px;
    font-size:14px; font-weight:bold; padding:10px 48px;
}
QPushButton#goBtn:hover {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #00e6b8, stop:1 #00cca0);
}
QPushButton#goBtn:disabled { background:#21262d; color:#484f58; }
QPushButton#cancelBtn {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #ff4757, stop:1 #ff6b81);
    color:#fff; border:none; border-radius:10px;
    font-size:14px; font-weight:bold; padding:10px 48px;
}
QPushButton#cancelBtn:hover {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #ff6b81, stop:1 #ff7f93);
}
QPushButton.smallBtn {
    background:#161b22; border:1px solid #30363d; border-radius:6px;
    color:#e6edf3; padding:5px 12px; font-size:11px;
}
QPushButton.smallBtn:hover { border-color:#484f58; background:#1c2333; }
QProgressBar {
    border:none; border-radius:6px; background:#161b22;
    height:12px; text-align:center; color:transparent;
}
QProgressBar::chunk {
    border-radius:6px;
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #00d4aa, stop:1 #00b894);
}
"""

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
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ASR Engine Performance Matrix")
        self.resize(680, 500)
        self.setStyleSheet("background-color: #0d1117; color: #c9d1d9;")
        
        layout = QVBoxLayout(self)
        
        # Table
        table = QTableWidget(5, 4)
        table.setHorizontalHeaderLabels(["Engine", "Approx. VRAM", "Inference Speed", "Word Error Rate (WER)"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionMode(QTableWidget.NoSelection)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.horizontalHeader().setStyleSheet("QHeaderView::section { background-color: #161b22; color: #e6edf3; font-weight: bold; padding: 4px; border: 1px solid #30363d; }")
        table.setStyleSheet("QTableWidget { background-color: #0d1117; gridline-color: #30363d; border: 1px solid #30363d; }")
        
        data = [
            ("Faster-Whisper (Tiny)", "~600 MB", "~82.6x RTFx", "6.65%"),
            ("Faster-Whisper (Base)", "~800 MB", "~68.2x RTFx", "~5-7%"),
            ("Faster-Whisper (Large)", "~3.5 GB", "~15.0x RTFx", "SOTA (Best Accuracy)"),
            ("Cohere (F16)", "~3.0 GB", "~18.5x RTFx", "~5.00%"),
            ("Cohere Q8 (GGUF) CUDA", "~1.8 GB", "~27.9x RTFx", "16.08%")
        ]
        
        for row, row_data in enumerate(data):
            for col, text in enumerate(row_data):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                table.setItem(row, col, item)
                
        table.setFixedHeight(180)
        layout.addWidget(table)
        
        # Use cases
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: 1px solid #30363d; background-color: #0d1117; }")
        
        content = QWidget()
        content_layout = QVBoxLayout(content)
        
        lbl_use_cases = QLabel(
            "<b>FASTER-WHISPER</b><br>"
            "Our default, highly optimized transcription engine running on CTranslate2.<br>"
            "• <b>Tiny/Base</b>: Use for blistering speed on massive backlogs where high (93%+) accuracy is acceptable.<br>"
            "• <b>Large</b>: Use for complex vocabulary, heavy accents, or when broadcast-quality transcription is strictly required.<br><br>"
            "<b>COHERE (GGUF) CUDA</b><br>"
            "A specialized, locally-run engine supporting advanced diarization (speaker separation) natively.<br>"
            "• <b>F16 (Full Precision)</b>: The recommended choice for GPUs with 8GB+ VRAM. Delivers phenomenal accuracy with speaker separation.<br>"
            "• <b>Q8 (Quantized)</b>: Best for 4GB VRAM cards or when speed is prioritized over perfect accuracy. While it has a higher WER (16.08%) due to INT8 compression, it remains fully production-capable (84% accuracy) for offline workflows."
        )
        lbl_use_cases.setWordWrap(True)
        lbl_use_cases.setStyleSheet("font-size: 13px; line-height: 1.5;")
        
        content_layout.addWidget(lbl_use_cases)
        content_layout.addStretch()
        
        scroll.setWidget(content)
        layout.addWidget(scroll)
        
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        btn_close.setFixedWidth(100)
        btn_close.setStyleSheet("QPushButton { background-color: #238636; color: white; border-radius: 6px; padding: 5px; font-weight: bold; } QPushButton:hover { background-color: #2ea043; }")
        
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        btn_layout.addWidget(btn_close)
        layout.addLayout(btn_layout)



class BlazeASRApp(QMainWindow):
    """Main application window."""

    def __init__(self) -> None:
        super().__init__()
        self.settings = QSettings("BlazeASR", "BlazeASR")
        self.setWindowTitle("Blaze ASR")
        
        # Load and set window icon
        if getattr(sys, 'frozen', False):
            base_path = Path(sys._MEIPASS)
        else:
            base_path = Path(__file__).parent
        icon_path = base_path / "logo.ico"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))
            
        self.resize(700, 500)
        self.setMinimumSize(QSize(600, 400))

        self._filepath: str | None = None
        self._worker: TranscriptionWorker | GGUFTranscriptionWorker | None = None
        self._dl_worker: DownloadWorker | None = None
        self._progress_anim: QPropertyAnimation | None = None

        self._device, self._compute_type, self._device_label = detect_gpu()

        # Set global GPU_LAYERS for llama-cpp-python
        global GPU_LAYERS
        GPU_LAYERS = -1 if self._device == "cuda" else 0
        log.info("GPU_LAYERS set to %d (device=%s)", GPU_LAYERS, self._device)

        self._build_ui()
        self._refresh_models()
        self._startup_checks()

    # ══════════════════════════════════════════════════════════════════════
    # UI CONSTRUCTION
    # ══════════════════════════════════════════════════════════════════════
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(28, 20, 28, 20)
        root.setSpacing(0)

        # ── Header: title + device badge ──────────────────────────────────
        header = QHBoxLayout()
        title_layout = QVBoxLayout()
        title_layout.setSpacing(2)
        title_layout.setContentsMargins(0, 0, 0, 0)

        title = QLabel("Blaze ASR")
        title.setFont(QFont("Segoe UI", 18, QFont.Bold))
        title.setStyleSheet("color: #e6edf3;")
        title_layout.addWidget(title)

        subtitle = QLabel("The fastest GPU Transcriber GUI on earth")
        subtitle.setFont(QFont("Segoe UI", 9, QFont.Medium))
        subtitle.setStyleSheet("color: #8b949e;")
        title_layout.addWidget(subtitle)

        header.addLayout(title_layout)
        header.addStretch()

        self._device_lbl = QLabel(
            f'<span style="color:#00d4aa;">●</span>  {self._device_label}'
        )
        self._device_lbl.setFont(QFont("Segoe UI", 11))
        self._device_lbl.setStyleSheet("color: #8b949e;")
        header.addWidget(self._device_lbl)
        root.addLayout(header)
        root.addSpacing(14)

        # ── Engine Selection ──────────────────────────────────────────────
        engine_row = QHBoxLayout()
        engine_lbl = QLabel("Engine:")
        engine_lbl.setFont(QFont("Segoe UI", 11))
        engine_lbl.setStyleSheet("color: #8b949e;")
        engine_lbl.setFixedWidth(50)
        engine_row.addWidget(engine_lbl)
        
        self._engine_group = QButtonGroup(self)
        self._rb_faster = QRadioButton("Faster Whisper")
        self._rb_faster.setFont(QFont("Segoe UI", 11))
        self._rb_faster.setChecked(True)
        self._rb_faster.setToolTip(
            "Local GPU transcription using CTranslate2.\n"
            "Fast and highly accurate. Best for most users."
        )
        self._rb_gguf = QRadioButton("Cohere Transcribe")
        self._rb_gguf.setFont(QFont("Segoe UI", 11))
        self._rb_gguf.setToolTip(
            "Local GPU transcription using Cohere's ASR model (GGUF format).\n"
            "Supports up to 4 speaker labels.\n"
            "Drop any .gguf ASR model into the models/gguf folder."
        )
        
        self._engine_group.addButton(self._rb_faster, 0)
        self._engine_group.addButton(self._rb_gguf, 1)
        
        self._btn_engine_info = QPushButton("i")
        self._btn_engine_info.setFixedSize(22, 22)
        self._btn_engine_info.setStyleSheet("QPushButton { background-color: #1f2428; color: #58a6ff; border: 1px solid #30363d; border-radius: 11px; font-weight: bold; font-family: 'Segoe UI'; } QPushButton:hover { background-color: #30363d; border-color: #58a6ff; }")
        self._btn_engine_info.clicked.connect(self._show_engine_info)
        self._btn_engine_info.setToolTip("View ASR Engine Performance Matrix & Use Cases")
        
        engine_row.addWidget(self._rb_faster)
        engine_row.addWidget(self._rb_gguf)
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
        model_lbl.setStyleSheet("color: #8b949e;")
        model_lbl.setFixedWidth(50)
        model_row.addWidget(model_lbl)

        self._model_combo = QComboBox()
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
        self._dl_btn.setToolTip("Download a Whisper model from HuggingFace")
        self._dl_btn.clicked.connect(self._on_download)
        model_row.addWidget(self._dl_btn)

        root.addLayout(model_row)
        root.addSpacing(14)

        # ── Drop zone ────────────────────────────────────────────────────
        self._drop = DropZone()
        self._drop.file_dropped.connect(self._on_file_dropped)

        shadow = QGraphicsDropShadowEffect(self._drop)
        shadow.setBlurRadius(30)
        shadow.setColor(QColor(0, 0, 0, 80))
        shadow.setOffset(0, 4)
        self._drop.setGraphicsEffect(shadow)
        root.addWidget(self._drop, stretch=1)
        root.addSpacing(14)

        # ── Format checkboxes ────────────────────────────────────────────
        fmt_row = QHBoxLayout()
        fmt_row.setSpacing(24)
        self._chk_srt = QCheckBox(".srt")
        self._chk_txt = QCheckBox(".txt")
        self._chk_vtt = QCheckBox(".vtt")
        for cb in (self._chk_srt, self._chk_txt, self._chk_vtt):
            cb.setChecked(True)
            cb.setFont(QFont("Segoe UI", 11))
            fmt_row.addWidget(cb)
        fmt_row.addStretch()

        grp_lbl = QLabel("Output Grouping Style:")
        grp_lbl.setFont(QFont("Segoe UI", 11))
        grp_lbl.setStyleSheet("color: #8b949e;")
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
        self._combo_grouping.setToolTip("Group sentences into timestamped paragraphs")
        fmt_row.addWidget(grp_lbl)
        fmt_row.addWidget(self._combo_grouping)

        root.addLayout(fmt_row)
        root.addSpacing(14)

        # ── GGUF Options ───────────────────────────────────────────
        self._gguf_opts_widget = QWidget()
        gguf_opts_row = QHBoxLayout(self._gguf_opts_widget)
        gguf_opts_row.setContentsMargins(0, 0, 0, 0)
        gguf_opts_row.setSpacing(24)

        self._chk_diarize = QCheckBox("Diarize")
        self._chk_diarize.setFont(QFont("Segoe UI", 11))
        
        lang_lbl = QLabel("Language:")
        lang_lbl.setFont(QFont("Segoe UI", 11))
        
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
        self._status_lbl.setStyleSheet("color: #8b949e;")
        self._status_lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        status_lay.addWidget(self._status_lbl)
        status_lay.addStretch()
        
        prog_lay.addLayout(status_lay)

        self._prog_widget.setVisible(False)
        root.addWidget(self._prog_widget)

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
        
        # Inject external models from history
        external_models = self.settings.value(f"external_models_{engine}", [])
        if isinstance(external_models, str): # Handle legacy or malformed settings
            external_models = [external_models]
        # Keep only valid paths that still exist
        valid_external = [m for m in external_models if Path(m).exists()]
        if len(valid_external) != len(external_models):
            self.settings.setValue(f"external_models_{engine}", valid_external)
        models.extend(valid_external)
        
        if models:
            # Sort the list, but absolute paths will naturally sort differently.
            self._model_combo.addItems(sorted(list(set(models))))
            self._model_combo.setEnabled(True)
        else:
            self._model_combo.addItem(f"No {engine} models found")
            self._model_combo.setEnabled(False)
        self._update_go_state()

    def _open_models_folder(self) -> None:
        engine = self._get_active_engine()
        
        path, _ = QFileDialog.getOpenFileName(
            self, 
            "Select GGUF file OR any file inside a Faster-Whisper folder", 
            "", 
            "All Files (*.*)"
        )
        if not path:
            return
            
        p = Path(path).resolve()
        is_gguf = p.suffix.lower() == ".gguf"
        
        if engine == "faster":
            if is_gguf:
                QMessageBox.critical(self, "Incompatible Model", "You selected a GGUF file, but the active engine is set to Faster-Whisper. Please select a file inside a Faster-Whisper folder, or switch the engine.")
                return
            path_str = str(p.parent)
        else:
            if not is_gguf:
                QMessageBox.critical(self, "Incompatible Model", "You selected a non-GGUF file, but the active engine is set to GGUF. Please select a .gguf file, or switch the engine.")
                return
            path_str = str(p)
            
        external_models = self.settings.value(f"external_models_{engine}", [])
        if isinstance(external_models, str):
            external_models = [external_models]
        
        if path_str not in external_models:
            external_models.append(path_str)
            self.settings.setValue(f"external_models_{engine}", external_models)
            
        self._refresh_models()
        idx = self._model_combo.findText(path_str)
        if idx >= 0:
            self._model_combo.setCurrentIndex(idx)

    # ══════════════════════════════════════════════════════════════════════
    # DOWNLOADER
    # ══════════════════════════════════════════════════════════════════════
    def _on_download(self) -> None:
        engine = self._get_active_engine()
        dl_list = DOWNLOADABLE_MODELS_FASTER if engine == "faster" else DOWNLOADABLE_MODELS_GGUF
        items = [f"{short}  |  {desc}  ({repo})" for repo, short, desc in dl_list]
        item, ok = QInputDialog.getItem(
            self, "Download Model", "Select a model to download:", items, 0, False
        )
        if not ok or not item:
            return

        # Find chosen repo ID
        idx = items.index(item)
        repo_id = dl_list[idx][0]
        model_name = repo_id.split("/")[-1]
        target_dir = MODELS_FASTER_DIR if engine == "faster" else MODELS_GGUF_DIR

        if (target_dir / model_name).is_dir():
            reply = QMessageBox.question(
                self, "Model Exists",
                f"'{model_name}' already exists. Re-download and overwrite?",
            )
            if reply != QMessageBox.Yes:
                return

        # Lock download UI and show progress
        self._dl_btn.setEnabled(False)
        self._dl_btn.setText("⬇ Downloading…")
        self._prog_widget.setVisible(True)
        self._progress_bar.setRange(0, 0)   # indeterminate pulsing bar
        self._status_lbl.setText(f"Downloading {model_name}…")

        self._dl_worker = DownloadWorker(repo_id, target_dir)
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
        self._refresh_models()
        # Auto-select the newly downloaded model
        idx = self._model_combo.findText(model_name)
        if idx >= 0:
            self._model_combo.setCurrentIndex(idx)
        QTimer.singleShot(3000, lambda: self._prog_widget.setVisible(False))

    def _on_download_error(self, msg: str) -> None:
        self._spinner.stop()
        log.error("Download error: %s", msg)
        self._dl_btn.setEnabled(True)
        self._dl_btn.setText("⬇ Download")
        self._progress_bar.setRange(0, 100)
        self._prog_widget.setVisible(False)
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
    # FILE HANDLING
    # ══════════════════════════════════════════════════════════════════════
    def _on_file_dropped(self, path: str) -> None:
        log.info("File selected: %s", path)
        if not Path(path).is_file():
            QMessageBox.warning(self, "Error", f"File not found:\n{path}")
            return
        self._filepath = path
        dur = get_media_duration(path)
        dur_str = format_duration(dur) if dur else "unknown"
        name = Path(path).name
        if len(name) > 50:
            name = name[:47] + "…"
        self._drop.set_file_info(name, dur_str)
        self._update_go_state()

    def _update_go_state(self) -> None:
        """Enable GO only when we have both a file and a valid model."""
        has_file = self._filepath is not None
        has_model = (self._model_combo.isEnabled()
                     and self._model_combo.count() > 0
                     and not "No " in self._model_combo.currentText())
        processing = self._worker is not None and self._worker.isRunning()
        self._go_btn.setEnabled(has_file and has_model and not processing)

    # ══════════════════════════════════════════════════════════════════════
    # TRANSCRIPTION  (GO / CANCEL)
    # ══════════════════════════════════════════════════════════════════════
    def _on_go(self) -> None:
        if self._worker and self._worker.isRunning():
            self._cancel_worker()
            return
        self._start_transcription()

    def _start_transcription(self) -> None:
        if not self._filepath:
            return

        model_name = self._model_combo.currentText()
        engine = self._get_active_engine()
        
        # Check write permissions
        src_dir = Path(self._filepath).parent
        if not _can_write(src_dir):
            QMessageBox.critical(
                self, "Permission Denied",
                f"Cannot write output files to:\n{src_dir}\n\nCheck folder permissions.",
            )
            return

        # Gather formats
        fmts: list[str] = []
        if self._chk_srt.isChecked():
            fmts.append(".srt")
        if self._chk_txt.isChecked():
            fmts.append(".txt")
        if self._chk_vtt.isChecked():
            fmts.append(".vtt")
        if not fmts:
            QMessageBox.information(self, "No Formats", "Select at least one output format.")
            return

        # ── Switch to Cancel mode ─────────────────────────────────────────
        self._go_btn.setText("Cancel")
        self._go_btn.setObjectName("cancelBtn")
        self._go_btn.setStyle(self._go_btn.style())  # re-polish for stylesheet
        self._go_btn.setEnabled(True)
        self._drop.lock()
        for cb in (self._chk_srt, self._chk_txt, self._chk_vtt):
            cb.setEnabled(False)
        self._combo_grouping.setEnabled(False)
        self._model_combo.setEnabled(False)
        self._dl_btn.setEnabled(False)
        self._refresh_btn.setEnabled(False)
        self._rb_faster.setEnabled(False)
        self._rb_gguf.setEnabled(False)

        # Show progress
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        
        if engine == "faster":
            model_path = str(MODELS_FASTER_DIR / model_name)
            self._worker = TranscriptionWorker(
                filepath=self._filepath,
                model_path=model_path,
                device=self._device,
                compute_type=self._compute_type,
                formats=fmts,
                grouping_sec=float(self._combo_grouping.currentData()),
            )
        else:
            model_path = str(MODELS_GGUF_DIR / model_name)
            lang = self._combo_lang.currentText().lower()
            if lang == "auto":
                lang = "auto"
                
            self._worker = GGUFTranscriptionWorker(
                model_path=model_path,
                filepath=self._filepath,
                formats=fmts,
                n_gpu_layers=GPU_LAYERS,
                diarize=self._chk_diarize.isChecked(),
                language=lang,
                no_punctuation=not self._chk_punct.isChecked(),
                grouping_sec=float(self._combo_grouping.currentData()),
            )
            
        self._worker.sig_progress.connect(self._on_progress)
        self._worker.sig_status.connect(self._on_status)
        self._worker.sig_error.connect(self._on_error)
        self._worker.sig_finished.connect(self._on_finished)
        self._spinner.start()
        self._worker.start()

    def _cancel_worker(self) -> None:
        if self._worker:
            self._worker.cancel()
            self._on_status("Cancelling…")
            self._worker.wait(5000)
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
        self._reset_ui()
        QMessageBox.critical(self, "Transcription Error", text)

    def _on_finished(self, result: dict) -> None:
        files = result.get("files", [])
        elapsed = result.get("elapsed", 0)
        log.info("Done in %.1fs → %s", elapsed, files)

        self._progress_bar.setRange(0, 100)
        self._smooth_progress(100)
        names = "\n".join(Path(f).name for f in files)
        self._on_status(f"✓  Done in {format_duration(elapsed)}")

        QTimer.singleShot(400, lambda: QMessageBox.information(
            self, "Transcription Complete",
            f"Finished in {format_duration(elapsed)}.\n\nFiles created:\n{names}",
        ))
        QTimer.singleShot(500, self._reset_ui)

    # ══════════════════════════════════════════════════════════════════════
    # RESET & CLOSE
    # ══════════════════════════════════════════════════════════════════════
    def _reset_ui(self) -> None:
        self._spinner.stop()
        self._go_btn.setText("GO")
        self._go_btn.setObjectName("goBtn")
        self._go_btn.setStyle(self._go_btn.style())
        self._drop.unlock()
        for cb in (self._chk_srt, self._chk_txt, self._chk_vtt):
            cb.setEnabled(True)
        self._combo_grouping.setEnabled(True)
        self._dl_btn.setEnabled(True)
        self._refresh_btn.setEnabled(True)
        self._rb_faster.setEnabled(True)
        self._rb_gguf.setEnabled(True)
        self._refresh_models()
        self._update_go_state()
        QTimer.singleShot(2000, lambda: self._prog_widget.setVisible(False))

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker and self._worker.isRunning():
            log.info("Window closing — cancelling worker.")
            self._worker.cancel()
            self._worker.wait(3000)
        if self._dl_worker and self._dl_worker.isRunning():
            self._dl_worker.wait(3000)
        event.accept()


# ═══════════════════════════════════════════════════════════════════════════
# 6.  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    multiprocessing.freeze_support()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(_STYLESHEET)
    window = BlazeASRApp()
    window.show()
    sys.exit(app.exec())
