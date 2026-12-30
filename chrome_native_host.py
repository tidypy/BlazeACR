#!/usr/bin/env python3
"""
Blaze ASR — Chrome / Edge / Brave Native Messaging Host (--native-host) & 1-Click Registrar.

Allows the Blaze ASR Manifest V3 browser extension to wake a silent, zero-GUI local GPU/CPU
transcription backend over stdio (zero open HTTP ports, zero cloud APIs, zero console window).

Protocol:
    Chrome Native Messaging standard framing:
    4-byte little-endian uint32 byte-length prefix + UTF-8 JSON payload on stdin/stdout.
"""

from __future__ import annotations

import atexit
import base64
import configparser
import ctypes
from ctypes import wintypes
import gc
import hashlib
import io
import json
import logging
import os
import platform
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import wave
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger("blaze_asr")

IS_WINDOWS = platform.system() == "Windows"
IS_MACOS = platform.system() == "Darwin"

NATIVE_HOST_NAME = "com.blazeasr.native"
OFFICIAL_CHROME_EXT_ID = "acdiifpoammlohhabhhdlembbppagbfa"
CHROME_WEB_STORE_URL = f"https://chromewebstore.google.com/detail/blaze-asr/{OFFICIAL_CHROME_EXT_ID}"


def compute_unpacked_extension_id(ext_dir: Path) -> str:
    """Compute Chromium's deterministic 32-char extension ID (a-p) for an unpacked folder path."""
    resolved = str(ext_dir.resolve())
    if IS_WINDOWS and len(resolved) >= 2 and resolved[1] == ":":
        resolved = resolved[0].upper() + resolved[1:]
        raw_bytes = resolved.encode("utf-16le")
    else:
        raw_bytes = resolved.encode("utf-8")
    digest_hex = hashlib.sha256(raw_bytes).hexdigest()[:32]
    return digest_hex.translate(str.maketrans("0123456789abcdef", "abcdefghijklmnop"))


def detect_installed_chrome_extension_details(
    ext_id: str = OFFICIAL_CHROME_EXT_ID,
) -> tuple[list[str], list[str]]:
    """Read-only check for installed Store or dev-loaded Blaze ASR extensions across Chromium browsers.

    Returns (browser_labels, discovered_extension_ids).
    """
    found_browsers: list[str] = []
    discovered_ids: list[str] = []
    targets: list[tuple[str, Path]] = []
    if IS_WINDOWS:
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        if str(local_app):
            targets = [
                ("Google Chrome", local_app / "Google" / "Chrome" / "User Data"),
                ("Microsoft Edge", local_app / "Microsoft" / "Edge" / "User Data"),
                ("Brave Browser", local_app / "BraveSoftware" / "Brave-Browser" / "User Data"),
            ]
    elif IS_MACOS:
        home = Path.home()
        targets = [
            ("Google Chrome", home / "Library" / "Application Support" / "Google" / "Chrome"),
            ("Microsoft Edge", home / "Library" / "Application Support" / "Microsoft Edge"),
            ("Brave Browser", home / "Library" / "Application Support" / "BraveSoftware" / "Brave-Browser"),
        ]
    else:
        home = Path.home()
        targets = [
            ("Google Chrome", home / ".config" / "google-chrome"),
            ("Chromium", home / ".config" / "chromium"),
            ("Brave Browser", home / ".config" / "BraveSoftware" / "Brave-Browser"),
        ]

    for label, user_data in targets:
        try:
            if not user_data.is_dir():
                continue
            profile_dirs = [user_data / "Default"]
            for p in user_data.iterdir():
                if p.is_dir() and p.name.startswith("Profile "):
                    profile_dirs.append(p)
            browser_hit = False
            for prof in profile_dirs:
                ext_dir = prof / "Extensions" / ext_id
                if ext_dir.is_dir() and any(ext_dir.iterdir()):
                    browser_hit = True
                    if ext_id not in discovered_ids:
                        discovered_ids.append(ext_id)
                # Also detect dev-loaded unpacked Blaze ASR extension in Preferences / Secure Preferences
                for pref_name in ("Preferences", "Secure Preferences"):
                    pref_file = prof / pref_name
                    if not pref_file.is_file():
                        continue
                    try:
                        data = json.loads(pref_file.read_text(encoding="utf-8", errors="ignore"))
                        settings = data.get("extensions", {}).get("settings", {})
                        if not isinstance(settings, dict):
                            continue
                        for eid, meta in settings.items():
                            if not isinstance(meta, dict) or not _EXT_ID_RE.match(str(eid)):
                                continue
                            manifest = meta.get("manifest") or {}
                            short_name = str(manifest.get("short_name", "")).strip().lower()
                            name = str(manifest.get("name", "")).strip().lower()
                            if eid == ext_id or short_name == "blaze asr" or name.startswith("blaze asr"):
                                browser_hit = True
                                if eid not in discovered_ids:
                                    discovered_ids.append(eid)
                    except Exception:
                        continue
            if browser_hit and label not in found_browsers:
                found_browsers.append(label)
        except OSError:
            continue
    return found_browsers, discovered_ids


def detect_installed_chrome_extension(ext_id: str = OFFICIAL_CHROME_EXT_ID) -> list[str]:
    """Read-only check for whether the Chrome/Edge/Brave extension is installed locally."""
    browsers, _ids = detect_installed_chrome_extension_details(ext_id)
    return browsers

VRAM_IDLE_SECONDS: dict[str, int | None] = {
    "idle_5m": 300,
    "idle_15m": 900,
    "after_paste": 0,
    "pinned": None,
}
DEFAULT_VRAM_POLICY = "idle_5m"

_CLEAN_SPECIAL_RE = re.compile(
    r"<\|[^|>]+?\|>|\(speaker\s+\d+\)|\[Speaker\s+\d+\]:?",
    re.IGNORECASE,
)


# ═══════════════════════════════════════════════════════════════════════════
# 1.  PORTABLE SETTINGS.INI READER / WRITER (ZERO-QT DEPENDENCY)
# ═══════════════════════════════════════════════════════════════════════════

class _PortableIniStore:
    """Lightweight reader/writer compatible with QSettings(settings.ini, IniFormat) [vtt] section."""

    def __init__(self, ini_path: Path) -> None:
        self._path = ini_path

    def _load(self) -> configparser.RawConfigParser:
        cfg = configparser.RawConfigParser()
        cfg.optionxform = str  # preserve exact key case
        if self._path.is_file():
            try:
                cfg.read(self._path, encoding="utf-8")
            except Exception as exc:
                log.debug("Native host ini read warning: %s", exc)
        return cfg

    def get(self, section: str, key: str, default: str = "") -> str:
        cfg = self._load()
        if cfg.has_option(section, key):
            val = cfg.get(section, key).strip()
            if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
                val = val[1:-1]
            return val
        return default

    def set(self, section: str, key: str, value: str) -> None:
        cfg = self._load()
        if not cfg.has_section(section):
            cfg.add_section(section)
        cfg.set(section, key, str(value))
        try:
            with open(self._path, "w", encoding="utf-8") as fh:
                cfg.write(fh, space_around_delimiters=False)
        except OSError as exc:
            log.warning("Could not persist settings.ini: %s", exc)


# ═══════════════════════════════════════════════════════════════════════════
# 2.  WIN32 JOB OBJECT ANTI-ORPHAN GUARD
# ═══════════════════════════════════════════════════════════════════════════

_WIN_JOB_HANDLE: int | None = None


def _bind_kill_on_close_job(proc: subprocess.Popen) -> None:
    """Ensure Windows terminates crispasr.exe automatically if Chrome kills this native host."""
    global _WIN_JOB_HANDLE
    if not IS_WINDOWS or proc is None:
        return
    try:
        kernel32 = ctypes.windll.kernel32
        ulong_ptr = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

        class _BASIC(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ulong_ptr),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
            )]

        class _EXT(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BASIC),
                ("IoInfo", _IO),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        if _WIN_JOB_HANDLE is None:
            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return
            info = _EXT()
            info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
                kernel32.CloseHandle(job)
                return
            _WIN_JOB_HANDLE = int(job)
        hproc = int(getattr(proc, "_handle", 0))
        if hproc:
            kernel32.AssignProcessToJobObject(wintypes.HANDLE(_WIN_JOB_HANDLE), wintypes.HANDLE(hproc))
    except Exception as exc:
        log.debug("Native host JobObject bind skipped: %s", exc)


# ═══════════════════════════════════════════════════════════════════════════
# 3.  HEADLESS WARM-VRAM ENGINE FOR CHROME NATIVE MESSAGING
# ═══════════════════════════════════════════════════════════════════════════

def _clean_text(raw: str) -> str:
    cleaned = _CLEAN_SPECIAL_RE.sub(" ", raw or "")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned.strip()


def _estimate_size(path: Path) -> int:
    try:
        if path.is_file():
            return path.stat().st_size
        if path.is_dir():
            mbin = path / "model.bin"
            if mbin.is_file():
                return mbin.stat().st_size
            return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    except OSError:
        pass
    return 10**12


def _short_label(engine: str, raw_name: str) -> str:
    icon = "🔥" if engine == "gguf" else "🐢"
    base = Path(raw_name).name
    if base.lower().endswith(".gguf"):
        base = base[:-5]
    low = base.lower()
    if "parakeet-redux" in low:
        return "⚡ Parakeet Redux"
    if "parakeet-tdt-0.6b-v2" in low:
        return f"{icon} Parakeet 0.6B v2"
    if "parakeet-tdt-0.6b-v3" in low:
        return f"{icon} Parakeet 0.6B v3"
    if "parakeet-tdt-1.1b" in low:
        return f"{icon} Parakeet 1.1B"
    if low.startswith("faster-whisper-"):
        return f"{icon} Whisper {base[len('faster-whisper-'):].capitalize()}"
    return f"{icon} {base[:20]}"


class HeadlessNativeBackend:
    """Zero-Qt warm-VRAM engine servicing Chrome Native Messaging requests."""

    def __init__(
        self,
        runtime_root: Path,
        bin_dir: Path,
        models_faster_dir: Path,
        models_gguf_dir: Path,
        crispasr_cache_dir: Path,
        scan_models_fn: Callable[[str], list[str]],
        validate_model_fn: Callable[[str, str], tuple[bool, str]],
        detect_gpu_fn: Callable[[], tuple[str, str, str]],
        popen_kwargs_fn: Callable[[], dict],
    ) -> None:
        self._runtime_root = runtime_root
        self._bin_dir = bin_dir
        self._models_faster_dir = models_faster_dir
        self._models_gguf_dir = models_gguf_dir
        self._crispasr_cache_dir = crispasr_cache_dir
        self._scan_models_fn = scan_models_fn
        self._validate_model_fn = validate_model_fn
        self._detect_gpu_fn = detect_gpu_fn
        self._popen_kwargs_fn = popen_kwargs_fn
        self._ini = _PortableIniStore(runtime_root / "settings.ini")

        self._lock = threading.RLock()
        self._server_proc: subprocess.Popen | None = None
        self._server_port: int = 0
        self._whisper_model = None
        self._loaded_key: tuple[str, str] | None = None
        self._warming = False
        self._generation = 0
        self._idle_timer: threading.Timer | None = None
        self._shared_server_file = self._crispasr_cache_dir.parent / "active_vtt_server.json"

        self._device, _ct, self._device_label = detect_gpu_fn()
        self._engine = ""
        self._model_name = ""
        self._model_path = ""
        self._model_short = ""
        self._vram_policy = self._load_vram_policy()
        self._language = self._ini.get("vtt", "language", "auto") or "auto"
        self._resolve_active_model()

        atexit.register(self.unload_vram)

    def _load_vram_policy(self) -> str:
        pol = self._ini.get("vtt", "vram_policy", DEFAULT_VRAM_POLICY)
        return pol if pol in VRAM_IDLE_SECONDS else DEFAULT_VRAM_POLICY

    def list_models(self) -> list[dict]:
        prefer_cuda = self._device == "cuda"
        order = ("gguf", "faster") if prefer_cuda else ("faster", "gguf")
        out: list[dict] = []
        for eng in order:
            base_dir = self._models_gguf_dir if eng == "gguf" else self._models_faster_dir
            items: list[dict] = []
            for nm in self._scan_models_fn(eng):
                ok, _reason = self._validate_model_fn(eng, nm)
                if not ok:
                    continue
                cand = Path(nm)
                resolved = cand if cand.is_absolute() else (base_dir / nm)
                sz = _estimate_size(resolved)
                sz_txt = f"{sz / (1024 * 1024):.0f} MB" if sz < 1024**3 else f"{sz / (1024**3):.2f} GB"
                items.append({
                    "engine": eng,
                    "name": nm,
                    "full_path": str(resolved),
                    "short": _short_label(eng, nm),
                    "size_label": sz_txt,
                    "size_bytes": sz,
                })
            items.sort(key=lambda d: (d["size_bytes"], d["name"].lower()))
            out.extend(items)
        return out

    def _resolve_active_model(self) -> None:
        models = self.list_models()
        saved_eng = self._ini.get("vtt", "engine", "")
        saved_mdl = self._ini.get("vtt", "model", "")
        chosen = None
        for m in models:
            if m["engine"] == saved_eng and m["name"] == saved_mdl:
                chosen = m
                break
        if chosen is None and models:
            chosen = models[0]
            self._ini.set("vtt", "engine", chosen["engine"])
            self._ini.set("vtt", "model", chosen["name"])
        if chosen:
            self._engine = chosen["engine"]
            self._model_name = chosen["name"]
            self._model_path = chosen["full_path"]
            self._model_short = chosen["short"]
        else:
            self._engine = ""
            self._model_name = ""
            self._model_path = ""
            self._model_short = ""

    def _probe_shared_gguf_port(self, expected_model_path: str) -> int:
        """Check if Blaze Desktop's Floating Widget already has this exact GGUF model warm on localhost."""
        try:
            if not expected_model_path or not self._shared_server_file.is_file():
                return 0
            info = json.loads(self._shared_server_file.read_text(encoding="utf-8"))
            if str(info.get("engine", "")) != "gguf":
                return 0
            port = int(info.get("port", 0))
            if port <= 0:
                return 0
            shared_path = Path(str(info.get("model_path", ""))).resolve()
            if shared_path != Path(expected_model_path).resolve():
                return 0
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.25) as resp:
                if resp.status == 200:
                    return port
        except Exception:
            pass
        return 0

    @property
    def is_warm(self) -> bool:
        with self._lock:
            if not self._model_path:
                return False
            if self._loaded_key == (self._engine, self._model_path):
                if self._engine == "gguf":
                    if self._server_proc is not None and self._server_proc.poll() is None and self._server_port > 0:
                        return True
                elif self._whisper_model is not None:
                    return True
            engine = self._engine
            mpath = self._model_path
        if engine == "gguf":
            return self._probe_shared_gguf_port(mpath) > 0
        return False

    def status_payload(self) -> dict:
        return {
            "ok": True,
            "host": NATIVE_HOST_NAME,
            "version": "1.0.0",
            "device": self._device,
            "device_label": self._device_label,
            "engine": self._engine,
            "model": self._model_name,
            "model_short": self._model_short,
            "vram_warm": self.is_warm,
            "vram_policy": self._vram_policy,
            "language": self._language,
            "models": [
                {
                    "engine": m["engine"],
                    "name": m["name"],
                    "short": m["short"],
                    "size_label": m["size_label"],
                }
                for m in self.list_models()
            ],
        }

    def _cancel_idle_timer(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle_timer(self) -> None:
        self._cancel_idle_timer()
        sec = VRAM_IDLE_SECONDS.get(self._vram_policy)
        if sec and sec > 0 and self.is_warm:
            t = threading.Timer(float(sec), self.unload_vram)
            t.daemon = True
            t.start()
            self._idle_timer = t

    def unload_vram(self) -> None:
        self._cancel_idle_timer()
        proc_to_kill: subprocess.Popen | None = None
        had_res = False
        with self._lock:
            proc_to_kill = self._server_proc
            self._server_proc = None
            self._server_port = 0
            if self._whisper_model is not None:
                self._whisper_model = None
                had_res = True
            if proc_to_kill is not None:
                had_res = True
            self._loaded_key = None

        if proc_to_kill is not None:
            try:
                if proc_to_kill.poll() is None:
                    proc_to_kill.terminate()
                    try:
                        proc_to_kill.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc_to_kill.kill()
                        proc_to_kill.wait(timeout=1.0)
            except Exception:
                pass
        if had_res:
            gc.collect()
            log.info("Chrome Native Host: VRAM unloaded.")

    def set_model(self, engine: str, model_name: str) -> dict:
        models = self.list_models()
        match = next((m for m in models if m["engine"] == engine and m["name"] == model_name), None)
        if not match:
            return {"ok": False, "error": f"Model not found: {engine}/{model_name}"}
        with self._lock:
            changed = (engine, match["full_path"]) != (self._engine, self._model_path)
            if changed:
                self._generation += 1
            self._engine = engine
            self._model_name = match["name"]
            self._model_path = match["full_path"]
            self._model_short = match["short"]
        self._ini.set("vtt", "engine", engine)
        self._ini.set("vtt", "model", match["name"])
        if changed:
            self.unload_vram()
            if self._vram_policy == "pinned":
                self.start_warmup_async()
        return self.status_payload()

    def set_vram_policy(self, policy: str) -> dict:
        if policy not in VRAM_IDLE_SECONDS:
            return {"ok": False, "error": f"Unknown VRAM policy: {policy}"}
        self._vram_policy = policy
        self._ini.set("vtt", "vram_policy", policy)
        if policy == "pinned":
            self._cancel_idle_timer()
            self.start_warmup_async()
        elif policy == "after_paste":
            self.unload_vram()
        else:
            self._schedule_idle_timer()
        return self.status_payload()

    def set_language(self, lang: str) -> dict:
        self._language = (lang or "auto").strip().lower() or "auto"
        self._ini.set("vtt", "language", self._language)
        return self.status_payload()

    @staticmethod
    def _pick_free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    def start_warmup_async(self) -> None:
        with self._lock:
            if not self._model_path or self.is_warm or self._warming:
                return
            gen = self._generation
        threading.Thread(target=self._safe_warmup, args=(gen,), daemon=True).start()

    def _safe_warmup(self, gen: int) -> None:
        try:
            self._ensure_warm(gen)
        except Exception as exc:
            log.warning("Chrome Native Host background warmup error: %s", exc)

    def _ensure_warm(self, expected_gen: int) -> bool:
        with self._lock:
            if expected_gen != self._generation:
                return False
            if self.is_warm:
                return True
            if not self._model_path:
                raise RuntimeError("No local ASR model installed in Blaze ASR models/ folder.")
            engine = self._engine
            mpath = self._model_path
            self._warming = True

        try:
            self.unload_vram()
            if expected_gen != self._generation:
                return False

            if engine == "gguf":
                crisp_bin = "crispasr.exe" if IS_WINDOWS else "crispasr"
                crisp_exe = self._bin_dir / crisp_bin
                if not crisp_exe.is_file():
                    raise RuntimeError(f"Bundled crispasr binary not found: {crisp_exe}")
                port = self._pick_free_port()
                cmd = [
                    str(crisp_exe),
                    "--server",
                    "--host", "127.0.0.1",
                    "--port", str(port),
                    "-m", mpath,
                    "--cache-dir", str(self._crispasr_cache_dir),
                ]
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    **self._popen_kwargs_fn(),
                )
                _bind_kill_on_close_job(proc)

                ready = False
                deadline = time.monotonic() + 25.0
                while time.monotonic() < deadline:
                    if expected_gen != self._generation:
                        proc.terminate()
                        return False
                    if proc.poll() is not None:
                        err = proc.stderr.read()[-500:] if proc.stderr else ""
                        raise RuntimeError(f"crispasr exited early (code {proc.returncode}): {err}")
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.35) as r:
                            if r.status == 200:
                                ready = True
                                break
                    except Exception:
                        time.sleep(0.08)

                if not ready:
                    proc.terminate()
                    raise RuntimeError("Timed out waiting for local CrispASR warm server.")

                if proc.stderr is not None:
                    threading.Thread(target=lambda s=proc.stderr: [None for _ in s], daemon=True).start()

                with self._lock:
                    if expected_gen != self._generation:
                        proc.terminate()
                        return False
                    self._server_proc = proc
                    self._server_port = port
                    self._loaded_key = (engine, mpath)
            else:
                from faster_whisper import WhisperModel

                wmodel = WhisperModel(mpath, device="cpu", compute_type="int8")
                with self._lock:
                    if expected_gen != self._generation:
                        del wmodel
                        return False
                    self._whisper_model = wmodel
                    self._loaded_key = (engine, mpath)

            self._schedule_idle_timer()
            return True
        finally:
            with self._lock:
                self._warming = False

    def transcribe_wav_bytes(self, wav_bytes: bytes, lang: str | None = None) -> dict:
        if len(wav_bytes) < 100:
            return {"ok": True, "text": "", "latency_ms": 0, "vram_warm": self.is_warm}

        self._cancel_idle_timer()
        gen = self._generation
        use_lang = (lang or self._language or "auto").strip().lower()

        wait_until = time.monotonic() + 26.0
        while self._warming and time.monotonic() < wait_until:
            time.sleep(0.05)

        if not self.is_warm:
            if not self._ensure_warm(gen):
                return {"ok": False, "error": "Model warmup cancelled."}

        t0 = time.monotonic()
        with self._lock:
            engine = self._engine
            port = self._server_port
            mpath = self._model_path
            wmodel = self._whisper_model

        used_shared = False
        if engine == "gguf":
            if port <= 0:
                shared_port = self._probe_shared_gguf_port(mpath)
                if shared_port > 0:
                    port = shared_port
                    used_shared = True
                else:
                    if not self._ensure_warm(gen):
                        return {"ok": False, "error": "Model warmup cancelled."}
                    with self._lock:
                        port = self._server_port
            try:
                text = self._infer_gguf_http(port, wav_bytes, use_lang)
            except Exception:
                if not used_shared:
                    raise
                # Shared widget server exited mid-request — fall back seamlessly to headless server
                used_shared = False
                if not self._ensure_warm(gen):
                    return {"ok": False, "error": "Model warmup cancelled."}
                with self._lock:
                    port = self._server_port
                text = self._infer_gguf_http(port, wav_bytes, use_lang)
        else:
            if wmodel is None:
                return {"ok": False, "error": "CPU Whisper model not loaded."}
            audio_f32 = self._wav_bytes_to_float32(wav_bytes)
            kw: dict = {"vad_filter": True}
            if use_lang and use_lang != "auto":
                kw["language"] = use_lang
            segs, _info = wmodel.transcribe(audio_f32, **kw)
            text = " ".join(s.text.strip() for s in segs if s.text and s.text.strip())

        clean = _clean_text(text)
        dt_ms = int(round((time.monotonic() - t0) * 1000.0))

        if not used_shared:
            if self._vram_policy == "after_paste":
                self.unload_vram()
            else:
                self._schedule_idle_timer()

        return {
            "ok": True,
            "text": clean,
            "latency_ms": dt_ms,
            "model": self._model_name,
            "model_short": self._model_short,
            "vram_warm": self.is_warm,
        }

    @staticmethod
    def _wav_bytes_to_float32(wav_bytes: bytes) -> np.ndarray:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(frames, dtype=np.int16)
            return pcm.astype(np.float32) / 32768.0

    @staticmethod
    def _infer_gguf_http(port: int, wav_bytes: bytes, lang: str) -> str:
        boundary = f"----BlazeChrome{int(time.time() * 1000)}"
        parts: list[bytes] = [
            (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file"; filename="dictation.wav"\r\n'
                "Content-Type: audio/wav\r\n\r\n"
            ).encode("utf-8"),
            wav_bytes,
            (
                f"\r\n--{boundary}\r\n"
                'Content-Disposition: form-data; name="response_format"\r\n\r\njson\r\n'
            ).encode("utf-8"),
        ]
        if lang and lang != "auto":
            parts.append(
                (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="language"\r\n\r\n{lang}\r\n'
                ).encode("utf-8")
            )
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/inference",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            raw = resp.read().decode("utf-8", errors="replace")

        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return raw.strip()

        if isinstance(payload, dict):
            segs = payload.get("segments")
            if isinstance(segs, list) and segs:
                pieces = [
                    str(s.get("text", "")).strip()
                    for s in segs
                    if isinstance(s, dict) and str(s.get("text", "")).strip()
                ]
                if pieces:
                    return " ".join(pieces)
            if isinstance(payload.get("text"), str):
                return payload["text"].strip()
        return ""


# ═══════════════════════════════════════════════════════════════════════════
# 4.  CHROME NATIVE MESSAGING STDIO FRAMING LOOP
# ═══════════════════════════════════════════════════════════════════════════

def _read_native_message(stdin_buf) -> dict | None:
    raw_len = stdin_buf.read(4)
    if not raw_len or len(raw_len) < 4:
        return None
    msg_len = struct.unpack("<I", raw_len)[0]
    if msg_len == 0 or msg_len > 64 * 1024 * 1024:
        return None
    body = stdin_buf.read(msg_len)
    if not body or len(body) < msg_len:
        return None
    return json.loads(body.decode("utf-8"))


def _write_native_message(stdout_buf, payload: dict) -> None:
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    stdout_buf.write(struct.pack("<I", len(encoded)))
    stdout_buf.write(encoded)
    stdout_buf.flush()


def run_native_messaging_host(
    runtime_root: Path,
    bin_dir: Path,
    models_faster_dir: Path,
    models_gguf_dir: Path,
    crispasr_cache_dir: Path,
    scan_models_fn: Callable[[str], list[str]],
    validate_model_fn: Callable[[str, str], tuple[bool, str]],
    detect_gpu_fn: Callable[[], tuple[str, str, str]],
    popen_kwargs_fn: Callable[[], dict],
) -> int:
    """Run the Chrome Native Messaging stdio event loop until Chrome disconnects."""
    if IS_WINDOWS:
        try:
            import msvcrt

            msvcrt.setmode(sys.stdin.fileno(), os.O_BINARY)
            msvcrt.setmode(sys.stdout.fileno(), os.O_BINARY)
        except Exception as exc:
            log.debug("msvcrt binary mode note: %s", exc)

    stdin_buf = sys.stdin.buffer
    stdout_buf = sys.stdout.buffer
    write_lock = threading.Lock()

    backend = HeadlessNativeBackend(
        runtime_root=runtime_root,
        bin_dir=bin_dir,
        models_faster_dir=models_faster_dir,
        models_gguf_dir=models_gguf_dir,
        crispasr_cache_dir=crispasr_cache_dir,
        scan_models_fn=scan_models_fn,
        validate_model_fn=validate_model_fn,
        detect_gpu_fn=detect_gpu_fn,
        popen_kwargs_fn=popen_kwargs_fn,
    )

    def _send(msg: dict) -> None:
        with write_lock:
            _write_native_message(stdout_buf, msg)

    log.info("Chrome Native Messaging host started (pid=%d).", os.getpid())
    try:
        while True:
            req = _read_native_message(stdin_buf)
            if req is None:
                break
            req_id = req.get("id")
            action = str(req.get("action") or "").strip().lower()
            try:
                if action == "ping":
                    res = backend.status_payload()
                elif action == "warmup":
                    backend.start_warmup_async()
                    res = {"ok": True, "warming": True, "vram_warm": backend.is_warm}
                elif action == "transcribe":
                    wav_b64 = str(req.get("wav_base64") or "")
                    wav_bytes = base64.b64decode(wav_b64) if wav_b64 else b""
                    lang = req.get("language")
                    res = backend.transcribe_wav_bytes(wav_bytes, lang=lang)
                elif action == "set_model":
                    res = backend.set_model(str(req.get("engine") or ""), str(req.get("model") or ""))
                elif action == "set_vram_policy":
                    res = backend.set_vram_policy(str(req.get("policy") or ""))
                elif action == "set_language":
                    res = backend.set_language(str(req.get("language") or "auto"))
                elif action == "free_vram":
                    backend.unload_vram()
                    res = backend.status_payload()
                else:
                    res = {"ok": False, "error": f"Unknown action: {action}"}
            except Exception as exc:
                log.exception("Native host action '%s' failed", action)
                res = {"ok": False, "error": str(exc)}

            if req_id is not None:
                res["id"] = req_id
            _send(res)
    finally:
        backend.unload_vram()
        log.info("Chrome Native Messaging host disconnected — VRAM cleared.")
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# 5.  1-CLICK BROWSER NATIVE HOST REGISTRAR (CHROME, EDGE, BRAVE)
# ═══════════════════════════════════════════════════════════════════════════

_EXT_ID_RE = re.compile(r"^[a-p]{32}$")


def register_chrome_native_host(
    runtime_root: Path,
    extension_ids: list[str] | None = None,
) -> tuple[Path, list[str]]:
    """Generate native host wrapper + manifest JSON and register for Chrome/Edge/Brave (user-scope).

    Defaults to the official Chrome Web Store Extension ID when `extension_ids` is empty/None.
    Returns (manifest_path, list_of_registered_browsers).
    """
    source_ids = list(extension_ids) if extension_ids else []
    if OFFICIAL_CHROME_EXT_ID not in source_ids:
        source_ids.insert(0, OFFICIAL_CHROME_EXT_ID)

    cleaned_ids: list[str] = []
    for raw_id in source_ids:
        eid = raw_id.strip().lower()
        # Allow pasting a full chrome-extension://<id>/ URL
        m = re.search(r"([a-p]{32})", eid)
        if m:
            eid = m.group(1)
        if not _EXT_ID_RE.match(eid):
            raise ValueError(
                f"Invalid Chrome Extension ID: '{raw_id}'.\n"
                "Chrome Extension IDs are 32 lowercase letters (a-p), e.g. 'abcdefghijklmnopabcdefghijklmnop'."
            )
        if eid not in cleaned_ids:
            cleaned_ids.append(eid)

    if not cleaned_ids:
        raise ValueError("At least one Chrome Extension ID is required.")

    ext_dir = runtime_root / "extension"
    ext_dir.mkdir(parents=True, exist_ok=True)

    # Always authorize both the official Chrome Web Store ID and the local unpacked extension/ folder ID
    for auto_id in (OFFICIAL_CHROME_EXT_ID, compute_unpacked_extension_id(ext_dir)):
        if _EXT_ID_RE.match(auto_id) and auto_id not in cleaned_ids:
            cleaned_ids.append(auto_id)

    # Preserve any previously registered IDs so dev unpacked + Chrome Web Store IDs both work
    manifest_path = ext_dir / f"{NATIVE_HOST_NAME}.json"
    existing_origins: list[str] = []
    if manifest_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing_origins = [
                str(o) for o in old.get("allowed_origins", []) if isinstance(o, str)
            ]
        except Exception:
            pass

    allowed_origins = list(existing_origins)
    for eid in cleaned_ids:
        origin = f"chrome-extension://{eid}/"
        if origin not in allowed_origins:
            allowed_origins.append(origin)

    if IS_WINDOWS:
        wrapper_path = runtime_root / "chrome_native_host.bat"
        if getattr(sys, "frozen", False):
            exe_cmd = f'"{Path(sys.executable).resolve()}" --native-host %*'
        else:
            py_exe = runtime_root / "venv" / "Scripts" / "python.exe"
            if not py_exe.is_file():
                py_exe = Path(sys.executable).resolve()
            app_py = runtime_root / "app.py"
            exe_cmd = f'"{py_exe}" "{app_py}" --native-host %*'
        wrapper_path.write_text(f"@echo off\r\n{exe_cmd}\r\n", encoding="ascii")
        host_exec_path = str(wrapper_path.resolve())
    else:
        wrapper_path = runtime_root / "chrome_native_host.sh"
        if getattr(sys, "frozen", False):
            exe_cmd = f'exec "{Path(sys.executable).resolve()}" --native-host "$@"'
        else:
            py_exe = runtime_root / "venv" / "bin" / "python"
            if not py_exe.is_file():
                py_exe = Path(sys.executable).resolve()
            app_py = runtime_root / "app.py"
            exe_cmd = f'exec "{py_exe}" "{app_py}" --native-host "$@"'
        wrapper_path.write_text(f"#!/usr/bin/env bash\n{exe_cmd}\n", encoding="utf-8")
        try:
            wrapper_path.chmod(0o755)
        except OSError:
            pass
        host_exec_path = str(wrapper_path.resolve())

    manifest = {
        "name": NATIVE_HOST_NAME,
        "description": "Blaze ASR — Local GPU/CPU Voice-to-Text Native Messaging Host",
        "path": host_exec_path,
        "type": "stdio",
        "allowed_origins": allowed_origins,
    }
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8")

    registered: list[str] = []
    if IS_WINDOWS:
        import winreg

        reg_targets = [
            ("Google Chrome", rf"Software\Google\Chrome\NativeMessagingHosts\{NATIVE_HOST_NAME}"),
            ("Microsoft Edge", rf"Software\Microsoft\Edge\NativeMessagingHosts\{NATIVE_HOST_NAME}"),
            ("Brave Browser", rf"Software\BraveSoftware\Brave-Browser\NativeMessagingHosts\{NATIVE_HOST_NAME}"),
        ]
        for label, subkey in reg_targets:
            try:
                with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, subkey, 0, winreg.KEY_SET_VALUE) as k:
                    winreg.SetValueEx(k, "", 0, winreg.REG_SZ, str(manifest_path.resolve()))
                registered.append(label)
            except OSError as exc:
                log.debug("Registry write skipped for %s: %s", label, exc)
    elif IS_MACOS:
        home = Path.home()
        mac_targets = [
            ("Google Chrome", home / "Library/Application Support/Google/Chrome/NativeMessagingHosts"),
            ("Microsoft Edge", home / "Library/Application Support/Microsoft Edge/NativeMessagingHosts"),
            ("Brave Browser", home / "Library/Application Support/BraveSoftware/Brave-Browser/NativeMessagingHosts"),
        ]
        for label, d in mac_targets:
            if d.parent.is_dir():
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{NATIVE_HOST_NAME}.json").write_text(manifest_text, encoding="utf-8")
                registered.append(label)
    else:
        home = Path.home()
        lin_targets = [
            ("Google Chrome", home / ".config/google-chrome/NativeMessagingHosts"),
            ("Chromium", home / ".config/chromium/NativeMessagingHosts"),
            ("Brave Browser", home / ".config/BraveSoftware/Brave-Browser/NativeMessagingHosts"),
        ]
        for label, d in lin_targets:
            if d.parent.is_dir() or label == "Google Chrome":
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{NATIVE_HOST_NAME}.json").write_text(manifest_text, encoding="utf-8")
                registered.append(label)

    return manifest_path, registered
