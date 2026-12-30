#!/usr/bin/env python3
"""
Blaze ASR — Local Voice-to-Text (OS-Wide Record/Pause Floating Sidecar & Warm-VRAM Engine).

Features:
    • Non-focus-stealing single-row floating sidecar (Win32 WS_EX_NOACTIVATE + MA_NOACTIVATE) so
      clicking Record / Pause / Paste never removes the flashing cursor from Chrome, Kilo Code,
      VS Code, Jarvis, or terminals.
    • Record / Pause workflow: click `🔴 Record` to speak, click `⏸ Pause` to pause & transcribe
      into the held buffer (click `🔴 Record` again anytime to append more sentences).
    • Instant Hover Sentence Bubble: hovering anywhere over the sidecar immediately displays the
      held sentence without stealing focus.
    • Crash-proof C++ pull-mode microphone capture (`QAudioSource.start()` native ring buffer) +
      native 64-bit Win32 `CF_UNICODETEXT` plain-text clipboard-swap paste.
    • Configurable VRAM policy (Default: Auto-Clear Idle VRAM with parallel wake-while-speaking) &
      live model switcher on both the Floating Sidecar and System Tray.
"""

from __future__ import annotations

import atexit
from collections import deque
import ctypes
from ctypes import wintypes
import gc
import io
import json
import logging
import os
import platform
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Callable

import numpy as np

from PySide6.QtCore import (
    QIODevice,
    QObject,
    QPoint,
    QRect,
    QSettings,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QCursor,
    QFont,
    QIcon,
    QKeySequence,
    QMouseEvent,
)
from PySide6.QtMultimedia import (
    QAudioDevice,
    QAudioFormat,
    QAudioSource,
    QMediaDevices,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

log = logging.getLogger("blaze_asr")

IS_WINDOWS = platform.system() == "Windows"
IS_MACOS = platform.system() == "Darwin"

# VRAM Policy identifiers persisted in settings.ini [vtt] vram_policy
VRAM_POLICIES: list[tuple[str, str, int | None]] = [
    ("idle_5m", "Auto-Clear Idle VRAM (5 min — Default)", 300),
    ("idle_15m", "Auto-Clear Idle VRAM (15 min)", 900),
    ("after_paste", "Clear VRAM Immediately After Paste (0 MB Idle)", 0),
    ("pinned", "Keep Model Pinned in VRAM (Until Closed)", None),
]
DEFAULT_VRAM_POLICY = "idle_5m"


# ═══════════════════════════════════════════════════════════════════════════
# 1.  WIN32 NON-ACTIVATING FOCUS, 64-BIT CLIPBOARD & PLAIN-TEXT PASTE
# ═══════════════════════════════════════════════════════════════════════════

if IS_WINDOWS:
    _ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", _ULONG_PTR),
        ]

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", _ULONG_PTR),
        ]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", _MOUSEINPUT),
            ("ki", _KEYBDINPUT),
            ("hi", _HARDWAREINPUT),
        ]

    class _INPUT(ctypes.Structure):
        _fields_ = [
            ("type", wintypes.DWORD),
            ("union", _INPUT_UNION),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", _ULONG_PTR),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _user32 = ctypes.windll.user32
    _kernel32 = ctypes.windll.kernel32

    _GWL_EXSTYLE = -20
    _WS_EX_TRANSPARENT = 0x00000020
    _WS_EX_TOOLWINDOW = 0x00000080
    _WS_EX_NOACTIVATE = 0x08000000
    _WM_MOUSEACTIVATE = 0x0021
    _MA_NOACTIVATE = 3
    _WM_HOTKEY = 0x0312
    _MOD_ALT = 0x0001
    _MOD_CONTROL = 0x0002
    _MOD_SHIFT = 0x0004
    _MOD_WIN = 0x0008
    _MOD_NOREPEAT = 0x4000
    _LIVE_HOTKEY_ID = 0xB1A2

    _INPUT_KEYBOARD = 1
    _KEYEVENTF_KEYUP = 0x0002
    _VK_SHIFT = 0x10
    _VK_CONTROL = 0x11
    _VK_MENU = 0x12
    _VK_RETURN = 0x0D
    _VK_INSERT = 0x2D
    _VK_V = 0x56

    _SWP_NOSIZE = 0x0001
    _SWP_NOMOVE = 0x0002
    _SWP_NOZORDER = 0x0004
    _SWP_NOACTIVATE = 0x0010
    _SWP_FRAMECHANGED = 0x0020

    _CF_UNICODETEXT = 13
    _GMEM_MOVEABLE = 0x0002

    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _JobObjectExtendedLimitInformation = 9

    _GetWindowLongPtrW = getattr(_user32, "GetWindowLongPtrW", _user32.GetWindowLongW)
    _SetWindowLongPtrW = getattr(_user32, "SetWindowLongPtrW", _user32.SetWindowLongW)
    _GetWindowLongPtrW.restype = ctypes.c_ssize_t
    _SetWindowLongPtrW.restype = ctypes.c_ssize_t

    _user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
    _user32.SendInput.restype = wintypes.UINT
    _user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    _user32.RegisterHotKey.restype = wintypes.BOOL
    _user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.UnregisterHotKey.restype = wintypes.BOOL

    # Explicit 64-bit pointer signatures for Win32 clipboard APIs
    _user32.OpenClipboard.argtypes = [wintypes.HWND]
    _user32.OpenClipboard.restype = wintypes.BOOL
    _user32.EmptyClipboard.argtypes = []
    _user32.EmptyClipboard.restype = wintypes.BOOL
    _user32.CloseClipboard.argtypes = []
    _user32.CloseClipboard.restype = wintypes.BOOL
    _user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
    _user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
    _user32.GetClipboardData.argtypes = [wintypes.UINT]
    _user32.GetClipboardData.restype = ctypes.c_void_p
    _user32.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]
    _user32.SetClipboardData.restype = ctypes.c_void_p

    _kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    _kernel32.GlobalAlloc.restype = ctypes.c_void_p
    _kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    _kernel32.GlobalLock.restype = ctypes.c_void_p
    _kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    _kernel32.GlobalUnlock.restype = wintypes.BOOL
    _kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    _kernel32.GlobalFree.restype = ctypes.c_void_p


_WIN_JOB_HANDLE: int | None = None

_SPECIAL_VK_MAP: dict[str, int] = {
    "SPACE": 0x20,
    "TAB": 0x09,
    "RETURN": 0x0D,
    "ENTER": 0x0D,
    "ESC": 0x1B,
    "ESCAPE": 0x1B,
    "BACKSPACE": 0x08,
    "INS": 0x2D,
    "INSERT": 0x2D,
    "DEL": 0x2E,
    "DELETE": 0x2E,
    "HOME": 0x24,
    "END": 0x23,
    "PGUP": 0x21,
    "PAGEUP": 0x21,
    "PGDOWN": 0x22,
    "PAGEDOWN": 0x22,
    "UP": 0x26,
    "DOWN": 0x28,
    "LEFT": 0x25,
    "RIGHT": 0x27,
    "PAUSE": 0x13,
    "`": 0xC0,
    "QUOTELEFT": 0xC0,
    "-": 0xBD,
    "=": 0xBB,
    "[": 0xDB,
    "]": 0xDD,
    "\\": 0xDC,
    ";": 0xBA,
    "'": 0xDE,
    ",": 0xBC,
    ".": 0xBE,
    "/": 0xBF,
}


def parse_hotkey_to_win32(seq_str: str) -> tuple[int, int] | None:
    """Parse a Qt key sequence string (e.g. 'Ctrl+Shift+Space' or 'F9') into Win32 (mods, vk)."""
    raw = str(seq_str or "").strip()
    if not raw:
        return None
    # Take only first chord if a multi-chord sequence was entered
    chord = raw.split(",")[0].strip()
    parts = [p.strip() for p in chord.split("+") if p.strip()]
    if not parts:
        return None

    mods = 0
    key_tok = ""
    for tok in parts:
        up = tok.upper()
        if up in ("CTRL", "CONTROL"):
            mods |= 0x0002
        elif up == "ALT":
            mods |= 0x0001
        elif up == "SHIFT":
            mods |= 0x0004
        elif up in ("META", "WIN", "SUPER"):
            mods |= 0x0008
        else:
            key_tok = tok

    if not key_tok:
        return None

    up_key = key_tok.upper()
    vk: int | None = None
    is_fn_key = False
    if len(up_key) == 1 and ("A" <= up_key <= "Z" or "0" <= up_key <= "9"):
        vk = ord(up_key)
    elif up_key.startswith("F") and up_key[1:].isdigit():
        fnum = int(up_key[1:])
        if 1 <= fnum <= 24:
            vk = 0x70 + (fnum - 1)
            is_fn_key = True
    elif up_key in _SPECIAL_VK_MAP:
        vk = _SPECIAL_VK_MAP[up_key]

    if vk is None:
        return None
    # Require at least one modifier unless it's a Function key (F1–F24)
    if mods == 0 and not is_fn_key:
        return None
    return mods, vk


def bind_process_to_kill_on_close_job(proc: subprocess.Popen) -> None:
    """Attach child process to a Win32 Job Object so OS auto-kills it if Blaze exits/crashes."""
    global _WIN_JOB_HANDLE
    if not IS_WINDOWS or proc is None:
        return
    try:
        if _WIN_JOB_HANDLE is None:
            job = _kernel32.CreateJobObjectW(None, None)
            if not job:
                return
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = _kernel32.SetInformationJobObject(
                job,
                _JobObjectExtendedLimitInformation,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                _kernel32.CloseHandle(job)
                return
            _WIN_JOB_HANDLE = int(job)
        proc_handle = int(getattr(proc, "_handle", 0))
        if proc_handle:
            _kernel32.AssignProcessToJobObject(wintypes.HANDLE(_WIN_JOB_HANDLE), wintypes.HANDLE(proc_handle))
    except Exception as exc:
        log.debug("Win32 job object bind skipped: %s", exc)


def apply_win32_no_activate(hwnd: int, click_through: bool = False) -> None:
    """Apply WS_EX_NOACTIVATE (and optional WS_EX_TRANSPARENT) to a Qt window handle."""
    if not IS_WINDOWS or not hwnd:
        return
    try:
        h = wintypes.HWND(int(hwnd))
        cur = _GetWindowLongPtrW(h, _GWL_EXSTYLE)
        nxt = cur | _WS_EX_NOACTIVATE | _WS_EX_TOOLWINDOW
        if click_through:
            nxt |= _WS_EX_TRANSPARENT
        if nxt != cur:
            _SetWindowLongPtrW(h, _GWL_EXSTYLE, nxt)
            _user32.SetWindowPos(
                h,
                0,
                0,
                0,
                0,
                0,
                _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOZORDER | _SWP_NOACTIVATE | _SWP_FRAMECHANGED,
            )
    except Exception as exc:
        log.debug("apply_win32_no_activate failed: %s", exc)


def win32_get_clipboard_unicode() -> str | None:
    """Read CF_UNICODETEXT directly via Win32 API (immune to Qt inactive-window state)."""
    if not IS_WINDOWS:
        return QApplication.clipboard().text()
    if not _user32.IsClipboardFormatAvailable(_CF_UNICODETEXT):
        return None
    for _ in range(5):
        if _user32.OpenClipboard(None):
            try:
                h_data = _user32.GetClipboardData(_CF_UNICODETEXT)
                if not h_data:
                    return None
                ptr = _kernel32.GlobalLock(h_data)
                if not ptr:
                    return None
                try:
                    return ctypes.wstring_at(ptr)
                finally:
                    _kernel32.GlobalUnlock(h_data)
            finally:
                _user32.CloseClipboard()
        time.sleep(0.012)
    return None


def win32_set_clipboard_unicode(text: str) -> bool:
    """Write pure plain-text CF_UNICODETEXT to the Windows clipboard with lock-contention retries."""
    if not IS_WINDOWS:
        QApplication.clipboard().setText(text)
        return True
    encoded = text.encode("utf-16-le") + b"\x00\x00"
    for _ in range(6):
        if _user32.OpenClipboard(None):
            try:
                _user32.EmptyClipboard()
                h_mem = _kernel32.GlobalAlloc(_GMEM_MOVEABLE, len(encoded))
                if not h_mem:
                    return False
                ptr = _kernel32.GlobalLock(h_mem)
                if not ptr:
                    _kernel32.GlobalFree(h_mem)
                    return False
                ctypes.memmove(ptr, encoded, len(encoded))
                _kernel32.GlobalUnlock(h_mem)
                if not _user32.SetClipboardData(_CF_UNICODETEXT, h_mem):
                    _kernel32.GlobalFree(h_mem)
                    return False
                return True
            finally:
                _user32.CloseClipboard()
        time.sleep(0.012)
    return False


class ActiveWindowPasteHelper:
    """Tracks the user's active external window and injects plain UTF-8 text without focus loss."""

    _IGNORED_CLASSES = {
        "Shell_TrayWnd",
        "Shell_SecondaryTrayWnd",
        "Progman",
        "WorkerW",
        "NotifyIconOverflowWindow",
    }
    _SHIFT_INS_EXES = {"mintty.exe"}

    def __init__(self) -> None:
        self._own_pid = os.getpid()
        self.last_target_hwnd: int = 0
        self.last_target_exe: str = ""
        self.last_target_title: str = ""

    def poll_foreground(self) -> None:
        """Record the most recent non-Blaze foreground window handle."""
        if not IS_WINDOWS:
            return
        try:
            hwnd = int(_user32.GetForegroundWindow() or 0)
            if not hwnd or not _user32.IsWindowVisible(wintypes.HWND(hwnd)):
                return
            pid = wintypes.DWORD(0)
            _user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
            if pid.value == 0 or pid.value == self._own_pid:
                return
            cls_buf = ctypes.create_unicode_buffer(128)
            _user32.GetClassNameW(wintypes.HWND(hwnd), cls_buf, 128)
            if cls_buf.value in self._IGNORED_CLASSES:
                return

            self.last_target_hwnd = hwnd
            title_buf = ctypes.create_unicode_buffer(256)
            _user32.GetWindowTextW(wintypes.HWND(hwnd), title_buf, 256)
            self.last_target_title = title_buf.value.strip()
            self.last_target_exe = self._query_process_name(pid.value)
        except Exception:
            pass

    @staticmethod
    def _query_process_name(pid: int) -> str:
        if not IS_WINDOWS or not pid:
            return ""
        hproc = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, wintypes.DWORD(pid))
        if not hproc:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(512)
            sz = wintypes.DWORD(512)
            if _kernel32.QueryFullProcessImageNameW(wintypes.HANDLE(hproc), 0, buf, ctypes.byref(sz)):
                return Path(buf.value).name
        except Exception:
            pass
        finally:
            _kernel32.CloseHandle(wintypes.HANDLE(hproc))
        return ""

    def ensure_external_focus(self) -> bool:
        """If Blaze currently holds foreground focus, restore focus to the last active external app."""
        if not IS_WINDOWS:
            return True
        fg = int(_user32.GetForegroundWindow() or 0)
        pid = wintypes.DWORD(0)
        if fg:
            _user32.GetWindowThreadProcessId(wintypes.HWND(fg), ctypes.byref(pid))
            if pid.value and pid.value != self._own_pid:
                self.poll_foreground()
                return True

        target = self.last_target_hwnd
        if not target or not _user32.IsWindow(wintypes.HWND(target)):
            return False

        try:
            cur_tid = _kernel32.GetCurrentThreadId()
            tgt_tid = _user32.GetWindowThreadProcessId(wintypes.HWND(target), None)
            attached = False
            if cur_tid and tgt_tid and cur_tid != tgt_tid:
                attached = bool(_user32.AttachThreadInput(cur_tid, tgt_tid, True))
            try:
                _user32.SetForegroundWindow(wintypes.HWND(target))
                _user32.SetFocus(wintypes.HWND(target))
            finally:
                if attached:
                    _user32.AttachThreadInput(cur_tid, tgt_tid, False)
            time.sleep(0.035)
            new_fg = int(_user32.GetForegroundWindow() or 0)
            return new_fg == target
        except Exception as exc:
            log.debug("ensure_external_focus failed: %s", exc)
            return False

    def paste_plain_text(
        self,
        text: str,
        preserve_clipboard: bool = True,
        auto_enter: bool = False,
        add_trailing_space: bool = False,
    ) -> tuple[bool, str]:
        """Inject plain UTF-8 text into the currently focused cursor box across OS apps."""
        clean = text.strip()
        if not clean:
            return False, "Nothing to paste"
        if add_trailing_space:
            clean = f"{clean} "

        if IS_WINDOWS:
            prev_text = win32_get_clipboard_unicode() if preserve_clipboard else None
            if not win32_set_clipboard_unicode(clean):
                # Fallback to Qt clipboard if Win32 clipboard lock held externally
                QApplication.clipboard().setText(clean)

            focused_ok = self.ensure_external_focus()
            if not focused_ok and not self.last_target_hwnd:
                return False, "Copied — click target box & Ctrl+V"

            # Allow cross-process clipboard sequence number to settle before WM_PASTE
            time.sleep(0.030)

            use_shift_ins = self.last_target_exe.lower() in self._SHIFT_INS_EXES
            mod_vk = _VK_SHIFT if use_shift_ins else _VK_CONTROL
            key_vk = _VK_INSERT if use_shift_ins else _VK_V

            seq = self._build_chord_inputs(mod_vk, key_vk, release_modifiers=True)
            sent = _user32.SendInput(len(seq), (_INPUT * len(seq))(*seq), ctypes.sizeof(_INPUT))
            if sent == 0:
                return False, "Copied (Admin app — press Ctrl+V)"

            if auto_enter:
                time.sleep(0.035)
                enter_seq = [
                    self._make_key_input(_VK_RETURN, False),
                    self._make_key_input(_VK_RETURN, True),
                ]
                _user32.SendInput(2, (_INPUT * 2)(*enter_seq), ctypes.sizeof(_INPUT))

            if preserve_clipboard and prev_text is not None:
                def _restore_win_cb() -> None:
                    try:
                        if win32_get_clipboard_unicode() == clean:
                            win32_set_clipboard_unicode(prev_text)
                    except Exception:
                        pass

                QTimer.singleShot(260, _restore_win_cb)

            target_lbl = self.last_target_exe or "active window"
            return True, f"✓ Pasted → {target_lbl}"

        cb = QApplication.clipboard()
        prev_qt = cb.text() if preserve_clipboard else None
        cb.setText(clean)
        QApplication.processEvents()

        if IS_MACOS:
            try:
                subprocess.run(
                    ["osascript", "-e", 'tell application "System Events" to keystroke "v" using command down'],
                    check=True,
                    timeout=2.0,
                )
                if auto_enter:
                    subprocess.run(
                        ["osascript", "-e", 'tell application "System Events" to key code 36'],
                        check=False,
                        timeout=2.0,
                    )
                if preserve_clipboard and prev_qt is not None:
                    QTimer.singleShot(260, lambda: cb.setText(prev_qt) if cb.text() == clean else None)
                return True, "✓ Pasted"
            except Exception:
                return False, "Copied — press Cmd+V"

        pasted_linux = False
        if shutil.which("xdotool") and os.environ.get("DISPLAY"):
            res = subprocess.run(["xdotool", "key", "--clearmodifiers", "ctrl+v"], check=False, timeout=2.0)
            pasted_linux = res.returncode == 0
            if pasted_linux and auto_enter:
                subprocess.run(["xdotool", "key", "Return"], check=False, timeout=2.0)
        elif shutil.which("wtype") and os.environ.get("WAYLAND_DISPLAY"):
            res = subprocess.run(["wtype", "-M", "ctrl", "-k", "v", "-m", "ctrl"], check=False, timeout=2.0)
            pasted_linux = res.returncode == 0
            if pasted_linux and auto_enter:
                subprocess.run(["wtype", "-k", "Return"], check=False, timeout=2.0)

        if pasted_linux:
            if preserve_clipboard and prev_qt is not None:
                QTimer.singleShot(260, lambda: cb.setText(prev_qt) if cb.text() == clean else None)
            return True, "✓ Pasted"
        return False, "Copied — press Ctrl+V"

    @staticmethod
    def _make_key_input(vk: int, key_up: bool) -> "_INPUT":
        inp = _INPUT()
        inp.type = _INPUT_KEYBOARD
        inp.union.ki.wVk = vk
        inp.union.ki.wScan = _user32.MapVirtualKeyW(vk, 0) & 0xFF
        inp.union.ki.dwFlags = _KEYEVENTF_KEYUP if key_up else 0
        inp.union.ki.time = 0
        inp.union.ki.dwExtraInfo = 0
        return inp

    @classmethod
    def _build_chord_inputs(cls, mod_vk: int, key_vk: int, release_modifiers: bool = True) -> list["_INPUT"]:
        seq: list[_INPUT] = []
        if release_modifiers:
            for extra_mod in (_VK_MENU, _VK_SHIFT if mod_vk != _VK_SHIFT else _VK_CONTROL):
                if _user32.GetAsyncKeyState(extra_mod) & 0x8000:
                    seq.append(cls._make_key_input(extra_mod, True))
        seq.append(cls._make_key_input(mod_vk, False))
        seq.append(cls._make_key_input(key_vk, False))
        seq.append(cls._make_key_input(key_vk, True))
        seq.append(cls._make_key_input(mod_vk, True))
        return seq


# ═══════════════════════════════════════════════════════════════════════════
# 2.  CRASH-PROOF PULL-MODE RAM MICROPHONE CAPTURE (16 kHz Mono PCM)
# ═══════════════════════════════════════════════════════════════════════════

class MicRecorder(QObject):
    """Captures microphone audio via Qt6 native C++ pull-mode ring buffer (zero Python QIODevice crash)."""

    sig_level = Signal(float)
    sig_error = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._source: QAudioSource | None = None
        self._source_dev_desc: str = ""
        self._io_dev: QIODevice | None = None
        self._active_format: QAudioFormat | None = None
        self._chunks: list[bytes] = []
        self._recording = False
        self._t0 = 0.0
        self._last_level_emit = 0.0
        self._last_rms = 0.0

    @property
    def is_recording(self) -> bool:
        return self._recording

    def elapsed_sec(self) -> float:
        return (time.monotonic() - self._t0) if self._recording else 0.0

    @staticmethod
    def list_input_devices() -> list[QAudioDevice]:
        try:
            return list(QMediaDevices.audioInputs())
        except Exception:
            return []

    @staticmethod
    def resolve_device(preferred_desc: str = "") -> QAudioDevice | None:
        try:
            inputs = list(QMediaDevices.audioInputs())
            if preferred_desc:
                for d in inputs:
                    if d.description() == preferred_desc:
                        return d
            default_dev = QMediaDevices.defaultAudioInput()
            if not default_dev.isNull():
                return default_dev
            return inputs[0] if inputs else None
        except Exception:
            return None

    def start(self, preferred_device_desc: str = "") -> bool:
        if self._recording:
            return True
        dev = self.resolve_device(preferred_device_desc)
        if dev is None or dev.isNull():
            self.sig_error.emit(
                "No microphone detected.\n\nConnect a microphone and check OS Microphone Privacy permissions."
            )
            return False

        target_fmt = QAudioFormat()
        target_fmt.setSampleRate(16000)
        target_fmt.setChannelCount(1)
        target_fmt.setSampleFormat(QAudioFormat.Int16)

        use_fmt = target_fmt if dev.isFormatSupported(target_fmt) else dev.preferredFormat()
        if use_fmt.sampleRate() <= 0 or use_fmt.channelCount() <= 0:
            use_fmt = target_fmt

        try:
            # Reuse QAudioSource when device hasn't changed for rock-solid WASAPI Record/Pause cycles
            if self._source is None or self._source_dev_desc != dev.description():
                if self._source is not None:
                    old_src = self._source
                    self._source = None
                    old_src.stop()
                    old_src.deleteLater()
                self._source = QAudioSource(dev, use_fmt, self)
                self._source.setBufferSize(16000 * 4)
                self._source_dev_desc = dev.description()
                self._active_format = use_fmt

            self._chunks.clear()
            io_dev = self._source.start()
            if io_dev is None:
                raise RuntimeError("Audio driver returned null stream handle.")
            self._io_dev = io_dev
            self._io_dev.readyRead.connect(self._drain_ready_bytes)
            self._t0 = time.monotonic()
            self._recording = True
            log.info(
                "VTT mic recording started: device='%s', rate=%d, ch=%d, fmt=%s",
                dev.description(),
                use_fmt.sampleRate(),
                use_fmt.channelCount(),
                use_fmt.sampleFormat(),
            )
            return True
        except Exception as exc:
            log.exception("Failed starting QAudioSource")
            self._recording = False
            self._io_dev = None
            self.sig_error.emit(f"Could not access microphone:\n{exc}")
            return False

    def _drain_ready_bytes(self) -> None:
        io_dev = self._io_dev
        if io_dev is None:
            return
        try:
            raw = bytes(io_dev.readAll())
            if not raw:
                return
            self._chunks.append(raw)
            now = time.monotonic()
            if now - self._last_level_emit >= 0.055 and self._active_format is not None:
                self._last_level_emit = now
                lvl = self._compute_rms(raw, self._active_format)
                self._last_rms = lvl
                self.sig_level.emit(lvl)
        except Exception as exc:
            log.debug("Audio drain warning: %s", exc)

    def take_chunk_and_continue(self) -> np.ndarray:
        """Slice buffered audio into 16 kHz mono PCM_16 without stopping the active mic stream."""
        if not self._recording or self._active_format is None:
            return np.zeros(0, dtype=np.int16)
        self._drain_ready_bytes()
        if not self._chunks:
            return np.zeros(0, dtype=np.int16)
        raw = b"".join(self._chunks)
        self._chunks.clear()
        return self._convert_to_16k_mono_int16(raw, self._active_format)

    def trim_preroll(self, keep_sec: float = 0.35) -> None:
        """Keep only the most recent ~keep_sec of buffered audio so Live mode never sends leading dead air."""
        if not self._recording or self._active_format is None or not self._chunks:
            return
        self._drain_ready_bytes()
        fmt = self._active_format
        sfmt = fmt.sampleFormat()
        bps = 2
        if sfmt in (QAudioFormat.Float, QAudioFormat.Int32):
            bps = 4
        elif sfmt == QAudioFormat.UInt8:
            bps = 1
        bytes_per_sec = max(1, int(fmt.sampleRate()) * max(1, int(fmt.channelCount())) * bps)
        max_bytes = max(bps * 160, int(bytes_per_sec * max(0.05, keep_sec)))
        total = sum(len(c) for c in self._chunks)
        if total <= max_bytes:
            return
        kept: list[bytes] = []
        acc = 0
        for chunk in reversed(self._chunks):
            kept.append(chunk)
            acc += len(chunk)
            if acc >= max_bytes:
                break
        kept.reverse()
        self._chunks = kept

    def pause_and_flush(self) -> np.ndarray:
        """Pause microphone capture cleanly (no object destruction) and return 16 kHz mono PCM_16."""
        if not self._recording:
            return np.zeros(0, dtype=np.int16)
        self._recording = False
        fmt = self._active_format
        try:
            self._drain_ready_bytes()
            if self._io_dev is not None:
                try:
                    self._io_dev.readyRead.disconnect(self._drain_ready_bytes)
                except Exception:
                    pass
                self._io_dev = None
            if self._source is not None:
                self._source.stop()
        except Exception as exc:
            log.warning("Error pausing QAudioSource: %s", exc)

        raw = b"".join(self._chunks)
        self._chunks.clear()
        if not raw or fmt is None:
            return np.zeros(0, dtype=np.int16)
        return self._convert_to_16k_mono_int16(raw, fmt)

    # Alias for callers expecting stop()
    stop = pause_and_flush

    def release_hardware(self) -> None:
        if self._recording:
            self.pause_and_flush()
        if self._source is not None:
            src = self._source
            self._source = None
            self._source_dev_desc = ""
            try:
                src.stop()
            except Exception:
                pass
            src.deleteLater()

    @staticmethod
    def _compute_rms(raw: bytes, fmt: QAudioFormat) -> float:
        try:
            sfmt = fmt.sampleFormat()
            if sfmt == QAudioFormat.Int16 and len(raw) >= 2:
                arr = np.frombuffer(raw[: len(raw) - (len(raw) % 2)], dtype=np.int16).astype(np.float32) / 32768.0
            elif sfmt == QAudioFormat.Float and len(raw) >= 4:
                arr = np.frombuffer(raw[: len(raw) - (len(raw) % 4)], dtype=np.float32)
            elif sfmt == QAudioFormat.Int32 and len(raw) >= 4:
                arr = np.frombuffer(raw[: len(raw) - (len(raw) % 4)], dtype=np.int32).astype(np.float32) / 2147483648.0
            elif sfmt == QAudioFormat.UInt8:
                arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                return 0.0
            if arr.size == 0:
                return 0.0
            rms = float(np.sqrt(np.mean(np.square(arr))))
            return min(1.0, max(0.0, rms * 5.5))
        except Exception:
            return 0.0

    @staticmethod
    def _convert_to_16k_mono_int16(raw: bytes, fmt: QAudioFormat) -> np.ndarray:
        sfmt = fmt.sampleFormat()
        rate = max(int(fmt.sampleRate()), 1)
        channels = max(int(fmt.channelCount()), 1)

        if sfmt == QAudioFormat.Int16 and rate == 16000 and channels == 1:
            trim = len(raw) - (len(raw) % 2)
            return np.frombuffer(raw[:trim], dtype=np.int16).copy()

        if sfmt == QAudioFormat.Int16:
            trim = len(raw) - (len(raw) % 2)
            samples = np.frombuffer(raw[:trim], dtype=np.int16).astype(np.float32) / 32768.0
        elif sfmt == QAudioFormat.Float:
            trim = len(raw) - (len(raw) % 4)
            samples = np.frombuffer(raw[:trim], dtype=np.float32).copy()
        elif sfmt == QAudioFormat.Int32:
            trim = len(raw) - (len(raw) % 4)
            samples = np.frombuffer(raw[:trim], dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sfmt == QAudioFormat.UInt8:
            samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            return np.zeros(0, dtype=np.int16)

        if channels > 1:
            usable = (len(samples) // channels) * channels
            if usable == 0:
                return np.zeros(0, dtype=np.int16)
            samples = samples[:usable].reshape(-1, channels).mean(axis=1)

        if samples.size == 0:
            return np.zeros(0, dtype=np.int16)

        if rate != 16000:
            out_len = max(1, int(round(len(samples) * (16000.0 / float(rate)))))
            x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
            samples = np.interp(x_new, x_old, samples).astype(np.float32)

        clipped = np.clip(samples * 32767.0, -32768.0, 32767.0)
        return clipped.astype(np.int16)


def pcm16_to_wav_bytes(pcm_int16: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Serialize 16-bit mono PCM numpy samples to an in-memory RIFF WAV byte buffer."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16.tobytes())
    return buf.getvalue()


# ═══════════════════════════════════════════════════════════════════════════
# 3.  WARM-VRAM VOICE-TO-TEXT INFERENCE ENGINE
# ═══════════════════════════════════════════════════════════════════════════

_CLEAN_SPECIAL_RE = re.compile(
    r"<\|[^|>]+?\|>|\(speaker\s+\d+\)|\[Speaker\s+\d+\]:?",
    re.IGNORECASE,
)


def clean_dictation_text(raw: str) -> str:
    """Strip ASR speaker/timestamp tokens and collapse whitespace into clean plain text."""
    cleaned = _CLEAN_SPECIAL_RE.sub(" ", raw or "")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


class WarmVTTEngine(QObject):
    """Thread-safe warm-VRAM manager for CrispASR `--server` (GGUF) and Faster-Whisper (CPU)."""

    sig_state_changed = Signal(str, str)  # (state_key: cold|warming|warm|transcribing|error, detail_text)
    sig_transcript_ready = Signal(str, float)  # (plain_text, latency_sec)
    sig_error = Signal(str)

    def __init__(
        self,
        bin_dir: Path,
        models_faster_dir: Path,
        models_gguf_dir: Path,
        crispasr_cache_dir: Path,
        popen_kwargs_fn: Callable[[], dict],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._bin_dir = bin_dir
        self._models_faster_dir = models_faster_dir
        self._models_gguf_dir = models_gguf_dir
        self._crispasr_cache_dir = crispasr_cache_dir
        self._popen_kwargs_fn = popen_kwargs_fn

        self._lock = threading.RLock()
        self._engine: str = "gguf"
        self._model_path: str = ""
        self._model_label: str = ""
        self._language: str = "auto"

        self._server_proc: subprocess.Popen | None = None
        self._server_port: int = 0
        self._loaded_key: tuple[str, str] | None = None
        self._whisper_model = None
        self._shared_server_file = self._crispasr_cache_dir.parent / "active_vtt_server.json"

        self._warming = False
        self._generation = 0

        atexit.register(self.unload_vram_sync)

    def _publish_shared_server(self, port: int, pid: int, model_path: str) -> None:
        try:
            self._shared_server_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "port": int(port),
                "pid": int(pid),
                "engine": "gguf",
                "model_path": str(Path(model_path).resolve()),
                "updated_at": time.time(),
            }
            self._shared_server_file.write_text(json.dumps(payload), encoding="utf-8")
        except Exception as exc:
            log.debug("Could not publish shared VTT server info: %s", exc)

    def _clear_shared_server(self, port: int = 0) -> None:
        try:
            if not self._shared_server_file.is_file():
                return
            if port > 0:
                try:
                    cur = json.loads(self._shared_server_file.read_text(encoding="utf-8"))
                    if int(cur.get("port", 0)) != int(port):
                        return
                except Exception:
                    pass
            self._shared_server_file.unlink(missing_ok=True)
        except Exception:
            pass

    @property
    def is_warm(self) -> bool:
        with self._lock:
            if self._loaded_key != (self._engine, self._model_path) or not self._model_path:
                return False
            if self._engine == "gguf":
                return self._server_proc is not None and self._server_proc.poll() is None and self._server_port > 0
            return self._whisper_model is not None

    @property
    def model_label(self) -> str:
        return self._model_label

    @property
    def engine_key(self) -> str:
        return self._engine

    @property
    def model_path(self) -> str:
        return self._model_path

    def set_language(self, lang: str) -> None:
        self._language = (lang or "auto").lower()

    def configure_model(self, engine: str, model_path: str, display_label: str, warm_now: bool = False) -> None:
        """Select active VTT model. Always unloads previous model first to prevent dual-VRAM spikes."""
        changed = False
        with self._lock:
            if (engine, model_path) != (self._engine, self._model_path):
                changed = True
                self._generation += 1
            self._engine = engine
            self._model_path = model_path
            self._model_label = display_label

        if changed:
            self._unload_async_then(warm_after=warm_now)
        elif warm_now and not self.is_warm:
            self.start_warmup_async()
        elif not self.is_warm:
            self.sig_state_changed.emit("cold", "Ready (0 VRAM)")

    def _unload_async_then(self, warm_after: bool = False) -> None:
        gen = self._generation

        def _worker() -> None:
            try:
                self.unload_vram_sync()
                if warm_after and gen == self._generation and self._model_path:
                    self._ensure_warm_blocking(gen)
                elif gen == self._generation:
                    self.sig_state_changed.emit("cold", "VRAM Cleared")
            except Exception as exc:
                log.warning("VTT model switch warmup failed: %s", exc)
                self.sig_state_changed.emit("error", "Load failed")

        threading.Thread(target=_worker, daemon=True).start()

    def unload_vram_async(self) -> None:
        with self._lock:
            self._generation += 1
        self._unload_async_then(warm_after=False)

    def unload_vram_sync(self) -> None:
        """Immediately terminate warm CrispASR server / free CTranslate2 weights from RAM & VRAM."""
        proc_to_kill: subprocess.Popen | None = None
        old_port = 0
        had_resources = False
        with self._lock:
            proc_to_kill = self._server_proc
            old_port = self._server_port
            self._server_proc = None
            self._server_port = 0
            if self._whisper_model is not None:
                self._whisper_model = None
                had_resources = True
            if proc_to_kill is not None:
                had_resources = True
            self._loaded_key = None

        if old_port > 0 or proc_to_kill is not None:
            self._clear_shared_server(old_port)

        if proc_to_kill is not None:
            try:
                if proc_to_kill.poll() is None:
                    proc_to_kill.terminate()
                    try:
                        proc_to_kill.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc_to_kill.kill()
                        proc_to_kill.wait(timeout=1.0)
            except Exception as exc:
                log.debug("CrispASR server teardown note: %s", exc)

        if had_resources:
            gc.collect()
            log.info("VTT warm model unloaded — VRAM/RAM cleared.")

    def start_warmup_async(self) -> None:
        """Begin warming the configured model in the background (e.g., while user is speaking)."""
        with self._lock:
            if not self._model_path or self.is_warm or self._warming:
                return
            gen = self._generation

        def _bg() -> None:
            try:
                self._ensure_warm_blocking(gen)
            except Exception as exc:
                log.warning("Background VTT warmup error: %s", exc)
                self.sig_state_changed.emit("error", "Model load failed")
                self.sig_error.emit(str(exc))

        threading.Thread(target=_bg, daemon=True).start()

    @staticmethod
    def _pick_free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    def _ensure_warm_blocking(self, expected_gen: int) -> bool:
        with self._lock:
            if expected_gen != self._generation:
                return False
            if self.is_warm:
                return True
            engine = self._engine
            mpath = self._model_path
            mlabel = self._model_label
            if not mpath:
                raise RuntimeError("No Voice-to-Text model selected. Download or select a model first.")
            self._warming = True

        self.sig_state_changed.emit("warming", f"Warming {mlabel}…")
        t0 = time.monotonic()
        try:
            self.unload_vram_sync()
            if expected_gen != self._generation:
                return False

            if engine == "gguf":
                crisp_bin = "crispasr.exe" if IS_WINDOWS else "crispasr"
                crisp_exe = self._bin_dir / crisp_bin
                if not crisp_exe.is_file():
                    raise RuntimeError(f"Bundled engine not found: {crisp_exe}")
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
                bind_process_to_kill_on_close_job(proc)

                ready = False
                deadline = time.monotonic() + 25.0
                while time.monotonic() < deadline:
                    if expected_gen != self._generation:
                        proc.terminate()
                        return False
                    if proc.poll() is not None:
                        err_out = ""
                        try:
                            if proc.stderr:
                                err_out = proc.stderr.read()[-600:]
                        except Exception:
                            pass
                        raise RuntimeError(f"CrispASR server exited early (code {proc.returncode}):\n{err_out}")
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.35) as resp:
                            if resp.status == 200:
                                ready = True
                                break
                    except Exception:
                        time.sleep(0.08)

                if not ready:
                    proc.terminate()
                    raise RuntimeError("Timed out waiting for CrispASR warm server (/health).")

                if proc.stderr is not None:
                    threading.Thread(
                        target=lambda s=proc.stderr: [None for _ in s],
                        daemon=True,
                    ).start()

                with self._lock:
                    if expected_gen != self._generation:
                        proc.terminate()
                        return False
                    self._server_proc = proc
                    self._server_port = port
                    self._loaded_key = (engine, mpath)
                self._publish_shared_server(port, proc.pid, mpath)
            else:
                from faster_whisper import WhisperModel

                wmodel = WhisperModel(mpath, device="cpu", compute_type="int8")
                with self._lock:
                    if expected_gen != self._generation:
                        del wmodel
                        return False
                    self._whisper_model = wmodel
                    self._loaded_key = (engine, mpath)

            log.info("VTT model '%s' (%s) warm in %.2fs", mlabel, engine, time.monotonic() - t0)
            self.sig_state_changed.emit("warm", "VRAM Warm")
            return True
        finally:
            with self._lock:
                self._warming = False

    def transcribe_pcm_async(self, pcm_int16: np.ndarray, unload_after: bool = False) -> None:
        """Transcribe 16 kHz mono int16 PCM samples on background thread using warm model."""
        gen = self._generation
        lang = self._language

        def _job() -> None:
            if pcm_int16.size < 1600:  # < 0.10 sec
                self.sig_transcript_ready.emit("", 0.0)
                if self.is_warm and not unload_after:
                    self.sig_state_changed.emit("warm", "VRAM Warm")
                else:
                    if unload_after:
                        self.unload_vram_sync()
                    self.sig_state_changed.emit("cold", "Ready (0 VRAM)")
                return

            try:
                wait_deadline = time.monotonic() + 26.0
                while self._warming and time.monotonic() < wait_deadline:
                    time.sleep(0.05)

                if not self.is_warm:
                    if not self._ensure_warm_blocking(gen):
                        return

                self.sig_state_changed.emit("transcribing", "Transcribing…")
                t0 = time.monotonic()

                with self._lock:
                    engine = self._engine
                    port = self._server_port
                    wmodel = self._whisper_model

                if engine == "gguf":
                    text = self._infer_gguf_http(port, pcm_int16, lang)
                else:
                    if wmodel is None:
                        raise RuntimeError("CPU Whisper model is not loaded.")
                    audio_f32 = pcm_int16.astype(np.float32) / 32768.0
                    kwargs: dict = {"vad_filter": True}
                    if lang and lang != "auto":
                        kwargs["language"] = lang
                    segments, _info = wmodel.transcribe(audio_f32, **kwargs)
                    text = " ".join(s.text.strip() for s in segments if s.text and s.text.strip())

                clean = clean_dictation_text(text)
                dt = time.monotonic() - t0
                log.info(
                    "VTT transcribed %.1fs audio in %.0f ms -> %r",
                    len(pcm_int16) / 16000.0,
                    dt * 1000.0,
                    clean[:120],
                )

                if unload_after:
                    self.unload_vram_sync()
                    self.sig_state_changed.emit("cold", "VRAM Cleared")
                else:
                    self.sig_state_changed.emit("warm", f"Ready ({int(dt * 1000)} ms)")

                self.sig_transcript_ready.emit(clean, dt)
            except Exception as exc:
                log.exception("VTT transcription failed")
                self.sig_state_changed.emit("error", "Transcribe error")
                self.sig_error.emit(f"Voice-to-Text transcription failed:\n{exc}")

        threading.Thread(target=_job, daemon=True).start()

    @staticmethod
    def _infer_gguf_http(port: int, pcm_int16: np.ndarray, lang: str) -> str:
        wav_bytes = pcm16_to_wav_bytes(pcm_int16, 16000)
        boundary = f"----BlazeVTT{int(time.time() * 1000)}"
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
            raw_reply = resp.read().decode("utf-8", errors="replace")

        try:
            payload = json.loads(raw_reply)
        except json.JSONDecodeError:
            return raw_reply.strip()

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
# 4.  MODEL DISCOVERY & LIGHTWEIGHT VTT RANKING
# ═══════════════════════════════════════════════════════════════════════════

def _estimate_model_bytes(path: Path) -> int:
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


def _short_model_badge(engine: str, raw_name: str) -> str:
    icon = "🔥" if engine == "gguf" else "🐢"
    base = Path(raw_name).name
    if base.lower().endswith(".gguf"):
        base = base[:-5]
    lower = base.lower()
    if "parakeet-redux" in lower:
        return f"⚡ Parakeet Redux"
    if "parakeet-tdt-0.6b-v2" in lower:
        return f"{icon} Parakeet 0.6B v2"
    if "parakeet-tdt-0.6b-v3" in lower:
        return f"{icon} Parakeet 0.6B v3"
    if "parakeet-tdt-1.1b" in lower:
        return f"{icon} Parakeet 1.1B"
    if lower.startswith("faster-whisper-"):
        suffix = base[len("faster-whisper-") :]
        return f"{icon} Whisper {suffix.capitalize()}"
    if len(base) > 20:
        base = base[:18] + "…"
    return f"{icon} {base}"


def discover_vtt_models(
    settings: QSettings,
    models_faster_dir: Path,
    models_gguf_dir: Path,
    scan_models_fn: Callable[[str], list[str]],
    validate_model_fn: Callable[[str, str], tuple[bool, str]],
    prefer_cuda: bool,
) -> list[dict]:
    """Return all installed local + BYOM models sorted lightweight-first for Voice-to-Text."""
    entries: list[dict] = []
    engine_order = ("gguf", "faster") if prefer_cuda else ("faster", "gguf")

    for eng in engine_order:
        base_dir = models_gguf_dir if eng == "gguf" else models_faster_dir
        names = list(scan_models_fn(eng))
        ext_list = settings.value(f"external_models_{eng}", [])
        if isinstance(ext_list, str):
            ext_list = [ext_list]
        elif ext_list is None:
            ext_list = []
        for ext in ext_list:
            if isinstance(ext, str) and validate_model_fn(eng, ext)[0] and ext not in names:
                names.append(ext)

        eng_items: list[dict] = []
        seen_paths: set[str] = set()
        for nm in names:
            cand = Path(nm)
            resolved = cand if cand.is_absolute() else (base_dir / nm)
            norm = os.path.normcase(str(resolved))
            if norm in seen_paths:
                continue
            ok, _reason = validate_model_fn(eng, nm)
            if not ok:
                continue
            seen_paths.add(norm)
            sz = _estimate_model_bytes(resolved)
            sz_mb = f"{sz / (1024 * 1024):.0f} MB" if sz < 1024**3 else f"{sz / (1024**3):.2f} GB"
            icon = "🔥" if eng == "gguf" else "🐢"
            eng_items.append({
                "engine": eng,
                "name": nm,
                "full_path": str(resolved),
                "short": _short_model_badge(eng, nm),
                "menu_label": f"{icon} {Path(nm).name}  ({sz_mb})",
                "size_bytes": sz,
            })
        eng_items.sort(key=lambda d: (d["size_bytes"], d["name"].lower()))
        entries.extend(eng_items)

    return entries


# ═══════════════════════════════════════════════════════════════════════════
# 5.  INSTANT HOVER SENTENCE POPUP & SINGLE-ROW RECORD/PAUSE FLOATING SIDECAR
# ═══════════════════════════════════════════════════════════════════════════

class _SentenceHoverPopup(QWidget):
    """Non-focus-stealing, click-through floating bubble displaying the held sentence on hover."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.Tool
            | Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 8)
        self._frame = QFrame(self)
        self._frame.setObjectName("hoverBubble")
        shadow = QGraphicsDropShadowEffect(self._frame)
        shadow.setBlurRadius(18)
        shadow.setOffset(0, 3)
        shadow.setColor(QColor(0, 0, 0, 120))
        self._frame.setGraphicsEffect(shadow)

        flay = QVBoxLayout(self._frame)
        flay.setContentsMargins(12, 8, 12, 8)
        flay.setSpacing(2)

        self._lbl = QLabel("")
        self._lbl.setWordWrap(True)
        self._lbl.setMaximumWidth(510)
        self._lbl.setFont(QFont("Segoe UI", 10))
        flay.addWidget(self._lbl)
        lay.addWidget(self._frame)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if IS_WINDOWS:
            apply_win32_no_activate(int(self.winId()), click_through=True)

    def apply_theme(self, mode: str) -> None:
        is_light = str(mode).lower() == "light"
        bg = "#ffffff" if is_light else "#161b22"
        fg = "#1f2328" if is_light else "#e6edf3"
        border = "#09846b" if is_light else "#00d4aa"
        self._frame.setStyleSheet(f"""
            QFrame#hoverBubble {{
                background-color: {bg};
                border: 1.5px solid {border};
                border-radius: 10px;
            }}
            QLabel {{
                color: {fg};
                background: transparent;
            }}
        """)

    def show_sentence_near(self, text: str, anchor_rect: QRect) -> None:
        clean = text.strip()
        if not clean:
            self.hide()
            return
        shown = clean if len(clean) <= 900 else ("…" + clean[-895:])
        self._lbl.setText(shown)
        self._lbl.adjustSize()
        self.adjustSize()

        screen = QApplication.screenAt(anchor_rect.center()) or QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)

        w = min(max(self.sizeHint().width(), 220), 540)
        self.setFixedWidth(w)
        self.adjustSize()
        h = self.sizeHint().height()

        x = anchor_rect.center().x() - (w // 2)
        x = max(avail.left() + 8, min(x, avail.right() - w - 8))
        y = anchor_rect.top() - h + 2
        if y < avail.top() + 8:
            y = anchor_rect.bottom() - 2

        self.move(x, y)
        if not self.isVisible():
            self.show()
        self.raise_()


class VoiceToTextWidget(QWidget):
    """Compact always-on-top single-row Record/Pause sidecar showing held sentence on hover."""

    sig_request_full_app = Signal()
    sig_request_download = Signal()
    sig_request_chrome_connect = Signal()
    sig_request_quit = Signal()

    def __init__(
        self,
        settings: QSettings,
        engine: WarmVTTEngine,
        recorder: MicRecorder,
        paster: ActiveWindowPasteHelper,
        refresh_models_cb: Callable[[], list[dict]],
        theme_toggle_cb: Callable[[str], None],
        icon_path: Path | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._engine = engine
        self._recorder = recorder
        self._paster = paster
        self._refresh_models_cb = refresh_models_cb
        self._theme_toggle_cb = theme_toggle_cb

        self.setWindowTitle("Blaze Voice-to-Text")
        if icon_path and icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))

        self.setWindowFlags(
            Qt.Tool
            | Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_AlwaysShowToolTips, True)

        self._drag_offset: QPoint | None = None
        self._held_text: str = ""
        self._last_pasted_text: str = ""
        self._pending_paste_after_pause: bool = False
        self._live_session_active: bool = False
        self._live_stopping: bool = False
        self._live_infer_busy: bool = False
        self._live_speech_seen: bool = False
        self._live_last_voice_ts: float = 0.0
        self._live_chunk_start_ts: float = 0.0
        self._live_queue: deque[np.ndarray] = deque()
        self._registered_live_hotkey: str = ""
        self._peek_until: float = 0.0
        self._models_cache: list[dict] = []
        self._state_key = "cold"
        self._theme = "light" if str(self._settings.value("ui/theme", "dark")).lower() == "light" else "dark"

        self._hover_popup = _SentenceHoverPopup()

        self._idle_timer = QTimer(self)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.timeout.connect(self._on_idle_vram_timeout)

        # UI tick: foreground window tracker + recording clock + instant hover sentence check
        self._ui_tick = QTimer(self)
        self._ui_tick.setInterval(90)
        self._ui_tick.timeout.connect(self._on_ui_tick)
        self._ui_tick.start()

        self._build_ui()
        self.apply_theme(self._theme)
        self._restore_position()

        self._recorder.sig_level.connect(self._on_mic_level)
        self._recorder.sig_error.connect(self._on_error_msg)
        self._engine.sig_state_changed.connect(self._on_engine_state)
        self._engine.sig_transcript_ready.connect(self._on_transcript_ready)
        self._engine.sig_error.connect(self._on_error_msg)

    # ── Win32 Focus Shield & Global Live Hotkey ────────────────────────────
    def _live_btn_idle_tooltip(self) -> str:
        hk = self._registered_live_hotkey or str(self._settings.value("vtt/live_hotkey", "")).strip()
        tag = f" [{hk}]" if hk else ""
        return (
            f"Live Auto-Paste (Blind Copy){tag} — click to speak and paste phrases in real time "
            "wherever your cursor is (no Paste click needed). Click again to stop."
        )

    def unregister_live_hotkey(self) -> None:
        if IS_WINDOWS and self._registered_live_hotkey:
            try:
                _user32.UnregisterHotKey(int(self.winId()), _LIVE_HOTKEY_ID)
            except Exception:
                pass
        self._registered_live_hotkey = ""

    def register_live_hotkey(self, seq_str: str, persist: bool = True) -> tuple[bool, str]:
        """Register a single-chord Win32 global hotkey for Live Auto-Paste without hijacking taken combos."""
        clean = str(seq_str or "").strip().split(",")[0].strip()
        prev_hk = self._registered_live_hotkey
        self.unregister_live_hotkey()

        if not clean:
            if persist:
                self._settings.setValue("vtt/live_hotkey", "")
                self._settings.sync()
            if not self._live_session_active:
                self._btn_live.setToolTip(self._live_btn_idle_tooltip())
            return True, "Hotkey cleared"

        if not IS_WINDOWS:
            return False, "Global hotkeys are currently supported on Windows only."

        parsed = parse_hotkey_to_win32(clean)
        if parsed is None:
            if prev_hk:
                self.register_live_hotkey(prev_hk, persist=False)
            return False, "Use a modifier (Ctrl, Alt, Shift) + key, or a Function key (F1–F24)."

        mods, vk = parsed
        ok = bool(_user32.RegisterHotKey(int(self.winId()), _LIVE_HOTKEY_ID, mods | _MOD_NOREPEAT, vk))
        if not ok:
            if prev_hk:
                self.register_live_hotkey(prev_hk, persist=False)
            return (
                False,
                f"'{clean}' is already in use by Windows or another app. Please choose another hotkey.",
            )

        self._registered_live_hotkey = clean
        if persist:
            self._settings.setValue("vtt/live_hotkey", clean)
            self._settings.sync()
        if not self._live_session_active:
            self._btn_live.setToolTip(self._live_btn_idle_tooltip())
        return True, clean

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if IS_WINDOWS:
            apply_win32_no_activate(int(self.winId()), click_through=False)
            saved_hk = str(self._settings.value("vtt/live_hotkey", "")).strip()
            if saved_hk and self._registered_live_hotkey != saved_hk:
                ok, msg = self.register_live_hotkey(saved_hk, persist=False)
                if not ok:
                    log.warning("Saved Live hotkey '%s' unavailable: %s", saved_hk, msg)

    def hideEvent(self, event) -> None:
        self._hover_popup.hide()
        super().hideEvent(event)

    def nativeEvent(self, eventType, message):
        if IS_WINDOWS and eventType in (b"windows_generic_MSG", "windows_generic_MSG"):
            try:
                msg = wintypes.MSG.from_address(int(message))
                if msg.message == _WM_MOUSEACTIVATE:
                    return True, _MA_NOACTIVATE
                if msg.message == _WM_HOTKEY and msg.wParam == _LIVE_HOTKEY_ID:
                    QTimer.singleShot(0, self._on_live_toggle_clicked)
                    return True, 0
            except Exception:
                pass
        return super().nativeEvent(eventType, message)

    # ── Single-Row Compact Sidecar UI ──────────────────────────────────────
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 12)
        outer.setSpacing(0)

        self._card = QFrame(self)
        self._card.setObjectName("vttCard")
        self._card.setAttribute(Qt.WA_AlwaysShowToolTips, True)
        shadow = QGraphicsDropShadowEffect(self._card)
        shadow.setBlurRadius(22)
        shadow.setOffset(0, 4)
        shadow.setColor(QColor(0, 0, 0, 110))
        self._card.setGraphicsEffect(shadow)
        self._shadow = shadow

        top = QHBoxLayout(self._card)
        top.setContentsMargins(12, 8, 10, 8)
        top.setSpacing(6)

        self._status_dot = QLabel("⚪")
        self._status_dot.setFont(QFont("Segoe UI", 10))
        self._status_dot.setFocusPolicy(Qt.NoFocus)
        top.addWidget(self._status_dot)

        self._status_lbl = QLabel("Ready")
        self._status_lbl.setObjectName("vttStatus")
        self._status_lbl.setFont(QFont("Segoe UI", 9, QFont.DemiBold))
        self._status_lbl.setMinimumWidth(86)
        self._status_lbl.setFocusPolicy(Qt.NoFocus)
        top.addWidget(self._status_lbl)

        self._level_bar = QProgressBar()
        self._level_bar.setObjectName("vttLevel")
        self._level_bar.setRange(0, 100)
        self._level_bar.setValue(0)
        self._level_bar.setTextVisible(False)
        self._level_bar.setFixedSize(40, 7)
        self._level_bar.setFocusPolicy(Qt.NoFocus)
        self._level_bar.hide()
        top.addWidget(self._level_bar)

        self._btn_record = QPushButton("🔴")
        self._btn_record.setObjectName("vttRecordBtn")
        self._btn_record.setFixedWidth(34)
        self._btn_record.setFocusPolicy(Qt.NoFocus)
        self._btn_record.setCursor(Qt.PointingHandCursor)
        self._btn_record.setAttribute(Qt.WA_AlwaysShowToolTips, True)
        self._btn_record.setToolTip("Record / Pause — speak & hold sentence before pasting (hover bar to preview)")
        self._btn_record.clicked.connect(self._on_record_pause_clicked)
        top.addWidget(self._btn_record)

        self._btn_live = QPushButton("⚡")
        self._btn_live.setObjectName("vttLiveBtn")
        self._btn_live.setFixedWidth(34)
        self._btn_live.setFocusPolicy(Qt.NoFocus)
        self._btn_live.setCursor(Qt.PointingHandCursor)
        self._btn_live.setAttribute(Qt.WA_AlwaysShowToolTips, True)
        self._btn_live.setToolTip(
            "Live Auto-Paste (Blind Copy) — click to speak and paste phrases in real time "
            "wherever your cursor is (no Paste click needed). Click again to stop."
        )
        self._btn_live.clicked.connect(self._on_live_toggle_clicked)
        top.addWidget(self._btn_live)

        self._btn_paste = QPushButton("📋")
        self._btn_paste.setObjectName("vttPasteBtn")
        self._btn_paste.setFixedWidth(34)
        self._btn_paste.setFocusPolicy(Qt.NoFocus)
        self._btn_paste.setCursor(Qt.PointingHandCursor)
        self._btn_paste.setAttribute(Qt.WA_AlwaysShowToolTips, True)
        self._btn_paste.setEnabled(False)
        self._btn_paste.setToolTip("Paste held plain text wherever the cursor is flashing")
        self._btn_paste.clicked.connect(self._on_paste_clicked)
        top.addWidget(self._btn_paste)

        self._btn_clear = QPushButton("C")
        self._btn_clear.setObjectName("vttClearBtn")
        self._btn_clear.setFixedWidth(28)
        self._btn_clear.setFocusPolicy(Qt.NoFocus)
        self._btn_clear.setCursor(Qt.PointingHandCursor)
        self._btn_clear.setAttribute(Qt.WA_AlwaysShowToolTips, True)
        self._btn_clear.setEnabled(False)
        self._btn_clear.setToolTip("Clear held sentence")
        self._btn_clear.clicked.connect(self._on_clear_clicked)
        top.addWidget(self._btn_clear)

        top.addStretch(1)

        self._btn_model = QPushButton("🔥 Model ▾")
        self._btn_model.setObjectName("vttChipBtn")
        self._btn_model.setFocusPolicy(Qt.NoFocus)
        self._btn_model.setCursor(Qt.PointingHandCursor)
        self._btn_model.setAttribute(Qt.WA_AlwaysShowToolTips, True)
        self._btn_model.setToolTip("Switch Voice-to-Text model")
        self._btn_model.clicked.connect(self._show_model_menu)
        top.addWidget(self._btn_model)

        self._btn_gear = QPushButton("⚙")
        self._btn_gear.setObjectName("vttIconBtn")
        self._btn_gear.setFixedWidth(28)
        self._btn_gear.setFocusPolicy(Qt.NoFocus)
        self._btn_gear.setAttribute(Qt.WA_AlwaysShowToolTips, True)
        self._btn_gear.setToolTip("Live Auto-Paste, silence cadence, VRAM, microphone & full app")
        self._btn_gear.clicked.connect(self._show_settings_menu)
        top.addWidget(self._btn_gear)

        self._btn_hide = QPushButton("—")
        self._btn_hide.setObjectName("vttIconBtn")
        self._btn_hide.setFixedWidth(24)
        self._btn_hide.setFocusPolicy(Qt.NoFocus)
        self._btn_hide.setAttribute(Qt.WA_AlwaysShowToolTips, True)
        self._btn_hide.setToolTip("Hide floating sidecar to System Tray")
        self._btn_hide.clicked.connect(self.hide)
        top.addWidget(self._btn_hide)

        self._btn_close = QPushButton("✕")
        self._btn_close.setObjectName("vttCloseBtn")
        self._btn_close.setFixedSize(28, 28)
        self._btn_close.setFocusPolicy(Qt.NoFocus)
        self._btn_close.setCursor(Qt.PointingHandCursor)
        self._btn_close.setAttribute(Qt.WA_AlwaysShowToolTips, True)
        self._btn_close.setToolTip("Quit Blaze ASR completely & free VRAM")
        self._btn_close.clicked.connect(self.sig_request_quit.emit)
        top.addWidget(self._btn_close)

        outer.addWidget(self._card)
        self.setFixedWidth(500)

    def apply_theme(self, mode: str) -> None:
        self._theme = "light" if str(mode).lower() == "light" else "dark"
        self._hover_popup.apply_theme(self._theme)
        is_light = self._theme == "light"
        bg = "#ffffff" if is_light else "#161b22"
        border = "#d0d7de" if is_light else "#30363d"
        fg = "#1f2328" if is_light else "#e6edf3"
        muted = "#57606a" if is_light else "#8b949e"
        prev_bg = "#f6f8fa" if is_light else "#0d1117"
        btn_bg = "#f3f4f6" if is_light else "#21262d"
        btn_hover = "#eaeef2" if is_light else "#30363d"
        accent = "#09846b" if is_light else "#00d4aa"
        accent_fg = "#ffffff" if is_light else "#0d1117"

        rec_active = self._recorder.is_recording and not self._live_session_active
        live_active = self._live_session_active
        live_pref = self._bool_setting("vtt/live_auto_paste", False)
        # While recording -> Amber/Coral Pause button; while paused/idle -> crisp Green/Blue Record button
        rec_bg = "#d29922" if rec_active else ("#1f6feb" if is_light else "#238636")
        rec_hover = "#e3b341" if rec_active else ("#388bfd" if is_light else "#2ea043")
        live_bg = "#da3633" if live_active else ("#6e40c9" if live_pref else btn_bg)
        live_fg = "#ffffff" if (live_active or live_pref) else fg
        live_hover = "#f85149" if live_active else ("#8957e5" if live_pref else btn_hover)
        clear_bg = "#4b5563" if is_light else "#30363d"
        clear_hover = "#374151" if is_light else "#484f58"

        self._shadow.setColor(QColor(0, 0, 0, 45 if is_light else 130))
        self._card.setStyleSheet(f"""
            QFrame#vttCard {{
                background-color: {bg};
                border: 1.5px solid {border};
                border-radius: 12px;
            }}
            QLabel#vttStatus {{
                color: {muted};
                background: transparent;
            }}
            QPushButton#vttRecordBtn {{
                background-color: {rec_bg};
                color: #ffffff;
                border: none;
                border-radius: 7px;
                padding: 5px 6px;
                font-family: "Segoe UI";
                font-size: 12px;
                font-weight: bold;
            }}
            QPushButton#vttRecordBtn:hover {{
                background-color: {rec_hover};
            }}
            QPushButton#vttLiveBtn {{
                background-color: {live_bg};
                color: {live_fg};
                border: 1px solid {live_bg if (live_active or live_pref) else border};
                border-radius: 7px;
                padding: 5px 6px;
                font-family: "Segoe UI";
                font-size: 12px;
                font-weight: bold;
            }}
            QPushButton#vttLiveBtn:hover {{
                background-color: {live_hover};
            }}
            QPushButton#vttPasteBtn {{
                background-color: {accent};
                color: {accent_fg};
                border: none;
                border-radius: 7px;
                padding: 5px 6px;
                font-family: "Segoe UI";
                font-size: 12px;
                font-weight: bold;
            }}
            QPushButton#vttPasteBtn:disabled {{
                background-color: {btn_bg};
                color: {muted};
            }}
            QPushButton#vttClearBtn {{
                background-color: {clear_bg};
                color: #ffffff;
                border: 1px solid {border};
                border-radius: 6px;
                padding: 4px 6px;
                font-family: "Segoe UI";
                font-size: 11px;
                font-weight: bold;
            }}
            QPushButton#vttClearBtn:hover {{
                background-color: {clear_hover};
            }}
            QPushButton#vttClearBtn:disabled {{
                background-color: {btn_bg};
                color: {muted};
            }}
            QPushButton#vttChipBtn, QPushButton#vttIconBtn {{
                background-color: {btn_bg};
                color: {fg};
                border: 1px solid {border};
                border-radius: 6px;
                padding: 4px 7px;
                font-family: "Segoe UI";
                font-size: 10.5px;
            }}
            QPushButton#vttChipBtn:hover, QPushButton#vttIconBtn:hover {{
                background-color: {btn_hover};
            }}
            QPushButton#vttCloseBtn {{
                background-color: #da3633;
                color: #ffffff;
                border: none;
                border-radius: 7px;
                font-family: "Segoe UI";
                font-size: 14px;
                font-weight: bold;
            }}
            QPushButton#vttCloseBtn:hover {{
                background-color: #f85149;
                color: #ffffff;
            }}
            QProgressBar#vttLevel {{
                background-color: {prev_bg};
                border: 1px solid {border};
                border-radius: 3px;
            }}
            QProgressBar#vttLevel::chunk {{
                background-color: #f85149;
                border-radius: 2px;
            }}
        """)

    # ── Dragging & Position Persistence ────────────────────────────────────
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and (event.buttons() & Qt.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            if self._hover_popup.isVisible() and self._held_text:
                self._hover_popup.show_sentence_near(self._held_text, self.frameGeometry())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton and self._drag_offset is not None:
            self._drag_offset = None
            self.save_position()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _restore_position(self) -> None:
        self.adjustSize()
        screen = QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)
        default_x = avail.center().x() - (self.width() // 2)
        default_y = avail.bottom() - self.height() - 28

        x = self._settings.value("vtt/pos_x", None)
        y = self._settings.value("vtt/pos_y", None)
        if x is not None and y is not None:
            try:
                px, py = int(x), int(y)
                for scr in QApplication.screens():
                    if scr.availableGeometry().adjusted(-80, -20, 80, 40).contains(QPoint(px, py)):
                        self.move(px, py)
                        return
            except (TypeError, ValueError):
                pass
        self.move(max(avail.left() + 10, default_x), max(avail.top() + 10, default_y))

    def save_position(self) -> None:
        pos = self.pos()
        self._settings.setValue("vtt/pos_x", int(pos.x()))
        self._settings.setValue("vtt/pos_y", int(pos.y()))
        self._settings.sync()

    # ── Settings Helpers ───────────────────────────────────────────────────
    def get_vram_policy(self) -> str:
        val = str(self._settings.value("vtt/vram_policy", DEFAULT_VRAM_POLICY))
        valid = {k for k, _lbl, _sec in VRAM_POLICIES}
        return val if val in valid else DEFAULT_VRAM_POLICY

    def set_vram_policy(self, policy_key: str) -> None:
        self._settings.setValue("vtt/vram_policy", policy_key)
        self._settings.sync()
        if policy_key == "pinned":
            self._idle_timer.stop()
            self._engine.start_warmup_async()
        elif policy_key == "after_paste":
            self._idle_timer.stop()
            if not self._recorder.is_recording and not self.current_held_text():
                self._engine.unload_vram_async()
        else:
            self._restart_idle_timer()

    def _restart_idle_timer(self) -> None:
        self._idle_timer.stop()
        policy = self.get_vram_policy()
        for key, _lbl, sec in VRAM_POLICIES:
            if key == policy and sec and sec > 0:
                if self._engine.is_warm:
                    self._idle_timer.start(sec * 1000)
                break

    def _on_idle_vram_timeout(self) -> None:
        if self._recorder.is_recording:
            self._restart_idle_timer()
            return
        if self.get_vram_policy() in ("idle_5m", "idle_15m") and self._engine.is_warm:
            log.info("VTT idle timeout reached — clearing VRAM automatically.")
            self._engine.unload_vram_async()

    def _bool_setting(self, key: str, default: bool) -> bool:
        raw = self._settings.value(key, default)
        if isinstance(raw, str):
            return raw.lower() in ("1", "true", "yes")
        return bool(raw)

    # ── Model Selection & Menus ────────────────────────────────────────────
    def sync_models_and_selection(self, models: list[dict]) -> None:
        self._models_cache = models
        saved_eng = str(self._settings.value("vtt/engine", ""))
        saved_mdl = str(self._settings.value("vtt/model", ""))

        chosen: dict | None = None
        for m in models:
            if m["engine"] == saved_eng and m["name"] == saved_mdl:
                chosen = m
                break
        if chosen is None and models:
            chosen = models[0]
            self._settings.setValue("vtt/engine", chosen["engine"])
            self._settings.setValue("vtt/model", chosen["name"])
            self._settings.sync()

        lang = str(self._settings.value("vtt/language", "auto"))
        self._engine.set_language(lang)

        if chosen is None:
            self._btn_model.setText("⬇ Get Model ▾")
            self._engine.configure_model("gguf", "", "", warm_now=False)
            self._status_dot.setText("⚠️")
            self._status_lbl.setText("No model")
            return

        self._btn_model.setText(f"{chosen['short']} ▾")
        self._btn_model.setToolTip(f"Active Voice-to-Text Model:\n{chosen['menu_label']}")
        warm_immediately = self.get_vram_policy() == "pinned"
        self._engine.configure_model(
            chosen["engine"],
            chosen["full_path"],
            chosen["short"],
            warm_now=warm_immediately,
        )

    def select_vtt_model(self, entry: dict) -> None:
        if self._recorder.is_recording:
            QMessageBox.information(self, "Recording Active", "Pause recording before switching models.")
            return
        self._settings.setValue("vtt/engine", entry["engine"])
        self._settings.setValue("vtt/model", entry["name"])
        self._settings.sync()
        self._btn_model.setText(f"{entry['short']} ▾")
        self._btn_model.setToolTip(f"Active Voice-to-Text Model:\n{entry['menu_label']}")
        warm_now = self.get_vram_policy() == "pinned" or self._engine.is_warm
        self._engine.configure_model(
            entry["engine"],
            entry["full_path"],
            entry["short"],
            warm_now=warm_now,
        )

    def populate_model_qmenu(self, menu: QMenu) -> None:
        menu.clear()
        self._models_cache = self._refresh_models_cb()
        cur_eng = str(self._settings.value("vtt/engine", ""))
        cur_mdl = str(self._settings.value("vtt/model", ""))

        if not self._models_cache:
            act_none = menu.addAction("No local models installed")
            act_none.setEnabled(False)
        else:
            grp = QActionGroup(menu)
            grp.setExclusive(True)
            for entry in self._models_cache:
                act = QAction(entry["menu_label"], menu)
                act.setCheckable(True)
                act.setChecked(entry["engine"] == cur_eng and entry["name"] == cur_mdl)
                act.triggered.connect(lambda _chk=False, e=entry: self.select_vtt_model(e))
                grp.addAction(act)
                menu.addAction(act)

        menu.addSeparator()
        act_dl = menu.addAction("⬇ Download Starter Model…")
        act_dl.triggered.connect(self.sig_request_download.emit)
        act_rescan = menu.addAction("🔄 Rescan Models Folder")
        act_rescan.triggered.connect(lambda: self.sync_models_and_selection(self._refresh_models_cb()))

    def _show_model_menu(self) -> None:
        menu = QMenu(self)
        self.populate_model_qmenu(menu)
        menu.exec(self._btn_model.mapToGlobal(QPoint(0, self._btn_model.height() + 4)))

    def populate_settings_qmenu(self, menu: QMenu) -> None:
        menu.clear()

        vram_menu = menu.addMenu("🧠 VRAM Behavior")
        cur_pol = self.get_vram_policy()
        pol_grp = QActionGroup(vram_menu)
        pol_grp.setExclusive(True)
        for key, label, _sec in VRAM_POLICIES:
            act = QAction(label, vram_menu)
            act.setCheckable(True)
            act.setChecked(key == cur_pol)
            act.triggered.connect(lambda _c=False, k=key: self.set_vram_policy(k))
            pol_grp.addAction(act)
            vram_menu.addAction(act)
        vram_menu.addSeparator()
        act_free = vram_menu.addAction("🧹 Free VRAM Now")
        act_free.setEnabled(self._engine.is_warm)
        act_free.triggered.connect(self._engine.unload_vram_async)

        mic_menu = menu.addMenu("🎙 Microphone")
        saved_mic = str(self._settings.value("vtt/mic_device", ""))
        mic_grp = QActionGroup(mic_menu)
        mic_grp.setExclusive(True)
        act_def = QAction("System Default Microphone", mic_menu)
        act_def.setCheckable(True)
        act_def.setChecked(not saved_mic)
        act_def.triggered.connect(lambda: self._set_mic_device(""))
        mic_grp.addAction(act_def)
        mic_menu.addAction(act_def)
        for dev in self._recorder.list_input_devices():
            desc = dev.description()
            act_m = QAction(desc, mic_menu)
            act_m.setCheckable(True)
            act_m.setChecked(desc == saved_mic)
            act_m.triggered.connect(lambda _c=False, d=desc: self._set_mic_device(d))
            mic_grp.addAction(act_m)
            mic_menu.addAction(act_m)

        lang_menu = menu.addMenu("🌐 Language")
        cur_lang = str(self._settings.value("vtt/language", "auto"))
        lang_grp = QActionGroup(lang_menu)
        lang_grp.setExclusive(True)
        for code in ("auto", "en", "es", "fr", "de", "it", "pt", "nl", "ru", "zh", "ja"):
            lbl = "Auto-Detect" if code == "auto" else code
            act_l = QAction(lbl, lang_menu)
            act_l.setCheckable(True)
            act_l.setChecked(cur_lang.lower() == code)
            act_l.triggered.connect(lambda _c=False, c=code: self._set_language(c))
            lang_grp.addAction(act_l)
            lang_menu.addAction(act_l)

        menu.addSeparator()
        act_live_mode = QAction("⚡ Live Auto-Paste (Real-Time Typing)", menu)
        act_live_mode.setCheckable(True)
        act_live_mode.setChecked(self._bool_setting("vtt/live_auto_paste", False))
        act_live_mode.toggled.connect(self._on_live_pref_toggled)
        menu.addAction(act_live_mode)

        cadence_menu = menu.addMenu("⏱ Live Silence Cadence")
        cadence_grp = QActionGroup(cadence_menu)
        cadence_grp.setExclusive(True)
        cur_silence_ms = int(self._settings.value("vtt/live_silence_ms", 700))
        for ms_val, label in [
            (400, "Fast (0.4 s)"),
            (700, "Balanced (0.7 s — Default)"),
            (1200, "Relaxed (1.2 s)"),
            (2000, "Patient (2.0 s)"),
        ]:
            act_c = QAction(label, cadence_menu)
            act_c.setCheckable(True)
            act_c.setChecked(cur_silence_ms == ms_val)
            act_c.triggered.connect(lambda _c=False, m=ms_val: self._set_live_silence_ms(m))
            cadence_grp.addAction(act_c)
            cadence_menu.addAction(act_c)

        cur_hk = self._registered_live_hotkey or str(self._settings.value("vtt/live_hotkey", "")).strip()
        hk_label = f"⌨ Live Hotkey: {cur_hk}…" if cur_hk else "⌨ Set Live Hotkey…"
        act_hk = menu.addAction(hk_label)
        act_hk.triggered.connect(self._open_live_hotkey_dialog)

        menu.addSeparator()
        act_autoclear = QAction("Auto-Clear Held Text After Paste", menu)
        act_autoclear.setCheckable(True)
        act_autoclear.setChecked(self._bool_setting("vtt/auto_clear_on_paste", True))
        act_autoclear.toggled.connect(lambda v: self._save_toggle("vtt/auto_clear_on_paste", v))
        menu.addAction(act_autoclear)

        act_preserve_cb = QAction("Preserve Previous Clipboard Content", menu)
        act_preserve_cb.setCheckable(True)
        act_preserve_cb.setChecked(self._bool_setting("vtt/preserve_clipboard", True))
        act_preserve_cb.toggled.connect(lambda v: self._save_toggle("vtt/preserve_clipboard", v))
        menu.addAction(act_preserve_cb)

        act_auto_enter = QAction("Press Enter After Paste (Auto-Send Chat)", menu)
        act_auto_enter.setCheckable(True)
        act_auto_enter.setChecked(self._bool_setting("vtt/auto_enter", False))
        act_auto_enter.toggled.connect(lambda v: self._save_toggle("vtt/auto_enter", v))
        menu.addAction(act_auto_enter)

        if self._last_pasted_text:
            act_restore = menu.addAction("↺ Restore Last Pasted Sentence")
            act_restore.triggered.connect(self._restore_last_pasted)

        menu.addSeparator()
        next_theme = "light" if self._theme == "dark" else "dark"
        theme_lbl = "☀️ Switch to Light Theme" if next_theme == "light" else "🌙 Switch to Dark Theme"
        act_theme = menu.addAction(theme_lbl)
        act_theme.triggered.connect(lambda: self._theme_toggle_cb(next_theme))

        chrome_linked = self._bool_setting("chrome/native_linked", False)
        chrome_lbl = (
            "🧩 Chrome Extension: Linked ✓ (Re-link…)"
            if chrome_linked
            else "🧩 Chrome Extension: Not Linked (Connect…)"
        )
        act_chrome = menu.addAction(chrome_lbl)
        act_chrome.triggered.connect(self.sig_request_chrome_connect.emit)

        act_full = menu.addAction("🗔 Open Full Blaze ASR Transcriber")
        act_full.triggered.connect(self.sig_request_full_app.emit)

        menu.addSeparator()
        act_quit = menu.addAction("✕ Quit Voice-to-Text (Free VRAM)")
        act_quit.triggered.connect(self.sig_request_quit.emit)

    def _show_settings_menu(self) -> None:
        menu = QMenu(self)
        self.populate_settings_qmenu(menu)
        menu.exec(self._btn_gear.mapToGlobal(QPoint(0, self._btn_gear.height() + 4)))

    def _set_mic_device(self, desc: str) -> None:
        self._settings.setValue("vtt/mic_device", desc)
        self._settings.sync()

    def _set_language(self, code: str) -> None:
        self._settings.setValue("vtt/language", code)
        self._settings.sync()
        self._engine.set_language(code)

    def _save_toggle(self, key: str, val: bool) -> None:
        self._settings.setValue(key, bool(val))
        self._settings.sync()

    def _on_live_pref_toggled(self, enabled: bool) -> None:
        self._save_toggle("vtt/live_auto_paste", enabled)
        self.apply_theme(self._theme)

    def _set_live_silence_ms(self, ms: int) -> None:
        self._settings.setValue("vtt/live_silence_ms", int(ms))
        self._settings.sync()

    def _open_live_hotkey_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Live Auto-Paste Hotkey")
        dlg.setWindowFlags(dlg.windowFlags() | Qt.WindowStaysOnTopHint)
        dlg.setMinimumWidth(340)

        lay = QVBoxLayout(dlg)
        lay.setSpacing(10)

        hint = QLabel(
            "Press a key combination to toggle ⚡ Live Auto-Paste from anywhere.\n"
            "If a combo is already taken by another app, you'll be asked to pick another."
        )
        hint.setWordWrap(True)
        lay.addWidget(hint)

        key_edit = QKeySequenceEdit(dlg)
        if hasattr(key_edit, "setMaximumSequenceLength"):
            key_edit.setMaximumSequenceLength(1)
        cur_hk = self._registered_live_hotkey or str(self._settings.value("vtt/live_hotkey", "")).strip()
        if cur_hk:
            key_edit.setKeySequence(QKeySequence(cur_hk))
        lay.addWidget(key_edit)

        err_lbl = QLabel("")
        err_lbl.setWordWrap(True)
        err_lbl.setStyleSheet("color: #f85149; font-weight: 600;")
        err_lbl.hide()
        lay.addWidget(err_lbl)

        btn_row = QHBoxLayout()
        btn_clear = QPushButton("Disable / Clear")
        btn_cancel = QPushButton("Cancel")
        btn_save = QPushButton("Save Hotkey")
        btn_save.setDefault(True)
        btn_row.addWidget(btn_clear)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_save)
        lay.addLayout(btn_row)

        def _do_clear() -> None:
            self.register_live_hotkey("", persist=True)
            self._status_lbl.setText("Hotkey cleared")
            dlg.accept()

        def _do_save() -> None:
            seq = key_edit.keySequence().toString(QKeySequence.PortableText).strip()
            ok, msg = self.register_live_hotkey(seq, persist=True)
            if not ok:
                err_lbl.setText(f"⚠ {msg}")
                err_lbl.show()
                key_edit.clear()
                key_edit.setFocus()
                return
            self._status_lbl.setText(f"Hotkey: {msg}" if seq else "Hotkey cleared")
            dlg.accept()

        btn_clear.clicked.connect(_do_clear)
        btn_cancel.clicked.connect(dlg.reject)
        btn_save.clicked.connect(_do_save)
        key_edit.setFocus()
        dlg.exec()

    # ── Record / Pause, Live Auto-Paste, Hover Sentence & Paste Actions ────
    def current_held_text(self) -> str:
        return self._held_text.strip()

    def _set_held_text(self, text: str, peek_sec: float = 0.0) -> None:
        clean = text.strip()
        self._held_text = clean
        has_txt = bool(clean)

        rec = self._recorder.is_recording
        self._btn_paste.setEnabled((has_txt or (rec and not self._live_session_active)) and not self._live_session_active)
        self._btn_paste.setText("📋")
        self._btn_clear.setEnabled(has_txt and not rec)

        if not rec:
            self._btn_record.setText("🔴")
            self._btn_live.setText("⚡")

        # Update hover tooltips as well as the instant hover bubble
        tip_sentence = f"Held sentence:\n{clean}" if has_txt else "Hover here after pausing to inspect held sentence"
        self._card.setToolTip(tip_sentence)
        self._status_lbl.setToolTip(tip_sentence)
        self._btn_record.setToolTip(
            f"Record / Pause — {tip_sentence}"
            if has_txt
            else "Record / Pause — speak & hold sentence before pasting (hover bar to preview)"
        )

        if has_txt and peek_sec > 0:
            self._peek_until = time.monotonic() + peek_sec
            if self.isVisible():
                self._hover_popup.show_sentence_near(clean, self.frameGeometry())
        elif not has_txt:
            self._peek_until = 0.0
            self._hover_popup.hide()

    def _ensure_model_ready(self) -> bool:
        if self._engine.model_path:
            return True
        self._models_cache = self._refresh_models_cb()
        self.sync_models_and_selection(self._models_cache)
        if self._engine.model_path:
            return True
        reply = QMessageBox.question(
            self,
            "No Local Model Installed",
            "Download a lightweight Voice-to-Text model now?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.sig_request_download.emit()
        return False

    def _on_live_toggle_clicked(self) -> None:
        """Start or stop real-time VAD-chunked Live Auto-Paste (Blind Copy) dictation."""
        try:
            if self._live_session_active:
                self._stop_live_session()
                return

            # If classic Hold recording is running, stop & flush it first before starting Live
            if self._recorder.is_recording:
                self._pause_and_transcribe(paste_when_ready=False)
                return

            if not self._ensure_model_ready():
                return

            mic_pref = str(self._settings.value("vtt/mic_device", ""))
            if not self._recorder.start(mic_pref):
                return

            now = time.monotonic()
            self._live_session_active = True
            self._live_stopping = False
            self._live_speech_seen = False
            self._live_last_voice_ts = now
            self._live_chunk_start_ts = now
            self._live_queue.clear()
            self._idle_timer.stop()

            if not self._engine.is_warm:
                self._engine.start_warmup_async()

            self._btn_live.setText("⏹")
            self._btn_live.setToolTip("Stop Live Auto-Paste dictation")
            self._btn_record.setEnabled(False)
            self._btn_paste.setEnabled(False)
            self._btn_clear.setEnabled(False)
            self._level_bar.setValue(0)
            self._level_bar.show()
            self._status_dot.setText("⚡")
            self._status_lbl.setText("Live 0:00")
            self.apply_theme(self._theme)
        except Exception as exc:
            log.exception("Live Auto-Paste toggle error")
            self._on_error_msg(f"Live dictation error:\n{exc}")

    def _stop_live_session(self) -> None:
        self._live_session_active = False
        self._live_stopping = True
        pcm = self._recorder.pause_and_flush()
        self._level_bar.hide()
        self._btn_live.setText("⏳")
        self._btn_live.setEnabled(False)
        self._status_dot.setText("🟡")
        self._status_lbl.setText("Live · finishing…")
        self.apply_theme(self._theme)

        if self._live_speech_seen and len(pcm) >= int(16000 * 0.25):
            self._live_queue.append(pcm)
        self._live_speech_seen = False
        self._pump_live_queue()

    def _pump_live_queue(self) -> None:
        if self._live_infer_busy:
            return
        if self._live_queue:
            pcm = self._live_queue.popleft()
            self._live_infer_busy = True
            self._engine.transcribe_pcm_async(pcm, unload_after=False)
            return
        if self._live_stopping:
            self._live_stopping = False
            self._btn_live.setEnabled(True)
            self._btn_live.setText("⚡")
            self._btn_live.setToolTip(self._live_btn_idle_tooltip())
            self._btn_record.setEnabled(True)
            self._set_held_text(self.current_held_text())
            self._status_dot.setText("🟢" if self._engine.is_warm else "⚪")
            self._status_lbl.setText("Live stopped")
            self.apply_theme(self._theme)
            if self.get_vram_policy() == "after_paste":
                self._engine.unload_vram_async()
            else:
                self._restart_idle_timer()

    def _on_record_pause_clicked(self) -> None:
        try:
            # If user enabled Live Auto-Paste preference in ⚙ menu, clicking 🔴 launches Live mode
            if self._bool_setting("vtt/live_auto_paste", False) and not self._recorder.is_recording:
                self._on_live_toggle_clicked()
                return

            if not self._recorder.is_recording:
                if not self._ensure_model_ready():
                    return

                mic_pref = str(self._settings.value("vtt/mic_device", ""))
                if not self._recorder.start(mic_pref):
                    return

                self._pending_paste_after_pause = False
                self._idle_timer.stop()
                if not self._engine.is_warm:
                    self._engine.start_warmup_async()

                self._btn_record.setText("⏸")
                self._btn_record.setToolTip("Pause recording & transcribe into held buffer")
                self._btn_live.setEnabled(False)
                self._btn_paste.setEnabled(True)  # clicking Paste while recording auto-pauses & pastes!
                self._btn_clear.setEnabled(False)
                self._level_bar.setValue(0)
                self._level_bar.show()
                self._status_dot.setText("🔴")
                self._status_lbl.setText("Rec 0:00")
                self.apply_theme(self._theme)
            else:
                self._pause_and_transcribe(paste_when_ready=False)
        except Exception as exc:
            log.exception("Record/Pause toggle error")
            self._on_error_msg(f"Recording error:\n{exc}")

    def _pause_and_transcribe(self, paste_when_ready: bool = False) -> None:
        self._pending_paste_after_pause = paste_when_ready
        pcm = self._recorder.pause_and_flush()
        self._level_bar.hide()
        self._btn_record.setEnabled(False)
        self._btn_record.setText("⏳")
        self._btn_live.setEnabled(False)
        self._btn_paste.setEnabled(False)
        self._status_dot.setText("🟡")
        self._status_lbl.setText("Paused · ASR…")
        self.apply_theme(self._theme)
        self._engine.transcribe_pcm_async(pcm, unload_after=False)

    def _on_transcript_ready(self, new_text: str, _dt: float) -> None:
        # Handle Live Auto-Paste slice completion
        if self._live_infer_busy:
            self._live_infer_busy = False
            clean = new_text.strip()
            if clean:
                self._paster.poll_foreground()
                preserve = self._bool_setting("vtt/preserve_clipboard", True)
                is_final_live = self._live_stopping and not self._live_queue
                auto_enter = is_final_live and self._bool_setting("vtt/auto_enter", False)
                ok, _msg = self._paster.paste_plain_text(
                    clean,
                    preserve_clipboard=preserve,
                    auto_enter=auto_enter,
                    add_trailing_space=True,
                )
                self._last_pasted_text = clean
                if ok:
                    words = len(clean.split())
                    self._status_lbl.setText(f"⚡ Pasted {words}w")
            self._pump_live_queue()
            return

        self._btn_record.setEnabled(True)
        self._btn_live.setEnabled(True)
        existing = self.current_held_text()
        if new_text:
            merged = f"{existing} {new_text}".strip() if existing else new_text
            self._set_held_text(merged, peek_sec=2.2)
            words = len(merged.split())
            self._status_dot.setText("🟢")
            self._status_lbl.setText(f"Paused · {words}w held")
        else:
            self._set_held_text(existing)
            if not existing:
                self._status_lbl.setText("No speech heard")

        if self._pending_paste_after_pause:
            self._pending_paste_after_pause = False
            if self.current_held_text():
                self._on_paste_clicked()
                return

        self._restart_idle_timer()

    def _on_paste_clicked(self) -> None:
        try:
            # If user clicks Paste directly while still recording, pause + transcribe + auto-paste!
            if self._recorder.is_recording:
                self._pause_and_transcribe(paste_when_ready=True)
                return

            txt = self.current_held_text()
            if not txt:
                return

            preserve = self._bool_setting("vtt/preserve_clipboard", True)
            auto_enter = self._bool_setting("vtt/auto_enter", False)
            ok, msg = self._paster.paste_plain_text(
                txt,
                preserve_clipboard=preserve,
                auto_enter=auto_enter,
            )
            self._last_pasted_text = txt
            self._status_lbl.setText(msg[:24] if len(msg) > 24 else msg)

            if ok and self._bool_setting("vtt/auto_clear_on_paste", True):
                self._set_held_text("")

            if self.get_vram_policy() == "after_paste":
                self._engine.unload_vram_async()
            else:
                self._restart_idle_timer()
        except Exception as exc:
            log.exception("Paste click error")
            self._on_error_msg(f"Paste failed:\n{exc}")

    def _on_clear_clicked(self) -> None:
        if self.current_held_text():
            self._last_pasted_text = self.current_held_text()
        self._set_held_text("")
        self._status_lbl.setText("Cleared")
        if self.get_vram_policy() == "after_paste":
            self._engine.unload_vram_async()

    def _restore_last_pasted(self) -> None:
        if self._last_pasted_text:
            cur = self.current_held_text()
            merged = f"{cur} {self._last_pasted_text}".strip() if cur else self._last_pasted_text
            self._set_held_text(merged, peek_sec=2.0)

    # ── Live Feedback & Instant Hover Sentence Check ───────────────────────
    def _on_mic_level(self, level: float) -> None:
        if self._recorder.is_recording:
            self._level_bar.setValue(int(round(level * 100.0)))
            if self._live_session_active and level >= 0.065:
                now = time.monotonic()
                if not self._live_speech_seen:
                    self._live_chunk_start_ts = now
                self._live_speech_seen = True
                self._live_last_voice_ts = now

    def _is_cursor_over_bar(self) -> bool:
        if not self.isVisible():
            return False
        local_pt = self._card.mapFromGlobal(QCursor.pos())
        return self._card.rect().adjusted(-3, -4, 3, 4).contains(local_pt)

    def _on_ui_tick(self) -> None:
        self._paster.poll_foreground()
        tgt = f" ({self._paster.last_target_exe})" if self._paster.last_target_exe else ""
        held = self.current_held_text()
        if held:
            self._btn_paste.setToolTip(f"Paste into active cursor{tgt}:\n{held}")
        else:
            self._btn_paste.setToolTip(f"Paste plain text into active cursor{tgt}")

        if self._recorder.is_recording:
            secs = int(self._recorder.elapsed_sec())
            if self._live_session_active:
                self._status_lbl.setText(f"Live {secs // 60}:{secs % 60:02d}")
                now = time.monotonic()
                if not self._live_speech_seen:
                    # Rolling 350 ms pre-roll: discard old dead air so Live sends crisp, tight speech!
                    self._recorder.trim_preroll(0.35)
                else:
                    silence_sec = max(
                        0.3,
                        min(3.0, int(self._settings.value("vtt/live_silence_ms", 700)) / 1000.0),
                    )
                    if (now - self._live_last_voice_ts >= silence_sec) or (
                        now - self._live_chunk_start_ts >= 14.0
                    ):
                        pcm = self._recorder.take_chunk_and_continue()
                        self._live_speech_seen = False
                        self._live_chunk_start_ts = now
                        # Guard against tiny clicks/noise bursts wasting GPU cycles
                        if len(pcm) >= int(16000 * 0.35) and int(np.max(np.abs(pcm))) >= 450:
                            self._live_queue.append(pcm)
                            self._pump_live_queue()
            else:
                self._status_lbl.setText(f"Rec {secs // 60}:{secs % 60:02d}")

        # Instant hover sentence bubble: shows whenever cursor hovers over the floating bar
        if held and self.isVisible() and (self._is_cursor_over_bar() or time.monotonic() < self._peek_until):
            self._hover_popup.show_sentence_near(held, self.frameGeometry())
        elif self._hover_popup.isVisible():
            self._hover_popup.hide()

    def _on_engine_state(self, state_key: str, detail: str) -> None:
        self._state_key = state_key
        if self._recorder.is_recording:
            return
        dots = {
            "cold": "⚪",
            "warming": "🟡",
            "warm": "🟢",
            "transcribing": "🟡",
            "error": "🔴",
        }
        self._status_dot.setText(dots.get(state_key, "⚪"))
        # Preserve "Paused · Nw held" status when sentence is waiting in buffer
        if state_key == "warm" and self.current_held_text():
            words = len(self.current_held_text().split())
            self._status_lbl.setText(f"Paused · {words}w held")
        else:
            short = detail if len(detail) <= 20 else detail[:19] + "…"
            self._status_lbl.setText(short)
        if state_key == "warm":
            self._restart_idle_timer()

    def _on_error_msg(self, msg: str) -> None:
        self._live_session_active = False
        self._live_stopping = False
        self._live_infer_busy = False
        self._live_queue.clear()
        self._btn_record.setEnabled(True)
        self._btn_live.setEnabled(True)
        self._level_bar.hide()
        self.apply_theme(self._theme)
        self._set_held_text(self.current_held_text())
        QMessageBox.warning(self, "Blaze Voice-to-Text", msg)


class VoiceToTextController(QObject):
    """Coordinates the Floating Voice-to-Text Sidecar, System Tray Icon, and Main App hand-off."""

    sig_open_full_app = Signal()
    sig_download_model = Signal()
    sig_connect_chrome = Signal()

    def __init__(
        self,
        settings: QSettings,
        bin_dir: Path,
        models_faster_dir: Path,
        models_gguf_dir: Path,
        crispasr_cache_dir: Path,
        icon_path: Path | None,
        scan_models_fn: Callable[[str], list[str]],
        validate_model_fn: Callable[[str, str], tuple[bool, str]],
        detect_gpu_fn: Callable[[], tuple[str, str, str]],
        popen_kwargs_fn: Callable[[], dict],
        on_theme_change: Callable[[str], None],
        on_quit_requested: Callable[[], None],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._models_faster_dir = models_faster_dir
        self._models_gguf_dir = models_gguf_dir
        self._scan_models_fn = scan_models_fn
        self._validate_model_fn = validate_model_fn
        self._detect_gpu_fn = detect_gpu_fn
        self._icon_path = icon_path
        self._on_quit_requested = on_quit_requested

        self.engine = WarmVTTEngine(
            bin_dir=bin_dir,
            models_faster_dir=models_faster_dir,
            models_gguf_dir=models_gguf_dir,
            crispasr_cache_dir=crispasr_cache_dir,
            popen_kwargs_fn=popen_kwargs_fn,
            parent=self,
        )
        self.recorder = MicRecorder(self)
        self.paster = ActiveWindowPasteHelper()

        self.widget = VoiceToTextWidget(
            settings=settings,
            engine=self.engine,
            recorder=self.recorder,
            paster=self.paster,
            refresh_models_cb=self.discover_models,
            theme_toggle_cb=on_theme_change,
            icon_path=icon_path,
        )
        self.widget.sig_request_full_app.connect(self.sig_open_full_app.emit)
        self.widget.sig_request_download.connect(self.sig_download_model.emit)
        self.widget.sig_request_chrome_connect.connect(self.sig_connect_chrome.emit)
        self.widget.sig_request_quit.connect(self._handle_quit)

        self.tray: QSystemTrayIcon | None = None
        self._tray_menu: QMenu | None = None
        self._setup_tray()

    def discover_models(self) -> list[dict]:
        dev, _ct, _lbl = self._detect_gpu_fn()
        return discover_vtt_models(
            settings=self._settings,
            models_faster_dir=self._models_faster_dir,
            models_gguf_dir=self._models_gguf_dir,
            scan_models_fn=self._scan_models_fn,
            validate_model_fn=self._validate_model_fn,
            prefer_cuda=(dev == "cuda"),
        )

    def _setup_tray(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        icon = (
            QIcon(str(self._icon_path))
            if (self._icon_path and self._icon_path.is_file())
            else QApplication.windowIcon()
        )
        self.tray = QSystemTrayIcon(icon, self)
        self.tray.setToolTip("Blaze ASR — Voice-to-Text")

        self._tray_menu = QMenu()
        self._tray_menu.aboutToShow.connect(self._rebuild_tray_menu)
        self.tray.setContextMenu(self._tray_menu)
        self.tray.activated.connect(self._on_tray_activated)

    def _rebuild_tray_menu(self) -> None:
        if self._tray_menu is None:
            return
        self._tray_menu.clear()
        vis_lbl = "Hide Floating Voice-to-Text Bar" if self.widget.isVisible() else "Show Floating Voice-to-Text Bar"
        act_toggle = self._tray_menu.addAction(vis_lbl)
        act_toggle.triggered.connect(self._toggle_widget_visibility)

        mdl_menu = self._tray_menu.addMenu("🔥 Voice Model")
        self.widget.populate_model_qmenu(mdl_menu)

        cfg_menu = self._tray_menu.addMenu("⚙ Voice-to-Text Settings")
        self.widget.populate_settings_qmenu(cfg_menu)

        self._tray_menu.addSeparator()
        act_free = self._tray_menu.addAction("🧹 Free VRAM Now")
        act_free.setEnabled(self.engine.is_warm)
        act_free.triggered.connect(self.engine.unload_vram_async)

        act_full = self._tray_menu.addAction("🗔 Open Full Blaze ASR")
        act_full.triggered.connect(self.sig_open_full_app.emit)

        self._tray_menu.addSeparator()
        act_quit = self._tray_menu.addAction("✕ Quit Blaze ASR")
        act_quit.triggered.connect(self._handle_quit)

    def _on_tray_activated(self, reason) -> None:
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self._toggle_widget_visibility()

    def _toggle_widget_visibility(self) -> None:
        if self.widget.isVisible():
            self.widget.hide()
        else:
            self.widget.show()
            self.widget.raise_()

    def show_voice_to_text(self) -> None:
        models = self.discover_models()
        self.widget.sync_models_and_selection(models)
        if self.tray is not None and not self.tray.isVisible():
            self.tray.show()
        self.widget.show()
        self.widget.raise_()

    def apply_theme(self, mode: str) -> None:
        self.widget.apply_theme(mode)

    def refresh_after_download(self) -> None:
        if self.widget.isVisible() or (self.tray and self.tray.isVisible()):
            self.widget.sync_models_and_selection(self.discover_models())

    def shutdown(self) -> None:
        self.recorder.release_hardware()
        self.widget.unregister_live_hotkey()
        self.widget.save_position()
        self.widget.hide()
        if self.tray is not None:
            self.tray.hide()
        self.engine.unload_vram_sync()

    def _handle_quit(self) -> None:
        self.shutdown()
        self._on_quit_requested()
