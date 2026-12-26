# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files

repo_root = Path(SPECPATH).resolve().parent

datas_list = list(collect_data_files("faster_whisper"))
if (repo_root / "logo.ico").is_file():
    datas_list.append((str(repo_root / "logo.ico"), "."))
if (repo_root / "bin").is_dir():
    datas_list.append((str(repo_root / "bin"), "bin"))

icon_arg = [str(repo_root / "logo.ico")] if (repo_root / "logo.ico").is_file() else None

a = Analysis(
    [str(repo_root / "app.py")],
    pathex=[str(repo_root)],
    binaries=[],
    datas=datas_list,
    hiddenimports=[
        "ctranslate2",
        "faster_whisper",
        "soundfile",
        "huggingface_hub",
        "voice_to_text",
        "chrome_native_host",
        "PySide6.QtMultimedia",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "librosa",
        "scipy",
        "sklearn",
        "numba",
        "llvmlite",
        "llama_cpp",
        "matplotlib",
        "tkinter",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtQuick3D",
        "PySide6.Qt3DCore",
        "PySide6.QtPdf",
        "PySide6.QtCharts",
        "PySide6.QtDataVisualization",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

# Fast-launch --onedir layout (avoids unpacking 600+ MB to %TEMP% on every startup)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="BlazeASR",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_arg,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="BlazeASR",
)
