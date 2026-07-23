@echo off
TITLE Blaze ASR Installer
echo ========================================================
echo        Blaze ASR - Portable Setup
echo ========================================================
echo.
echo This script will create a portable Python environment
echo and download all required dependencies (CUDA + FFmpeg).
echo This may take a few minutes depending on your internet speed.
echo.

REM ── Step 0: Download Portable Python 3.11 ──────────────────────────────
if not exist "portable_python\tools\python.exe" (
    echo [0/5] Downloading Portable Python 3.11 for CUDA compatibility...
    powershell -Command "Invoke-WebRequest -Uri 'https://www.nuget.org/api/v2/package/python/3.11.9' -OutFile 'python.zip'; Expand-Archive -Path 'python.zip' -DestinationPath 'portable_python' -Force; Remove-Item 'python.zip' -Force"
) else (
    echo [0/5] Portable Python 3.11 already present.
)

REM ── Step 1: Check venv version, rebuild if wrong ───────────────────────
if exist "venv\Scripts\python.exe" (
    for /f "tokens=*" %%v in ('venv\Scripts\python.exe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2^>nul') do set VENV_VER=%%v
    if not "!VENV_VER!"=="3.11" (
        echo [1/5] Removing stale venv ^(Python !VENV_VER! detected, need 3.11^)...
        rmdir /s /q venv
    )
)

setlocal enabledelayedexpansion
if not exist "venv" (
    echo [1/5] Creating virtual environment from Portable Python 3.11...
    portable_python\tools\python.exe -m venv venv
) else (
    echo [1/5] Virtual environment already exists.
)
endlocal

REM ── Step 2: Activate and install dependencies ──────────────────────────
echo [2/5] Activating and installing python dependencies...
call venv\Scripts\activate.bat
python -m pip install --upgrade pip --quiet

echo Installing llama-cpp-python with CUDA support...
set CMAKE_ARGS=-DGGML_CUDA=on
python -m pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu122 --prefer-binary

echo Installing remaining app dependencies...
pip install -r requirements.txt

REM ── Step 3: Bundle CUDA DLLs ───────────────────────────────────────────
echo [3/5] Checking CUDA DLLs...
if not exist "bin" mkdir bin

REM Try to find CUDA Toolkit and copy runtime DLLs
set CUDA_BIN=
if defined CUDA_PATH (
    if exist "%CUDA_PATH%\bin\cudart64_12.dll" set CUDA_BIN=%CUDA_PATH%\bin
)
if not defined CUDA_BIN (
    for %%V in (v12.6 v12.5 v12.4 v12.3 v12.2 v12.1 v11.8) do (
        if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%V\bin\cudart64_12.dll" (
            set CUDA_BIN=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%V\bin
        )
    )
)

if defined CUDA_BIN (
    echo        Found CUDA at: %CUDA_BIN%
    for %%D in (cudart64_12.dll cublas64_12.dll cublasLt64_12.dll) do (
        if exist "%CUDA_BIN%\%%D" (
            copy /Y "%CUDA_BIN%\%%D" bin\ >nul
            echo        Copied: %%D
        )
    )
) else (
    echo        WARNING: CUDA Toolkit not found. GPU acceleration for ctranslate2 may be limited.
)

REM ── Step 4: Download FFmpeg ────────────────────────────────────────────
if not exist "bin\ffmpeg.exe" (
    echo.
    echo [4/5] Downloading portable FFmpeg...
    powershell -Command "Invoke-WebRequest -Uri 'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip' -OutFile 'ffmpeg.zip'; Expand-Archive -Path 'ffmpeg.zip' -DestinationPath 'ffmpeg_temp' -Force; Copy-Item 'ffmpeg_temp\*\bin\ffmpeg.exe' -Destination 'bin\ffmpeg.exe'; Copy-Item 'ffmpeg_temp\*\bin\ffprobe.exe' -Destination 'bin\ffprobe.exe'; Remove-Item 'ffmpeg.zip'; Remove-Item 'ffmpeg_temp' -Recurse"
) else (
    echo.
    echo [4/5] FFmpeg already installed in bin\ folder.
)

echo.
echo [5/5] Setup complete!
echo ========================================================
echo Starting Blaze ASR...
start venv\Scripts\pythonw.exe app.py
exit
