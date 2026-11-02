@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
TITLE Blaze ASR

set "PS_EXE=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if not exist "!PS_EXE!" set "PS_EXE=powershell"

set "REPAIR_MODE=0"
if /i "%~1"=="/repair" set "REPAIR_MODE=1"
if /i "%~1"=="--repair" set "REPAIR_MODE=1"
if /i "%~1"=="/shortcut-only" (
    call :create_shortcuts
    endlocal
    exit /b 0
)

REM -- Instant Silent Fast-Path (0 console wait once installed) ----------------
if "!REPAIR_MODE!"=="0" (
    if exist "venv\Scripts\pythonw.exe" (
        if exist "venv\Lib\site-packages\faster_whisper" (
            if exist "venv\Lib\site-packages\PySide6" (
                if exist "bin\ffmpeg.exe" (
                    if not exist "Blaze ASR.lnk" call :create_shortcuts
                    start "" "%~dp0venv\Scripts\pythonw.exe" "%~dp0app.py"
                    endlocal
                    exit /b 0
                )
            )
        )
    )
)

echo ========================================================
echo        Blaze ASR - Portable Environment ^& Launcher
echo ========================================================
echo.

if "!REPAIR_MODE!"=="1" (
    echo [REPAIR] /repair flag detected - rebuilding virtual environment...
    if exist "venv" rmdir /s /q "venv"
    if exist "Blaze ASR.lnk" del /f /q "Blaze ASR.lnk"
)

REM -- Step 0: Download Portable Python 3.11 (only if needed to create venv) ---
if not exist "venv\Scripts\python.exe" (
    if not exist "portable_python\tools\python.exe" (
        echo [0/4] Downloading Portable Python 3.11.9...
        "!PS_EXE!" -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://www.nuget.org/api/v2/package/python/3.11.9' -OutFile 'python.zip'; Expand-Archive -Path 'python.zip' -DestinationPath 'portable_python' -Force; Remove-Item 'python.zip' -Force"
        if errorlevel 1 (
            echo ERROR: Failed to download Portable Python 3.11.
            pause
            exit /b 1
        )
    ) else (
        echo [0/4] Portable Python 3.11 already present.
    )
)

REM -- Step 1: Verify existing venv version (preserve healthy 3.11 venv!) ------
set "VENV_VER="
if exist "venv\Scripts\python.exe" (
    for /f "tokens=*" %%v in ('"venv\Scripts\python.exe" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2^>nul') do set "VENV_VER=%%v"
    if not "!VENV_VER!"=="3.11" (
        echo [1/4] Replacing incompatible venv ^(detected Python "!VENV_VER!", need 3.11^)...
        rmdir /s /q "venv"
    ) else (
        echo [1/4] Healthy Python 3.11 virtual environment found - keeping it.
    )
)

if not exist "venv\Scripts\python.exe" (
    if not exist "portable_python\tools\python.exe" (
        echo [0/4] Downloading Portable Python 3.11.9...
        "!PS_EXE!" -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://www.nuget.org/api/v2/package/python/3.11.9' -OutFile 'python.zip'; Expand-Archive -Path 'python.zip' -DestinationPath 'portable_python' -Force; Remove-Item 'python.zip' -Force"
    )
    echo [1/4] Creating virtual environment from Portable Python 3.11...
    "portable_python\tools\python.exe" -m venv venv
)

REM -- Step 2: Check core imports; skip pip install if already healthy ---------
set "DEPS_OK=0"
if "!REPAIR_MODE!"=="0" (
    "venv\Scripts\python.exe" -c "import PySide6, faster_whisper, soundfile, huggingface_hub, numpy" >nul 2>&1
    if not errorlevel 1 set "DEPS_OK=1"
)

if "!DEPS_OK!"=="1" (
    echo [2/4] Core Python packages verified ^(offline-ready, skipping pip install^).
    echo       ^(Tip: run "Run_Windows_BlazeASR.bat /repair" to force reinstall^)
) else (
    echo [2/4] Installing required Python packages into venv...
    "venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
    "venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo ERROR: Package installation failed. Check internet connection and try again.
        pause
        exit /b 1
    )
)

REM -- Step 3: Ensure bin\ has CUDA runtime DLLs and FFmpeg --------------------
if not exist "bin" mkdir "bin"

if not exist "bin\cudart64_*.dll" (
    echo [3/4] Checking system for CUDA runtime DLLs...
    set "CUDA_BIN="
    if defined CUDA_PATH (
        if exist "%CUDA_PATH%\bin\cudart64_12.dll" set "CUDA_BIN=%CUDA_PATH%\bin"
    )
    if not defined CUDA_BIN (
        for %%V in (v12.6 v12.5 v12.4 v12.3 v12.2 v12.1 v11.8) do (
            if not defined CUDA_BIN (
                if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%V\bin\cudart64_*.dll" (
                    set "CUDA_BIN=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%V\bin"
                )
            )
        )
    )
    if defined CUDA_BIN (
        echo        Copying CUDA runtime DLLs from !CUDA_BIN!...
        copy /Y "!CUDA_BIN!\cudart64_*.dll" "bin\" >nul 2>&1
        copy /Y "!CUDA_BIN!\cublas64_*.dll" "bin\" >nul 2>&1
        copy /Y "!CUDA_BIN!\cublasLt64_*.dll" "bin\" >nul 2>&1
    ) else (
        echo        NOTE: CUDA Toolkit not found on host; CPU fallback remains available.
    )
) else (
    echo [3/4] Bundled CUDA runtime DLLs already present in bin\.
)

if not exist "bin\ffmpeg.exe" (
    echo [4/4] Downloading portable FFmpeg into bin\...
    "!PS_EXE!" -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip' -OutFile 'ffmpeg.zip'; Expand-Archive -Path 'ffmpeg.zip' -DestinationPath 'ffmpeg_temp' -Force; Copy-Item 'ffmpeg_temp\*\bin\ffmpeg.exe' -Destination 'bin\ffmpeg.exe' -Force; Copy-Item 'ffmpeg_temp\*\bin\ffprobe.exe' -Destination 'bin\ffprobe.exe' -Force; Remove-Item 'ffmpeg.zip' -Force; Remove-Item 'ffmpeg_temp' -Recurse -Force"
) else (
    echo [4/4] Portable FFmpeg already present in bin\.
)

if not exist "bin\crispasr.exe" (
    echo       NOTE: bin\crispasr.exe not found ^(only needed for GGUF / Cohere models^).
)

echo Creating branded Blaze ASR shortcuts ^(folder + Desktop^)...
call :create_shortcuts

echo.
echo ========================================================
echo Launching Blaze ASR...
start "" "%~dp0venv\Scripts\pythonw.exe" "%~dp0app.py"
endlocal
exit /b 0

:create_shortcuts
"!PS_EXE!" -NoProfile -ExecutionPolicy Bypass -Command "$ws = New-Object -ComObject WScript.Shell; $dir = (Get-Location).Path; $q = [char]34; $targets = @((Join-Path $dir 'Blaze ASR.lnk')); $desk = [Environment]::GetFolderPath('Desktop'); if ($desk -and (Test-Path $desk)) { $targets += (Join-Path $desk 'Blaze ASR.lnk') }; foreach ($lnk in $targets) { try { $s = $ws.CreateShortcut($lnk); $s.TargetPath = (Join-Path $dir 'venv\Scripts\pythonw.exe'); $s.Arguments = $q + (Join-Path $dir 'app.py') + $q; $s.WorkingDirectory = $dir; $s.IconLocation = (Join-Path $dir 'logo.ico') + ',0'; $s.Description = 'Launch Blaze ASR'; $s.Save() } catch {} }"
exit /b 0
