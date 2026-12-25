@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
TITLE Blaze Voice-to-Text

set "PS_EXE=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if not exist "!PS_EXE!" set "PS_EXE=powershell"

set "REPAIR_MODE=0"
if /i "%~1"=="/repair" set "REPAIR_MODE=1"
if /i "%~1"=="--repair" set "REPAIR_MODE=1"

REM -- Instant Silent Fast-Path (<10 ms, 0 console window once installed) ------
if "!REPAIR_MODE!"=="0" (
    if exist "venv\Scripts\pythonw.exe" (
        if exist "venv\Lib\site-packages\faster_whisper" (
            if exist "venv\Lib\site-packages\PySide6" (
                if exist "bin\ffmpeg.exe" (
                    if not exist "Blaze Voice-to-Text.lnk" call :create_vtt_shortcut
                    start "" "%~dp0venv\Scripts\pythonw.exe" "%~dp0app.py" --voice-to-text
                    endlocal
                    exit /b 0
                )
            )
        )
    )
)

echo ========================================================
echo    Blaze ASR - Voice-to-Text Portable Setup ^& Launcher
echo ========================================================
echo.

if "!REPAIR_MODE!"=="1" (
    echo [REPAIR] /repair flag detected - rebuilding virtual environment...
    if exist "venv" rmdir /s /q "venv"
    if exist "Blaze Voice-to-Text.lnk" del /f /q "Blaze Voice-to-Text.lnk"
)

if not exist "venv\Scripts\python.exe" (
    if not exist "portable_python\tools\python.exe" (
        echo [0/4] Downloading Portable Python 3.11.9...
        "!PS_EXE!" -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://www.nuget.org/api/v2/package/python/3.11.9' -OutFile 'python.zip'; Expand-Archive -Path 'python.zip' -DestinationPath 'portable_python' -Force; Remove-Item 'python.zip' -Force"
        if errorlevel 1 (
            echo ERROR: Failed to download Portable Python 3.11.
            pause
            exit /b 1
        )
    )
    echo [1/4] Creating virtual environment from Portable Python 3.11...
    "portable_python\tools\python.exe" -m venv venv
)

set "DEPS_OK=0"
if "!REPAIR_MODE!"=="0" (
    "venv\Scripts\python.exe" -c "import PySide6, faster_whisper, soundfile, huggingface_hub, numpy" >nul 2>&1
    if not errorlevel 1 set "DEPS_OK=1"
)

if "!DEPS_OK!"=="0" (
    echo [2/4] Installing required Python packages into venv...
    "venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
    "venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo ERROR: Package installation failed. Check internet connection and try again.
        pause
        exit /b 1
    )
)

if not exist "bin" mkdir "bin"
if not exist "bin\cudart64_*.dll" (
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
        copy /Y "!CUDA_BIN!\cudart64_*.dll" "bin\" >nul 2>&1
        copy /Y "!CUDA_BIN!\cublas64_*.dll" "bin\" >nul 2>&1
        copy /Y "!CUDA_BIN!\cublasLt64_*.dll" "bin\" >nul 2>&1
    )
)

if not exist "bin\ffmpeg.exe" (
    echo [4/4] Downloading portable FFmpeg into bin\...
    "!PS_EXE!" -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip' -OutFile 'ffmpeg.zip'; Expand-Archive -Path 'ffmpeg.zip' -DestinationPath 'ffmpeg_temp' -Force; Copy-Item 'ffmpeg_temp\*\bin\ffmpeg.exe' -Destination 'bin\ffmpeg.exe' -Force; Copy-Item 'ffmpeg_temp\*\bin\ffprobe.exe' -Destination 'bin\ffprobe.exe' -Force; Remove-Item 'ffmpeg.zip' -Force; Remove-Item 'ffmpeg_temp' -Recurse -Force"
)

call :create_vtt_shortcut
echo Launching Blaze Voice-to-Text...
start "" "%~dp0venv\Scripts\pythonw.exe" "%~dp0app.py" --voice-to-text
endlocal
exit /b 0

:create_vtt_shortcut
"!PS_EXE!" -NoProfile -ExecutionPolicy Bypass -Command "$ws = New-Object -ComObject WScript.Shell; $dir = (Get-Location).Path; $q = [char]34; $lnk = Join-Path $dir 'Blaze Voice-to-Text.lnk'; try { $s = $ws.CreateShortcut($lnk); $s.TargetPath = (Join-Path $dir 'venv\Scripts\pythonw.exe'); $s.Arguments = $q + (Join-Path $dir 'app.py') + $q + ' --voice-to-text'; $s.WorkingDirectory = $dir; $s.IconLocation = (Join-Path $dir 'logo.ico') + ',0'; $s.Description = 'Launch Blaze Voice-to-Text Floating Bar'; $s.Save() } catch {}"
exit /b 0
