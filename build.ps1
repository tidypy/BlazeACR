# build.ps1 — BlazeASR Portable Build Pipeline
# Creates a fully self-contained .exe with bundled CUDA, FFmpeg, and all dependencies.
# No system Python, no PATH dependencies, no user intervention required.
Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process -Force

Write-Host ""
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "       Blaze ASR - Portable Build Pipeline" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""

# -- Step 0: Download Portable Python 3.11 --------------------------------
if (!(Test-Path -Path "portable_python\tools\python.exe")) {
    Write-Host '[0/7] Downloading Portable Python 3.11...' -ForegroundColor Green
    if (Test-Path -Path "python.zip") { Remove-Item "python.zip" -Force }
    Invoke-WebRequest -Uri "https://www.nuget.org/api/v2/package/python/3.11.9" -OutFile "python.zip"
    Write-Host '       Extracting Python...' -ForegroundColor Yellow
    Expand-Archive -Path "python.zip" -DestinationPath "portable_python" -Force
    Remove-Item "python.zip" -Force
    Write-Host '       Python 3.11 ready.' -ForegroundColor Green
} else {
    Write-Host '[0/7] Portable Python 3.11 already present.' -ForegroundColor Green
}

# -- Step 1: Clean build artifacts and check venv ----------------------------
Write-Host "[1/6] Cleaning up previous build artifacts..." -ForegroundColor Yellow
if (Test-Path -Path "build") { Remove-Item "build" -Recurse -Force }
if (Test-Path -Path "dist") { Remove-Item "dist" -Recurse -Force }

$recreateVenv = $true
if (Test-Path -Path "venv\Scripts\python.exe") {
    $venvVer = & .\venv\Scripts\python.exe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
    if ($venvVer -eq "3.11") {
        Write-Host '       Existing Python 3.11 virtual environment detected, keeping it.' -ForegroundColor Green
        $recreateVenv = $false
    } else {
        Write-Host "       Removing stale venv (Python $venvVer detected, need 3.11)..." -ForegroundColor Yellow
        Remove-Item "venv" -Recurse -Force
    }
}

if ($recreateVenv) {
    Write-Host '       Creating virtual environment from Portable Python 3.11...' -ForegroundColor Green
    & .\portable_python\tools\python.exe -m venv venv
}

# -- Step 2: Upgrade pip -------------------------------------
Write-Host '       Upgrading pip...' -ForegroundColor Yellow
& .\venv\Scripts\python.exe -m pip install --upgrade pip --quiet

# -- Step 3: Skipped llama-cpp-python (replaced by portable crispasr.exe engine) --
Write-Host '[3/6] Skipping llama-cpp-python (using portable crispasr.exe instead)...' -ForegroundColor Green

# -- Step 4: Install remaining requirements -------------------------------
Write-Host '[4/6] Installing application dependencies...' -ForegroundColor Green
& .\venv\Scripts\python.exe -m pip install -r requirements.txt
& .\venv\Scripts\python.exe -m pip install pyinstaller

# -- Step 5: Bundle CUDA DLLs + FFmpeg into bin/ --------------------------
Write-Host "[5/6] Bundling CUDA DLLs and FFmpeg into bin/ ..." -ForegroundColor Green
New-Item -ItemType Directory -Force -Path "bin" | Out-Null

# Auto-locate CUDA Toolkit
$cudaPaths = @(
    "$env:CUDA_PATH\bin",
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin",
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5\bin",
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin",
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin",
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2\bin",
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin",
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin"
)

$cudaBin = $null
foreach ($p in $cudaPaths) {
    if (Test-Path "$p\cudart64_*.dll") {
        $cudaBin = $p
        Write-Host "       Found CUDA Toolkit at: $p" -ForegroundColor Yellow
        break
    }
}

if ($cudaBin) {
    $dlls = @("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll")
    foreach ($pattern in $dlls) {
        $found = Get-ChildItem -Path $cudaBin -Filter $pattern -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found) {
            Copy-Item $found.FullName -Destination "bin\" -Force
            Write-Host "       Copied: $($found.Name)" -ForegroundColor Yellow
        } else {
            Write-Host "       WARNING: $pattern not found in CUDA Toolkit" -ForegroundColor Red
        }
    }
} else {
    Write-Host "       WARNING: CUDA Toolkit not found on this system." -ForegroundColor Red
    Write-Host "       The ctranslate2 engine may not have GPU support in the built .exe." -ForegroundColor Red
    Write-Host "       Install CUDA Toolkit from: https://developer.nvidia.com/cuda-toolkit" -ForegroundColor Red
}

# Download FFmpeg if not present
if (!(Test-Path -Path "bin\ffmpeg.exe")) {
    Write-Host "       Downloading portable FFmpeg..." -ForegroundColor Yellow
    Invoke-WebRequest -Uri 'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip' -OutFile 'ffmpeg.zip'
    Expand-Archive -Path 'ffmpeg.zip' -DestinationPath 'ffmpeg_temp' -Force
    Copy-Item 'ffmpeg_temp\*\bin\ffmpeg.exe' -Destination 'bin\ffmpeg.exe'
    Copy-Item 'ffmpeg_temp\*\bin\ffprobe.exe' -Destination 'bin\ffprobe.exe'
    Remove-Item 'ffmpeg.zip'
    Remove-Item 'ffmpeg_temp' -Recurse
    Write-Host "       FFmpeg bundled." -ForegroundColor Yellow
} else {
    Write-Host "       FFmpeg already present in bin/." -ForegroundColor Green
}

# -- Step 6: Build with PyInstaller ---------------------------------------
Write-Host "[6/6] Building BlazeASR.exe with PyInstaller..." -ForegroundColor Green

# Collect all DLLs in bin/ as binaries for PyInstaller
$binArgs = ""
Get-ChildItem -Path "bin\*.dll" | ForEach-Object {
    $binArgs += " --add-binary `"$($_.FullName);bin`""
}

$pyinstallerCmd = "& .\venv\Scripts\pyinstaller.exe --noconfirm --onefile --windowed --icon=logo.ico --add-data `"logo.ico;.`" --add-data `"bin;bin`" $binArgs --hidden-import=ctranslate2 --hidden-import=faster_whisper --hidden-import=soundfile --hidden-import=librosa --name `"BlazeASR`" app.py"
Invoke-Expression $pyinstallerCmd

# Package the release zip
Write-Host ""
Write-Host "Packaging into BlazeASR-Windows.zip for Release..." -ForegroundColor Green
if (Test-Path "BlazeASR-Windows.zip") { Remove-Item "BlazeASR-Windows.zip" }
Compress-Archive -Path "dist\BlazeASR.exe" -DestinationPath "BlazeASR-Windows.zip" -Force

Write-Host ""
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  Build Complete! Release: BlazeASR-Windows.zip" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""
