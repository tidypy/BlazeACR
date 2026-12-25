# scripts/build.ps1 — Blaze ASR Maintainer Release Builder (--onedir fast-launch distribution)
# Creates a self-contained portable folder & zip with bundled CUDA, FFmpeg, CrispASR, and dependencies.
# Preserves healthy Python 3.11 venv by default (pass -Repair to recreate venv).
param(
    [switch]$Repair
)

$ErrorActionPreference = "Stop"
Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process -Force
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -Path $RepoRoot

Write-Host ""
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "       Blaze ASR - Portable Build Pipeline" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""

# -- Step 0: Download Portable Python 3.11 -----------------------------------
if (!(Test-Path -Path "portable_python\tools\python.exe")) {
    Write-Host "[0/6] Downloading Portable Python 3.11..." -ForegroundColor Green
    if (Test-Path -Path "python.zip") { Remove-Item "python.zip" -Force }
    Invoke-WebRequest -Uri "https://www.nuget.org/api/v2/package/python/3.11.9" -OutFile "python.zip"
    Write-Host "       Extracting Python..." -ForegroundColor Yellow
    Expand-Archive -Path "python.zip" -DestinationPath "portable_python" -Force
    Remove-Item "python.zip" -Force
    Write-Host "       Python 3.11 ready." -ForegroundColor Green
} else {
    Write-Host "[0/6] Portable Python 3.11 already present." -ForegroundColor Green
}

# -- Step 1: Clean build artifacts and verify venv ---------------------------
Write-Host "[1/6] Cleaning previous PyInstaller build/dist folders..." -ForegroundColor Yellow
if (Test-Path -Path "build") { Remove-Item "build" -Recurse -Force }
if (Test-Path -Path "dist") { Remove-Item "dist" -Recurse -Force }

$recreateVenv = $true
if ($Repair -and (Test-Path -Path "venv")) {
    Write-Host "       -Repair specified: removing existing venv..." -ForegroundColor Yellow
    Remove-Item "venv" -Recurse -Force
} elseif (Test-Path -Path "venv\Scripts\python.exe") {
    $venvVer = (& .\venv\Scripts\python.exe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null)
    if ($venvVer -eq "3.11") {
        Write-Host "       Healthy Python 3.11 virtual environment detected — keeping it." -ForegroundColor Green
        $recreateVenv = $false
    } else {
        Write-Host "       Removing incompatible venv (Python '$venvVer' detected, need 3.11)..." -ForegroundColor Yellow
        Remove-Item "venv" -Recurse -Force
    }
}

if ($recreateVenv) {
    Write-Host "       Creating virtual environment from Portable Python 3.11..." -ForegroundColor Green
    & .\portable_python\tools\python.exe -m venv venv
}

# -- Step 2: Install / verify Python dependencies ----------------------------
Write-Host "[2/6] Verifying Python dependencies & PyInstaller..." -ForegroundColor Green
& .\venv\Scripts\python.exe -m pip install --upgrade pip --quiet
& .\venv\Scripts\python.exe -m pip install -r requirements.txt
& .\venv\Scripts\python.exe -m pip install pyinstaller

# -- Step 3: Bundle CUDA DLLs + FFmpeg into bin/ -----------------------------
Write-Host "[3/6] Checking CUDA runtime DLLs and FFmpeg in bin/ ..." -ForegroundColor Green
New-Item -ItemType Directory -Force -Path "bin" | Out-Null

$existingCudaDll = Get-ChildItem -Path "bin\cudart64_*.dll" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($existingCudaDll -and !$Repair) {
    Write-Host "       CUDA runtime DLLs already present in bin/ ($($existingCudaDll.Name))." -ForegroundColor Green
} else {
    $cudaPaths = @()
    if (![string]::IsNullOrWhiteSpace($env:CUDA_PATH)) {
        $cudaPaths += (Join-Path $env:CUDA_PATH "bin")
    }
    $cudaPaths += @(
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
        if ($p -and (Test-Path (Join-Path $p "cudart64_*.dll"))) {
            $cudaBin = $p
            Write-Host "       Found CUDA Toolkit at: $p" -ForegroundColor Yellow
            break
        }
    }

    if ($cudaBin) {
        foreach ($pattern in @("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll")) {
            $found = Get-ChildItem -Path $cudaBin -Filter $pattern -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($found) {
                Copy-Item $found.FullName -Destination "bin\" -Force
                Write-Host "       Copied: $($found.Name)" -ForegroundColor Yellow
            } else {
                Write-Host "       WARNING: $pattern not found in $cudaBin" -ForegroundColor Red
            }
        }
    } else {
        Write-Host "       WARNING: CUDA Toolkit not found on this machine and no cudart64 DLL in bin/." -ForegroundColor Red
    }
}

if (!(Test-Path -Path "bin\ffmpeg.exe")) {
    Write-Host "[4/6] Downloading portable FFmpeg..." -ForegroundColor Yellow
    Invoke-WebRequest -Uri "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip" -OutFile "ffmpeg.zip"
    Expand-Archive -Path "ffmpeg.zip" -DestinationPath "ffmpeg_temp" -Force
    Copy-Item "ffmpeg_temp\*\bin\ffmpeg.exe" -Destination "bin\ffmpeg.exe" -Force
    Copy-Item "ffmpeg_temp\*\bin\ffprobe.exe" -Destination "bin\ffprobe.exe" -Force
    Remove-Item "ffmpeg.zip" -Force
    Remove-Item "ffmpeg_temp" -Recurse -Force
    Write-Host "       FFmpeg bundled." -ForegroundColor Green
} else {
    Write-Host "[4/6] FFmpeg already present in bin/." -ForegroundColor Green
}

if (!(Test-Path -Path "bin\crispasr.exe")) {
    Write-Host "       NOTE: bin\crispasr.exe not found — GGUF engine requires crispasr.exe in bin/." -ForegroundColor Yellow
}

# -- Step 5: Build with PyInstaller (--onedir via scripts/BlazeASR.spec) -----
Write-Host "[5/6] Building portable BlazeASR folder via PyInstaller (scripts\BlazeASR.spec)..." -ForegroundColor Green
& .\venv\Scripts\pyinstaller.exe --noconfirm scripts\BlazeASR.spec
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed with exit code $LASTEXITCODE"
}
if (Test-Path -Path "build") { Remove-Item "build" -Recurse -Force }

# Prepare empty portable folders & 1-click Voice-to-Text launcher next to BlazeASR.exe
New-Item -ItemType Directory -Force -Path "dist\BlazeASR\models\faster" | Out-Null
New-Item -ItemType Directory -Force -Path "dist\BlazeASR\models\gguf" | Out-Null
New-Item -ItemType Directory -Force -Path "dist\BlazeASR\logs" | Out-Null
Set-Content -Path "dist\BlazeASR\Launch-blaze-voice-to-text.bat" -Value "@echo off`r`nstart `"`" `"%~dp0BlazeASR.exe`" --voice-to-text`r`n" -Encoding ASCII

# -- Step 6: Package portable folder into BlazeASR-Windows.zip ---------------
Write-Host "[6/6] Packaging dist\BlazeASR into BlazeASR-Windows.zip..." -ForegroundColor Green
if (Test-Path "BlazeASR-Windows.zip") { Remove-Item "BlazeASR-Windows.zip" -Force }
Compress-Archive -Path "dist\BlazeASR" -DestinationPath "BlazeASR-Windows.zip" -Force

Write-Host ""
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  Build Complete! Release: BlazeASR-Windows.zip" -ForegroundColor Cyan
Write-Host "  Executable: dist\BlazeASR\BlazeASR.exe" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""
