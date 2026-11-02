# Blaze ASR

**Blaze ASR** is a free and open-source (FOSS), ultra-low-memory, GPU-accelerated desktop transcription and post-analysis application—engineered to be **the fastest local Whisper & GGUF ASR desktop pipeline on the planet**. Built on native **PySide6 (Qt6)**, **CTranslate2 (`faster-whisper`)**, and a bundled **CrispASR (`GGUF`)** C++/CUDA engine, it runs completely inside its own self-contained folder—requiring **zero PyTorch bloat, zero Electron RAM tax, zero system `PATH` changes, zero Windows Registry edits, zero `~/.cache` leaks, and zero pre-installed CUDA toolkits**.

---

## ⚡ Performance & Memory Benchmarks

By eliminating the multi-gigabyte PyTorch runtime, streaming audio in **64 KB native `f32le` chunks**, and executing fused C++/CUDA kernels with INT8/FP16 quantization, Blaze ASR delivers **4x–8x faster throughput** while using **50%–70% less RAM and VRAM** than standard Whisper implementations:

### Engine Speed, VRAM & Accuracy Matrix

| Engine & Model | Approx. VRAM | Throughput (`RTFx`) | 1 Hour of Audio Transcribed In | Accuracy (`WER`) |
| :--- | :---: | :---: | :---: | :---: |
| **Faster-Whisper (`Tiny`)** | **`~600 MB`** | **`~82.6x RTFx`** | **`~43 sec`** *(0.73s / min)* | `6.65%` |
| **Faster-Whisper (`Base`)** | **`~800 MB`** | **`~68.2x RTFx`** | **`~53 sec`** *(0.88s / min)* | `~5–7%` |
| **Cohere Q8 (`GGUF` + Diarization)** | **`~1.8 GB`** | **`~27.9x RTFx`** | **`~2 min 09 sec`** | `16.08%` *(2,620-file LibriSpeech)* |
| **Cohere F16 (`GGUF` + Diarization)** | **`~3.0 GB`** | **`~18.5x RTFx`** | **`~3 min 14 sec`** | `~5.00%` |
| **Faster-Whisper (`Large-v3`)** | **`~3.5 GB`** *(or `<2.2 GB` INT8)* | **`~15.0x RTFx`** | **`~4 min 00 sec`** | **SOTA (Broadcast Grade)** |

### Why Blaze ASR Uses Less RAM & Runs Faster

| Bottleneck | Standard Whisper / Electron GUIs | Blaze ASR Architecture |
| :--- | :--- | :--- |
| **ML Runtime Footprint** | `2.5–4.5 GB+` Python `torch` / `torchaudio` overhead | **`0 MB` PyTorch overhead** — pure C++ `CTranslate2` & native `crispasr` CUDA |
| **Audio Decode RAM** | Decodes full `int16` buffer + copies `float32` array (`2x` RAM spike) | **50% less peak decode RAM** via streaming `64 KB` native `f32le` pipes |
| **UI Framework RAM** | `400–900 MB` idle Chromium / Electron renderer | **`~65–110 MB` idle** native C++ Qt6 (`PySide6`) + `<10 ms` launch |
| **Batch Queue Overhead** | Reloads multi-GB model weights per file | **Single-load VRAM persistence** (`0s` reload across 100+ queued files) |
| **Tight VRAM Resilience** | Crashes with `CUDA out of memory` | **Auto OOM step-down** (`float16` → `int8_float16` → `int8` → `cpu`) |
| **Post-Analysis Insights** | Heavy LLM SDKs or cloud-locked pipelines | **`~0.8s–2.8s`** stdlib HTTPS (`gemini-3.5-flash-lite` / NIM / Fireworks / Local) |

---

## ✨ Key Features

- **Dual Local GPU ASR Engines**
  - **Faster Whisper (`CTranslate2`):** Ultra-fast INT8 / FP16 GPU inference (up to **82.6x RTFx**) with automatic CUDA OOM step-down (`float16` → `int8_float16` → `int8` → `cpu`) so long jobs never crash on tight VRAM.
  - **Cohere / GGUF ASR (`CrispASR`):** Native C++/CUDA inference for `.gguf` speech models (**Cohere Transcribe**, **NVIDIA Parakeet**, Whisper GGUF) with optional **Speaker Diarization**, millisecond JSON segment timestamps (`-oj`), and character-proportional duration interpolation for untimed outputs.
- **Bulk File & Recursive Folder Batch Queue**
  - Drag and drop multiple files or entire nested directories onto the drop zone, or use **`+ Add Files…`**, **`📁 Add Folder…`**, and **`✕ Clear`**.
  - Keeps GPU models warm in VRAM across the entire queue with per-file fault isolation (one corrupt file never aborts a multi-hour batch).
- **Instant Cancel + Save-on-Cancel (`_PARTIAL`)**
  - Cancelling mid-run immediately terminates active `ffmpeg` / `crispasr` subprocesses and writes all completed segments to `<filename>_PARTIAL.<ext>` so progress is never lost.
- **6 Output Formats + `<10 MB` Ingestion Guard**
  - Export any combination of **`.srt`**, **`.vtt`**, **`.vtt.txt`** *(timestamped WebVTT saved with a `.txt` extension for AI/CRM apps that reject `.vtt` uploads)*, **`.txt`** *(clean untimed prose)*, **`.md`** *(structured Markdown with metadata header)*, and **`.json`** *(typed `blaze_asr_transcript_v1` segment schema)*.
  - Speaker-aware **Timestamp Grouping** (`None`, `1s`, `5s`, `10s`, `30s`, `60s`, `120s`, `30m`) merges consecutive phrases within each window without ever merging across speaker turns.
  - Every output writer automatically splits marathon transcripts into `<10 MB` parts (`_part_001_of_N`) for downstream RAG, LLM, and document-upload compatibility.
- **Validated Bring Your Own Model (`BYOM...`)**
  - Point Blaze ASR to external CTranslate2 model directories or `.gguf` ASR weights anywhere on disk without duplicating multi-gigabyte files. Incompatible formats (e.g., raw PyTorch `.safetensors` or text-only LLMs) are caught upfront with actionable guidance.
- **Enterprise Dark & Light Mode Toggle (`☀️ Light` / `🌙 Dark`)**
  - Switch instantaneously between GitHub Primer Dark (`#0d1117`) and clean, high-contrast Light (`#f6f8fa` / `#ffffff`) themes directly from the header bar. Theme preference persists in portable `settings.ini` and styles the main workspace, drag-and-drop queue, and all dialogs uniformly.
- **Post-Transcription BYOK AI Insights, In-App Reader & Built-In MCP Server**
  - **100% Immutable Raw Transcripts + In-App Viewer:** Raw ASR outputs are never altered by an LLM. When **`✨ AI Insights`** is enabled, Blaze ASR writes separate `<stem>_insights.md` and `<stem>_insights.json` (`blaze_asr_insights_v1`) files containing an executive summary, speaker intentions, key topics/claims, and action items—with automatic map-reduce chunking for marathon recordings and an integrated **`✨ View Insights`** Markdown reader (`📋 Copy Insights`, `📄 Open .md File`, `📂 Open Folder`).
  - **Zero Extra Dependencies, Auto-Healing Gemini & OS-Encrypted Keys:** Uses Python's standard library over HTTPS with built-in presets for **Google Gemini** (`✨ 1-Click Google Gemini Setup` + `📋 Paste & Verify` supporting both `AIza…` and `AQ.…` auth keys, cURL snippet key extraction, Vertex AI Express Mode routing, and automatic `gemini-3.5-flash-lite` model failover), **Fireworks.ai**, **NVIDIA NIM** (Nemotron / Llama), **OpenAI**, **Custom OpenAI-Compatible Endpoints**, and **Local Ollama / LM Studio** (no API key required). Saved keys are encrypted at rest via Windows OS **DPAPI** (`CryptProtectData`), sent strictly in TLS request headers, and scrubbed from logs/errors.
  - **1-Click Local MCP Bridge (`--mcp-server`):** Click **`🔌 1-Click Connect MCP`** inside `🔑 BYOK…` to auto-register `list_local_models`, `read_transcript_bundle`, and `transcribe_media` into **Google Antigravity**, **Google Gemini CLI**, **Claude Desktop**, and **Cursor** (or **`📋 Copy MCP JSON`** for other clients) with zero exposed API keys.

---

## 🚀 Quick Start (1-Click Launch)

### Option A — Windows Portable Release ZIP (End Users)
End users do not need Python, Git, FFmpeg, or the NVIDIA CUDA Toolkit installed:
1. Download **`BlazeASR-Windows.zip`** from the **Releases** page and extract it anywhere.
2. Double-click **`BlazeASR.exe`**.
3. Click **`⬇ Download`** to fetch a model (or **`BYOM...`** to link an existing local model), drop your audio/video files or folder onto the window, and press **`GO`**.

### Option B — Run from Source (Windows & Linux / macOS)
Clone or download this repository, then click/run **one file** for your OS:

- **Windows:** Double-click **`Run_Windows_BlazeASR.bat`**
  - *First launch:* Automatically downloads an isolated NuGet Python 3.11 runtime (`portable_python/`), builds `venv/`, installs dependencies, provisions `bin/ffmpeg.exe` + CUDA runtime DLLs, stamps a **`Blaze ASR` shortcut with `logo.ico`** in the folder and on your Desktop, and launches Blaze ASR.
  - *Every launch after:* Click the branded **`Blaze ASR`** shortcut (or `Run_Windows_BlazeASR.bat`) to launch silently in `<10 ms` with zero console window.
  - *Repair environment (optional):* Run `Run_Windows_BlazeASR.bat /repair` from a terminal to rebuild `venv/` and refresh shortcuts cleanly.
- **Linux / macOS:** Run **`./run_linux_blazeASR.sh`** *(ensure `ffmpeg` is installed via `apt` or `brew`)*
  - *First launch:* Creates `venv/`, installs lean dependencies, and generates a branded `Blaze_ASR.desktop` launcher on Linux.
  - *Every launch after:* Launches Blaze ASR directly. Pass `./run_linux_blazeASR.sh --repair` to rebuild `venv/`.

---

## 📦 Maintainer Release Build (`--onedir`)

Compiler scripts live in `scripts/` so the root folder stays clean for users. Blaze ASR uses a fast-launching PyInstaller `--onedir` configuration (`scripts/BlazeASR.spec`) so `BlazeASR.exe` starts instantaneously without unpacking hundreds of megabytes to `%TEMP%`:

```powershell
# Windows: build dist\BlazeASR\BlazeASR.exe and package BlazeASR-Windows.zip
.\scripts\build.ps1

# Force fresh venv recreation and DLL refresh
.\scripts\build.ps1 -Repair
```

```bash
# Linux / macOS: build dist/BlazeASR/BlazeASR and package BlazeASR-Linux.zip
bash scripts/build.sh
```

---

## 🔌 Model Context Protocol (`--mcp-server`) Integration

Blaze ASR includes a zero-dependency JSON-RPC 2.0 stdio MCP server so local AI clients (Claude Desktop, Cursor, Antigravity, etc.) can list local ASR models, transcribe media files on your GPU, or inspect structured `.json` transcripts and `_insights.json` bundles:

```json
{
  "mcpServers": {
    "blaze-asr": {
      "command": "C:/Path/To/BlazeASR/BlazeASR.exe",
      "args": ["--mcp-server"]
    }
  }
}
```

*(When running from source, set `"command"` to `"C:/Path/To/BlazeASR/venv/Scripts/python.exe"` and `"args"` to `["C:/Path/To/BlazeASR/app.py", "--mcp-server"]`.)*

---

## 📂 Clean Repository Layout

```text
BlazeASR/
├── Run_Windows_BlazeASR.bat # Windows 1-click setup & silent daily launcher (/repair supported)
├── run_linux_blazeASR.sh    # Linux/macOS 1-click setup & launcher (--repair supported)
├── app.py                   # Main PySide6 GUI, batch workers, BYOK client & MCP server
├── requirements.txt         # Lean runtime Python dependencies
├── logo.ico                 # Application window & executable icon
├── scripts/
│   ├── build.ps1           # Windows maintainer release builder (--onedir + zip)
│   ├── build.sh            # Linux/macOS maintainer release builder
│   └── BlazeASR.spec       # Portable PyInstaller --onedir build specification
├── docs/                   # Engineering changelogs, roadmap & design assets
├── Sample Audio/           # Sample audio recordings for quick verification
├── bin/                    # Sandboxed ffmpeg, ffprobe, crispasr & CUDA 12 DLLs
├── models/
│   ├── faster/             # CTranslate2 Faster-Whisper model directories
│   └── gguf/               # Quantized/FP16 .gguf ASR models (Cohere, Parakeet, Whisper)
├── .cache/                 # Portable HuggingFace & CrispASR auxiliary cache
└── logs/
    └── debug.log           # Bounded rotating log (5 MB x 3 backups)
```

---

## 📄 License

Released under the [MIT License](LICENSE).
