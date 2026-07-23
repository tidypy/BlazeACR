# Blaze ASR

Blaze ASR is a fully portable, high-performance transcription desktop application. It is the fastest GPU Transcriber GUI on earth, requiring absolutely zero system configuration, Path modification, or pre-installed CUDA toolkits. 

## 🚀 Quick Start (Recommended for End Users)

If you just want to run the application, you do not need to download or clone this entire repository. Instead, follow these simple steps:

1. **Download the Release:**
   Go to the **Releases** page on this GitHub repository and download the latest `BlazeASR-Windows.zip`.
2. **Extract the ZIP:**
   Extract the contents of the downloaded ZIP file to a folder of your choice (e.g., your Documents folder).
3. **Run the App:**
   Open the extracted folder and double-click **`BlazeASR.exe`**. 
4. **Create a Desktop Shortcut (Recommended):**
   - Right-click **`BlazeASR.exe`** inside the folder.
   - On Windows 11, select **Show more options**, then hover over **Send to** and click **Desktop (create shortcut)**.
   - On Windows 10, hover over **Send to** and click **Desktop (create shortcut)**.
   - You can now launch Blaze ASR directly from your Desktop at any time!

---

## 🛠️ Run from Source (For Developers & Linux/Mac Users)

If you want to run the application from the source code, modify it, or run it on Linux/macOS:

1. Clone or download this repository.
2. Ensure you have FFmpeg installed on your system if you are on Linux or Mac (e.g., `sudo apt install ffmpeg` or `brew install ffmpeg`). Windows users do not need to install it manually.
3. **On Windows:** Double-click **`INSTALL_AND_RUN.bat`** at the root directory. This script handles setting up a portable virtual environment, downloading Python dependencies, fetching PyTorch CUDA binaries, and copying required FFmpeg codecs.
4. **On Linux/Mac:** Run `bash install_and_run.sh` from the terminal.
5. For subsequent launches, double-click **`RUN_BlazeASR.bat`** on Windows, or just run `source venv/bin/activate && python app.py` on Linux/Mac.

---

## Why is the installation so large?

If you have used lightweight Whisper apps (like Buzz or Whisper.cpp wrappers), you might be surprised by the size of this application.

Those lightweight apps use **C++ binaries** (like `whisper.cpp`) with zero dependencies. They are incredibly small (~50 MB) but they are rigid: they only support standard Whisper models converted to specific formats (like GGUF/GGML).

**Blaze ASR uses PyTorch and Python natively.** 
We bundle the entire PyTorch library (which contains the heavy NVIDIA CUDA and cuDNN driver libraries) directly into the app. 

**Why we made this trade-off:**
1. **Flexibility & Future-Proofing:** By having the full Python/PyTorch engine installed natively, the app isn't locked into standard Whisper. It has the foundational architecture required to run cutting-edge, complex Hugging Face models—such as Conformer-LLM hybrids (like Cohere Transcribe) or models that output diarization, timestamps, and emotion classification simultaneously (like SoulX-Transcriber). 
2. **True Portability:** PyTorch brings its own CUDA kernels. This means the user does not have to spend hours installing NVIDIA Developer Toolkits, cuDNN libraries, or configuring system paths. It works on any Windows NVIDIA machine out-of-the-box.
3. **Maximum Speed:** The native CUDA optimizations (via CTranslate2) utilized here offer blazing-fast GPU transcription speeds that are very difficult to achieve cleanly in other lightweight cross-platform wrappers.
