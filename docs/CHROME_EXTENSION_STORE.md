# Blaze ASR Chrome Extension — Local Test & Chrome Web Store Guide

The `extension/` directory is a **zero-build Manifest V3 extension** designed to pair with your local **Blaze ASR** desktop app via Chrome Native Messaging (`com.blazeasr.native`)—zero open HTTP ports, zero cloud servers, zero API fees.

---

## 1. Local Testing Right Now (Load Unpacked — 60 Seconds)

1. Open **`chrome://extensions`** in Chrome, Edge, or Brave.
2. Enable **Developer mode** (top right).
3. Click **Load unpacked** and select the **`extension/`** folder inside your Blaze ASR repository.
4. Copy the 32-character **Extension ID** shown on the card (or click the Blaze ASR toolbar icon to open the Side Panel and click **Copy ID**).
5. Connect Blaze ASR (pick either option):
   - **In GUI:** Open Blaze Voice-to-Text → **`⚙ → 🌐 Connect Chrome Extension…`** → paste the Extension ID → click **OK**.
   - **In Terminal:**
     ```powershell
     .\venv\Scripts\python.exe app.py --register-chrome <YOUR_32_CHAR_EXTENSION_ID>
     ```
6. Click **Reconnect to Blaze ASR** in the Chrome Side Panel. Chrome now silently wakes Blaze ASR's headless local GPU backend on click and clears VRAM automatically when idle or closed.

---

## 2. Packaging & Submitting to the Chrome Web Store

### Step A — Create Clean Upload ZIP
Run from the Blaze ASR repo root (excludes any local `com.blazeasr.native.json` generated during dev testing):

```powershell
if (Test-Path BlazeASR-Chrome-Extension.zip) { Remove-Item BlazeASR-Chrome-Extension.zip -Force }
Compress-Archive -Path `
  extension\manifest.json, `
  extension\background.js, `
  extension\audio_wav.js, `
  extension\pcm_worklet.js, `
  extension\sidepanel.html, `
  extension\sidepanel.css, `
  extension\sidepanel.js, `
  extension\icons `
  -DestinationPath BlazeASR-Chrome-Extension.zip
```

### Step B — Chrome Web Store Permission Justifications (Copy/Paste)
Google's Manifest V3 reviewer form asks why each permission is requested. Use these exact justifications:

- **`sidePanel`:** Hosts the persistent Voice-to-Text Record/Pause/Paste side panel so recording does not terminate when the user clicks into a webpage text box.
- **`nativeMessaging`:** Communicates strictly over local OS stdio with the user's locally installed Blaze ASR desktop application (`com.blazeasr.native`) to run offline GPU/CPU speech recognition without cloud APIs or network servers.
- **`activeTab` & `scripting`:** Injects the user's dictated plain text into the currently focused `<input>`, `<textarea>`, or `contenteditable` field when the user explicitly clicks **Paste into Page**.
- **`optional_host_permissions` (`http://*/*`, `https://*/*`):** Strictly optional; only requested if the user clicks **Enable All-Tabs Paste** so they can switch browser tabs while keeping the Side Panel open and insert text in one click.
- **`storage`:** Stores the user's local UI preference (`autoClearAfterPaste`) inside `chrome.storage.local`.
- **Remote code:** *No remote code is used.* All JavaScript executes locally from the packaged extension bundle.

### Step C — Privacy Policy Summary (For CWS Privacy Tab)
> **Blaze ASR — Local GPU Voice-to-Text** does **not** collect, store, sell, or transmit any user data, audio, transcripts, browsing history, or telemetry to any external server or third party. Microphone audio is captured only when the user clicks **Record** and is transmitted exclusively over local OS stdio (`nativeMessaging`) to the user's own Blaze ASR installation on the same computer. All speech recognition runs 100% offline.

### Step D — Lock In Your Permanent Store Extension ID
Once you upload the draft ZIP in the Chrome Web Store Developer Dashboard, Google immediately assigns your permanent 32-character Extension ID. You can pre-register that ID (alongside your local dev ID) so end users who install from the Chrome Web Store connect in 1 click!
