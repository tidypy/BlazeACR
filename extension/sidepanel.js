// Blaze ASR — Manifest V3 Side Panel Controller (Native Messaging + Record/Pause + Smart DOM Paste)

const NATIVE_HOST_NAME = "com.blazeasr.native";

const el = {
  statusBadge: document.getElementById("statusBadge"),
  statusText: document.getElementById("statusText"),
  setupCard: document.getElementById("setupCard"),
  setupError: document.getElementById("setupError"),
  extIdCode: document.getElementById("extIdCode"),
  btnCopyId: document.getElementById("btnCopyId"),
  btnReconnect: document.getElementById("btnReconnect"),
  btnRecord: document.getElementById("btnRecord"),
  btnPaste: document.getElementById("btnPaste"),
  btnClear: document.getElementById("btnClear"),
  btnCopy: document.getElementById("btnCopy"),
  btnGrantSites: document.getElementById("btnGrantSites"),
  meterWrap: document.getElementById("meterWrap"),
  meterFill: document.getElementById("meterFill"),
  heldText: document.getElementById("heldText"),
  wordCount: document.getElementById("wordCount"),
  toast: document.getElementById("toast"),
  modelSelect: document.getElementById("modelSelect"),
  vramSelect: document.getElementById("vramSelect"),
  langSelect: document.getElementById("langSelect"),
  btnFreeVram: document.getElementById("btnFreeVram"),
  chkAutoClear: document.getElementById("chkAutoClear"),
  deviceLabel: document.getElementById("deviceLabel"),
};

let port = null;
let connected = false;
let reqSeq = 1;
const pendingReqs = new Map();
let timerInterval = null;

const recorder = new BlazeWavRecorder((level) => {
  el.meterFill.style.width = `${Math.round(level * 100)}%`;
});

el.extIdCode.textContent = chrome.runtime.id;

function setStatus(kind, text) {
  el.statusBadge.className = `badge badge-${kind}`;
  el.statusText.textContent = text;
}

function showToast(msg, isError = false) {
  el.toast.textContent = msg;
  el.toast.classList.toggle("error-text", isError);
  el.toast.classList.toggle("muted", !isError);
}

function updateHeldUi() {
  const txt = el.heldText.value.trim();
  const words = txt ? txt.split(/\s+/).length : 0;
  el.wordCount.textContent = `${words} ${words === 1 ? "word" : "words"}`;
  const hasText = words > 0;
  el.btnPaste.disabled = !hasText && !recorder.isRecording;
  el.btnCopy.disabled = !hasText;
  el.btnClear.disabled = !hasText || recorder.isRecording;
}

// ── Native Messaging Transport ─────────────────────────────────────────────
function connectNative() {
  if (port) {
    try {
      port.disconnect();
    } catch (_) {}
    port = null;
  }

  connected = false;
  setStatus("busy", "Waking Blaze…");
  el.setupError.textContent = "";

  try {
    port = chrome.runtime.connectNative(NATIVE_HOST_NAME);
  } catch (err) {
    onDisconnected(String(err));
    return;
  }

  port.onMessage.addListener((msg) => {
    const id = msg && msg.id;
    if (id !== undefined && pendingReqs.has(id)) {
      const { resolve } = pendingReqs.get(id);
      pendingReqs.delete(id);
      resolve(msg);
    }
  });

  port.onDisconnect.addListener(() => {
    const errMsg = chrome.runtime.lastError ? chrome.runtime.lastError.message : "Disconnected";
    onDisconnected(errMsg);
  });

  sendNative({ action: "ping" })
    .then((res) => {
      if (!res || !res.ok) {
        onDisconnected((res && res.error) || "Ping failed");
        return;
      }
      connected = true;
      el.setupCard.classList.add("hidden");
      syncHostState(res);
      showToast("Connected silently to local Blaze ASR.");
    })
    .catch((err) => onDisconnected(String(err)));
}

function onDisconnected(reason) {
  connected = false;
  port = null;
  for (const { reject } of pendingReqs.values()) {
    reject(new Error(reason || "Native host disconnected"));
  }
  pendingReqs.clear();
  setStatus("err", "Not connected");
  el.setupCard.classList.remove("hidden");
  el.setupError.textContent = reason ? `Host message: ${reason}` : "";
}

function sendNative(payload) {
  return new Promise((resolve, reject) => {
    if (!port) {
      reject(new Error("Blaze ASR native host is not connected."));
      return;
    }
    const id = reqSeq++;
    pendingReqs.set(id, { resolve, reject });
    try {
      port.postMessage({ ...payload, id });
    } catch (err) {
      pendingReqs.delete(id);
      reject(err);
    }
  });
}

function syncHostState(res) {
  el.deviceLabel.textContent = res.device_label || "Local";
  el.vramSelect.value = res.vram_policy || "idle_5m";
  el.langSelect.value = res.language || "auto";
  el.btnFreeVram.disabled = !res.vram_warm;

  if (Array.isArray(res.models)) {
    el.modelSelect.innerHTML = "";
    if (res.models.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No models installed in Blaze ASR";
      el.modelSelect.appendChild(opt);
    } else {
      for (const m of res.models) {
        const opt = document.createElement("option");
        opt.value = `${m.engine}::${m.name}`;
        opt.textContent = `${m.short} (${m.size_label})`;
        if (m.engine === res.engine && m.name === res.model) {
          opt.selected = true;
        }
        el.modelSelect.appendChild(opt);
      }
    }
  }

  if (!recorder.isRecording) {
    setStatus(res.vram_warm ? "warm" : "muted", res.vram_warm ? "VRAM Warm" : "Ready (0 VRAM)");
  }
}

// ── Record / Pause Flow ────────────────────────────────────────────────────
async function toggleRecordPause() {
  if (!connected) {
    connectNative();
    return;
  }

  if (!recorder.isRecording) {
    try {
      await recorder.start();
    } catch (err) {
      showToast(`Microphone error: ${err.message || err}`, true);
      return;
    }

    // Parallel Wake-While-Speaking: warm small VTT model while user talks!
    sendNative({ action: "warmup" }).catch(() => {});

    el.btnRecord.classList.add("recording");
    el.btnRecord.textContent = "⏸ Pause (0:00)";
    el.meterWrap.classList.remove("hidden");
    el.meterFill.style.width = "0%";
    setStatus("rec", "Recording…");
    showToast("Listening… click ⏸ Pause when finished.");
    updateHeldUi();

    timerInterval = setInterval(() => {
      const s = Math.floor(recorder.elapsedSeconds);
      const mm = Math.floor(s / 60);
      const ss = String(s % 60).padStart(2, "0");
      el.btnRecord.textContent = `⏸ Pause (${mm}:${ss})`;
    }, 200);
  } else {
    await pauseAndTranscribe(false);
  }
}

async function pauseAndTranscribe(pasteWhenDone) {
  if (timerInterval) {
    clearInterval(timerInterval);
    timerInterval = null;
  }

  el.btnRecord.classList.remove("recording");
  el.btnRecord.disabled = true;
  el.btnRecord.textContent = "⏳ Transcribing…";
  el.meterWrap.classList.add("hidden");
  setStatus("busy", "Transcribing…");

  try {
    const wavBase64 = await recorder.pauseAndExportWavBase64();
    if (!wavBase64) {
      showToast("Recording too short — try speaking a bit longer.");
      setStatus("muted", "Ready");
      return;
    }

    const res = await sendNative({
      action: "transcribe",
      wav_base64: wavBase64,
      language: el.langSelect.value || "auto",
    });

    if (!res.ok) {
      showToast(res.error || "Transcription failed", true);
      setStatus("err", "ASR Error");
      return;
    }

    const piece = (res.text || "").trim();
    if (piece) {
      const existing = el.heldText.value.trim();
      el.heldText.value = existing ? `${existing} ${piece}` : piece;
      showToast(`✓ Transcribed in ${res.latency_ms} ms (${res.model_short || "local"})`);
    } else {
      showToast("No speech detected.");
    }

    el.btnFreeVram.disabled = !res.vram_warm;
    setStatus(res.vram_warm ? "warm" : "muted", res.vram_warm ? "VRAM Warm" : "VRAM Cleared");
    updateHeldUi();

    if (pasteWhenDone && el.heldText.value.trim()) {
      await pasteIntoActiveTab();
    }
  } catch (err) {
    showToast(`Error: ${err.message || err}`, true);
    setStatus("err", "Error");
  } finally {
    el.btnRecord.disabled = false;
    el.btnRecord.textContent = "🔴 Record";
    updateHeldUi();
  }
}

// ── Smart Active-Tab Plain-Text Injection ──────────────────────────────────
function injectedInsertPlainText(plainText) {
  function findDeepActiveElement(doc) {
    let active = doc && doc.activeElement;
    while (active) {
      if (active.shadowRoot && active.shadowRoot.activeElement) {
        active = active.shadowRoot.activeElement;
        continue;
      }
      if (active.tagName === "IFRAME") {
        try {
          if (active.contentDocument && active.contentDocument.activeElement) {
            active = active.contentDocument.activeElement;
            continue;
          }
        } catch (_) {
          break;
        }
      }
      break;
    }
    return active;
  }

  const target = findDeepActiveElement(document);
  if (!target) return { ok: false, reason: "no_active_element" };

  const tag = (target.tagName || "").toUpperCase();
  const isTextInput =
    tag === "TEXTAREA" ||
    (tag === "INPUT" &&
      !["BUTTON", "SUBMIT", "RESET", "CHECKBOX", "RADIO", "FILE", "IMAGE", "RANGE", "COLOR"].includes(
        (target.type || "text").toUpperCase()
      ));

  if (isTextInput && !target.readOnly && !target.disabled) {
    target.focus();
    const start = typeof target.selectionStart === "number" ? target.selectionStart : target.value.length;
    const end = typeof target.selectionEnd === "number" ? target.selectionEnd : target.value.length;
    const nextVal = target.value.slice(0, start) + plainText + target.value.slice(end);

    // Use native prototype setter so React / Vue / Angular controlled inputs receive state updates
    const proto = tag === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
    if (setter) {
      setter.call(target, nextVal);
    } else {
      target.value = nextVal;
    }
    const caret = start + plainText.length;
    try {
      target.setSelectionRange(caret, caret);
    } catch (_) {}
    target.dispatchEvent(new InputEvent("input", { bubbles: true, data: plainText, inputType: "insertText" }));
    target.dispatchEvent(new Event("change", { bubbles: true }));
    return { ok: true, mode: "input" };
  }

  if (target.isContentEditable) {
    target.focus();
    if (document.execCommand && document.execCommand("insertText", false, plainText)) {
      return { ok: true, mode: "contenteditable" };
    }
    const sel = window.getSelection();
    if (sel && sel.rangeCount > 0) {
      const range = sel.getRangeAt(0);
      range.deleteContents();
      const node = document.createTextNode(plainText);
      range.insertNode(node);
      range.setStartAfter(node);
      range.collapse(true);
      sel.removeAllRanges();
      sel.addRange(range);
      target.dispatchEvent(new InputEvent("input", { bubbles: true, data: plainText, inputType: "insertText" }));
      return { ok: true, mode: "selection" };
    }
  }

  return { ok: false, reason: "no_editable_focus" };
}

async function pasteIntoActiveTab() {
  if (recorder.isRecording) {
    await pauseAndTranscribe(true);
    return;
  }

  const text = el.heldText.value.trim();
  if (!text) return;

  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab || !tab.id) throw new Error("No active tab");

    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: injectedInsertPlainText,
      args: [text],
    });

    const outcome = results && results[0] && results[0].result;
    if (outcome && outcome.ok) {
      showToast(`✓ Inserted plain text into page (${outcome.mode}).`);
      if (el.chkAutoClear.checked) {
        el.heldText.value = "";
        updateHeldUi();
      }
      return;
    }

    // Fallback: copy cleanly to clipboard if no text box was focused (e.g., canvas editor / Google Docs)
    await navigator.clipboard.writeText(text);
    showToast("Copied plain text — click inside any text box and press Ctrl+V.");
  } catch (err) {
    await navigator.clipboard.writeText(text).catch(() => {});
    const msg = String(err && err.message ? err.message : err);
    if (msg.includes("Cannot access") || msg.includes("permission")) {
      showToast("Copied to clipboard (click 'Enable All-Tabs Paste' for 1-click insertion across tabs).");
    } else {
      showToast("Copied plain text — press Ctrl+V to paste.");
    }
  }
}

// ── Optional All-Tabs Host Permission Helper ───────────────────────────────
async function refreshSitePermissionUi() {
  if (!chrome.permissions) return;
  const granted = await chrome.permissions.contains({ origins: ["http://*/*", "https://*/*"] });
  if (granted) {
    el.btnGrantSites.textContent = "✓ All-Tabs Paste Enabled";
    el.btnGrantSites.disabled = true;
  }
}

// ── Event Bindings ─────────────────────────────────────────────────────────
el.btnRecord.addEventListener("click", toggleRecordPause);
el.btnPaste.addEventListener("click", pasteIntoActiveTab);
el.btnClear.addEventListener("click", () => {
  el.heldText.value = "";
  updateHeldUi();
  showToast("Cleared.");
});
el.btnCopy.addEventListener("click", async () => {
  const txt = el.heldText.value.trim();
  if (!txt) return;
  await navigator.clipboard.writeText(txt);
  showToast("✓ Copied plain text to clipboard.");
});
el.heldText.addEventListener("input", updateHeldUi);

el.btnCopyId.addEventListener("click", async () => {
  await navigator.clipboard.writeText(chrome.runtime.id);
  showToast("✓ Copied Extension ID.");
});
el.btnReconnect.addEventListener("click", connectNative);

el.btnGrantSites.addEventListener("click", async () => {
  const ok = await chrome.permissions.request({ origins: ["http://*/*", "https://*/*"] });
  if (ok) {
    refreshSitePermissionUi();
    showToast("✓ 1-click paste enabled across all web tabs.");
  }
});

el.modelSelect.addEventListener("change", async () => {
  const val = el.modelSelect.value;
  if (!val || !val.includes("::")) return;
  const [engine, model] = val.split("::");
  setStatus("busy", "Switching model…");
  const res = await sendNative({ action: "set_model", engine, model }).catch((e) => ({ ok: false, error: String(e) }));
  if (res.ok) {
    syncHostState(res);
    showToast(`Switched Voice-to-Text model to ${res.model_short}.`);
  } else {
    showToast(res.error || "Model switch failed", true);
  }
});

el.vramSelect.addEventListener("change", async () => {
  const res = await sendNative({ action: "set_vram_policy", policy: el.vramSelect.value }).catch((e) => ({
    ok: false,
    error: String(e),
  }));
  if (res.ok) {
    syncHostState(res);
    showToast("Updated VRAM behavior.");
  }
});

el.langSelect.addEventListener("change", async () => {
  const res = await sendNative({ action: "set_language", language: el.langSelect.value }).catch(() => null);
  if (res && res.ok) showToast(`Language set to ${el.langSelect.value}.`);
});

el.btnFreeVram.addEventListener("click", async () => {
  const res = await sendNative({ action: "free_vram" }).catch(() => null);
  if (res && res.ok) {
    syncHostState(res);
    showToast("✓ GPU VRAM freed (0 MB).");
  }
});

chrome.storage.local.get({ autoClearAfterPaste: true }, (items) => {
  el.chkAutoClear.checked = Boolean(items.autoClearAfterPaste);
});
el.chkAutoClear.addEventListener("change", () => {
  chrome.storage.local.set({ autoClearAfterPaste: el.chkAutoClear.checked });
});

// Initialize
updateHeldUi();
refreshSitePermissionUi();
connectNative();
