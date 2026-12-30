// Blaze ASR v2.0 — Hybrid 1-Click Instant Dictate Service Worker
// • Default: Standalone In-Browser Mode (WebGPU/WASM SIMD — zero desktop install!)
// • Optional: Desktop Turbo Mode (com.blazeasr.native — CUDA Parakeet 0.6B/1.1B)

const NATIVE_HOST_NAME = "com.blazeasr.native";

const DEFAULT_SETTINGS = {
  engineMode: "browser",                            // "browser" (default) | "desktop" (optional)
  browserModel: "onnx-community/whisper-tiny.en",   // ~39 MB quantized ONNX cached in browser
  browserModelReady: false,
  vramPolicy: "idle_5m",                            // "idle_5m" | "idle_15m" | "after_paste" | "pinned"
  flushMode: "live_vad",                            // "live_vad" (Option A) | "on_stop" (Option B)
  silenceMs: 700,
  chimeEnabled: true,
  autoSpace: true,
  autoEnter: false,
  language: "auto",
  micGranted: false,
};

let nativePort = null;
let nativeReqSeq = 1;
const nativePending = new Map();

let isRecording = false;
let activeTabId = null;
let creatingOffscreen = null;
let recTimer = null;
let recStartedAt = 0;

// ── Icon & Badge State (Grey when inactive, Color + red REC when active) ──
function setToolbarState(recording) {
  isRecording = recording;
  const suffix = recording ? "" : "_gray";
  chrome.action.setIcon({
    path: {
      16: `icons/icon16${suffix}.png`,
      32: `icons/icon32${suffix}.png`,
      48: `icons/icon48${suffix}.png`,
      128: `icons/icon128${suffix}.png`,
    },
  }).catch(() => {});

  if (recording) {
    chrome.action.setBadgeText({ text: "REC" }).catch(() => {});
    chrome.action.setBadgeBackgroundColor({ color: "#da3633" }).catch(() => {});
    chrome.action.setTitle({ title: "Blaze ASR: Recording… Click to stop" }).catch(() => {});
  } else {
    chrome.action.setBadgeText({ text: "" }).catch(() => {});
    chrome.action.setTitle({ title: "Click to start/stop Blaze ASR Voice Typing (Alt+Shift+V)" }).catch(() => {});
  }
}

function getSettings() {
  return new Promise((resolve) => {
    chrome.storage.local.get(DEFAULT_SETTINGS, (items) => resolve({ ...DEFAULT_SETTINGS, ...items }));
  });
}

// ── Optional Desktop Turbo Native Messaging Helper ─────────────────────────
function ensureNativePort() {
  if (nativePort) return nativePort;
  nativePort = chrome.runtime.connectNative(NATIVE_HOST_NAME);
  nativePort.onMessage.addListener((msg) => {
    const id = msg && msg.id;
    if (id !== undefined && nativePending.has(id)) {
      const { resolve } = nativePending.get(id);
      nativePending.delete(id);
      resolve(msg);
    }
  });
  nativePort.onDisconnect.addListener(() => {
    const errMsg = chrome.runtime.lastError ? chrome.runtime.lastError.message : "Disconnected";
    nativePort = null;
    for (const { reject } of nativePending.values()) reject(new Error(errMsg));
    nativePending.clear();
  });
  return nativePort;
}

function sendNative(payload) {
  return new Promise((resolve, reject) => {
    let port;
    try {
      port = ensureNativePort();
    } catch (err) {
      reject(err);
      return;
    }
    const id = nativeReqSeq++;
    nativePending.set(id, { resolve, reject });
    try {
      port.postMessage({ ...payload, id });
    } catch (err) {
      nativePending.delete(id);
      reject(err);
    }
  });
}

// ── Offscreen Document Lifecycle ───────────────────────────────────────────
let offscreenReadyPromise = null;
let resolveOffscreenReady = null;

async function ensureOffscreenDocument() {
  const existing = await chrome.runtime.getContexts({ contextTypes: ["OFFSCREEN_DOCUMENT"] });
  if (existing && existing.length > 0) return;

  if (creatingOffscreen) {
    await creatingOffscreen;
    return;
  }

  // Handshake promise so we never sendMessage() before offscreen.js finishes parsing ES modules!
  offscreenReadyPromise = new Promise((resolve) => {
    resolveOffscreenReady = resolve;
    setTimeout(resolve, 4000); // safety fallback
  });

  creatingOffscreen = chrome.offscreen.createDocument({
    url: "offscreen.html",
    reasons: ["USER_MEDIA", "AUDIO_PLAYBACK"],
    justification: "Run local WebGPU/WASM speech recognition, capture microphone audio, and play start/stop chimes.",
  });
  try {
    await creatingOffscreen;
    await offscreenReadyPromise;
  } finally {
    creatingOffscreen = null;
  }
}

async function sendToOffscreen(payload, retries = 3) {
  await ensureOffscreenDocument();
  let lastErr = null;
  for (let i = 0; i < retries; i++) {
    try {
      const res = await chrome.runtime.sendMessage({ target: "offscreen", ...payload });
      if (res !== undefined) return res;
      lastErr = new Error("Offscreen audio engine did not respond yet.");
    } catch (err) {
      lastErr = err;
    }
    await new Promise((r) => setTimeout(r, 180));
  }
  return { ok: false, error: lastErr ? String(lastErr.message || lastErr) : "Offscreen engine unavailable." };
}

let idleOffscreenTimer = null;

function clearIdleOffscreenTimer() {
  if (idleOffscreenTimer) {
    clearTimeout(idleOffscreenTimer);
    idleOffscreenTimer = null;
  }
}

async function scheduleOffscreenIdleClose() {
  clearIdleOffscreenTimer();
  const settings = await getSettings();
  if (settings.vramPolicy === "pinned") return;
  const delayMs =
    settings.vramPolicy === "after_paste"
      ? 1500
      : settings.vramPolicy === "idle_15m"
        ? 900000
        : 300000;
  idleOffscreenTimer = setTimeout(async () => {
    if (isRecording) return;
    try {
      const existing = await chrome.runtime.getContexts({ contextTypes: ["OFFSCREEN_DOCUMENT"] });
      if (existing && existing.length > 0) {
        await chrome.offscreen.closeDocument();
      }
    } catch (_) {}
  }, delayMs);
}

// ── In-Page Floating Pill & Text Insertion ─────────────────────────────────
async function sendToTabPill(tabId, msg) {
  if (!tabId) return null;
  try {
    return await chrome.tabs.sendMessage(tabId, msg);
  } catch (_) {
    return null;
  }
}

async function injectPillIntoTab(tabId) {
  if (!tabId) return false;
  try {
    await chrome.scripting.executeScript({ target: { tabId }, files: ["content_pill.js"] });
    return true;
  } catch (_) {
    return false;
  }
}

function startElapsedTicker() {
  stopElapsedTicker();
  recStartedAt = Date.now();
  recTimer = setInterval(() => {
    if (!isRecording || !activeTabId) return;
    const sec = Math.floor((Date.now() - recStartedAt) / 1000);
    sendToTabPill(activeTabId, { type: "PILL_UPDATE", elapsedSec: sec, state: "recording" });
  }, 500);
}

function stopElapsedTicker() {
  if (recTimer) {
    clearInterval(recTimer);
    recTimer = null;
  }
}

async function deliverTextToActiveTab(text, latencyMs, isFinal, settings) {
  const piece = String(text || "").trim();
  if (!piece || !activeTabId) return;
  const insertText = settings.autoSpace ? `${piece} ` : piece;
  await injectPillIntoTab(activeTabId);
  await sendToTabPill(activeTabId, {
    type: "PILL_INSERT_TEXT",
    text: insertText,
    latencyMs: latencyMs || 0,
    pressEnter: Boolean(isFinal && settings.autoEnter),
  });
}

// ── Core Start / Stop Dictation Flow ───────────────────────────────────────
async function startDictation(tab) {
  clearIdleOffscreenTimer();
  const settings = await getSettings();
  activeTabId = (tab && tab.id) || null;
  const tabUrl = String((tab && tab.url) || "");

  // Guard restricted browser pages (chrome://, Chrome Web Store, etc.) where extensions cannot inject
  if (/^(chrome|edge|brave|about|chrome-extension):\/\//i.test(tabUrl) || tabUrl.includes("chromewebstore.google.com")) {
    chrome.tabs.create({ url: chrome.runtime.getURL("options.html") });
    return;
  }

  if (settings.engineMode === "desktop") {
    try {
      const ping = await sendNative({ action: "ping" });
      if (!ping || !ping.ok) throw new Error((ping && ping.error) || "Desktop host unavailable");
    } catch (_) {
      setToolbarState(false);
      chrome.action.setBadgeText({ text: "!" }).catch(() => {});
      chrome.action.setBadgeBackgroundColor({ color: "#d29922" }).catch(() => {});
      chrome.action.setTitle({
        title: "Blaze Desktop model unavailable — switch to In-Browser model or reconnect",
      }).catch(() => {});
      if (activeTabId) {
        const injected = await injectPillIntoTab(activeTabId);
        if (injected) {
          await sendToTabPill(activeTabId, {
            type: "PILL_DESKTOP_OFFLINE",
            message: "Desktop offline",
          });
          return;
        }
      }
      chrome.tabs.create({ url: chrome.runtime.getURL("options.html") });
      return;
    }
    sendNative({ action: "warmup" }).catch(() => {});
  }

  if (activeTabId) {
    await injectPillIntoTab(activeTabId);
    await sendToTabPill(activeTabId, {
      type: "PILL_SHOW",
      flushMode: settings.flushMode,
      browserModel: settings.browserModel,
      engineMode: settings.engineMode,
      state: "recording",
      elapsedSec: 0,
    });
  }

  const res = await sendToOffscreen({
    type: "OFFSCREEN_START",
    settings,
  });

  if (!res || !res.ok) {
    const msg = String((res && res.error) || "Audio start failed");
    if (activeTabId) await sendToTabPill(activeTabId, { type: "PILL_ERROR", message: msg });
    setToolbarState(false);
    if (/permission|notallowed|dismissed|denied/i.test(msg)) {
      await chrome.storage.local.set({ micGranted: false });
      chrome.tabs.create({ url: chrome.runtime.getURL("options.html") });
    }
    return;
  }

  setToolbarState(true);
  startElapsedTicker();
}

async function stopDictation() {
  stopElapsedTicker();
  setToolbarState(false);

  if (activeTabId) {
    await sendToTabPill(activeTabId, { type: "PILL_UPDATE", state: "flushing" });
  }

  try {
    // Wait for offscreen to flush & transcribe final phrase BEFORE hiding pill or scheduling idle close!
    await sendToOffscreen({ type: "OFFSCREEN_STOP" }, 2);
  } catch (_) {}

  setTimeout(() => {
    if (!isRecording) {
      if (activeTabId) sendToTabPill(activeTabId, { type: "PILL_HIDE" });
      scheduleOffscreenIdleClose();
    }
  }, 900);
}

// ── Desktop Turbo Chunk Forwarding ─────────────────────────────────────────
async function handleDesktopWavChunk(wavBase64, isFinal) {
  const settings = await getSettings();
  if (activeTabId) await sendToTabPill(activeTabId, { type: "PILL_UPDATE", state: "transcribing" });

  try {
    const res = await sendNative({
      action: "transcribe",
      wav_base64: wavBase64,
      language: settings.language || "auto",
    });
    if (!res || !res.ok) {
      if (activeTabId) {
        await sendToTabPill(activeTabId, {
          type: "PILL_ERROR",
          message: (res && res.error) || "Transcription failed",
        });
      }
      return;
    }
    await deliverTextToActiveTab(res.text, res.latency_ms, isFinal, settings);
    if (activeTabId && isRecording) {
      await sendToTabPill(activeTabId, { type: "PILL_UPDATE", state: "recording" });
    }
  } catch (err) {
    if (activeTabId) {
      await sendToTabPill(activeTabId, { type: "PILL_ERROR", message: String(err.message || err) });
    }
  }
}

// ── Event Listeners ────────────────────────────────────────────────────────
chrome.action.onClicked.addListener(async (tab) => {
  if (isRecording) await stopDictation();
  else await startDictation(tab);
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg) return false;

  if (msg.type === "OFFSCREEN_READY") {
    if (resolveOffscreenReady) {
      resolveOffscreenReady();
      resolveOffscreenReady = null;
    }
    return false;
  }

  if (msg.type === "OFFSCREEN_WAV_CHUNK") {
    handleDesktopWavChunk(msg.wavBase64, Boolean(msg.isFinal))
      .then(() => sendResponse({ ok: true }))
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }

  if (msg.type === "OFFSCREEN_TEXT_RESULT") {
    getSettings().then(async (settings) => {
      if (!msg.ok) {
        if (activeTabId) {
          await sendToTabPill(activeTabId, { type: "PILL_ERROR", message: msg.error || "ASR Error" });
        }
        return;
      }
      await deliverTextToActiveTab(msg.text, msg.latencyMs, msg.isFinal, settings);
      if (activeTabId && isRecording) {
        await sendToTabPill(activeTabId, { type: "PILL_UPDATE", state: "recording" });
      }
    });
    return false;
  }

  if (msg.type === "OFFSCREEN_STATUS") {
    if (activeTabId && msg.state === "transcribing") {
      getSettings().then((s) => {
        const isParakeet =
          s.engineMode === "browser" && String(s.browserModel || "").toLowerCase().includes("parakeet");
        sendToTabPill(activeTabId, {
          type: "PILL_UPDATE",
          state: "transcribing",
          label: isParakeet ? "Processing (~3s)…" : "Processing…",
        });
      });
    }
    return false;
  }

  if (msg.type === "PILL_OPEN_OPTIONS") {
    chrome.tabs.create({ url: chrome.runtime.getURL("options.html") });
    return false;
  }

  if (msg.type === "OFFSCREEN_LEVEL") {
    if (activeTabId && isRecording) {
      sendToTabPill(activeTabId, { type: "PILL_LEVEL", level: msg.level || 0 });
    }
    return false;
  }

  if (msg.type === "PILL_STOP_CLICKED") {
    stopDictation().then(() => sendResponse({ ok: true }));
    return true;
  }

  if (msg.type === "PILL_SWITCH_TO_BROWSER") {
    chrome.storage.local.set({ engineMode: "browser" }, async () => {
      setToolbarState(false);
      const tab = (_sender && _sender.tab) || (activeTabId ? { id: activeTabId, url: "" } : null);
      if (tab) await startDictation(tab);
      sendResponse({ ok: true });
    });
    return true;
  }

  if (msg.type === "PILL_RETRY_DESKTOP") {
    setToolbarState(false);
    const tab = (_sender && _sender.tab) || (activeTabId ? { id: activeTabId, url: "" } : null);
    Promise.resolve(tab ? startDictation(tab) : null).then(() => sendResponse({ ok: true }));
    return true;
  }

  if (msg.type === "PRELOAD_BROWSER_MODEL") {
    sendToOffscreen({ type: "OFFSCREEN_PRELOAD_MODEL", modelId: msg.modelId })
      .then((res) => sendResponse(res))
      .catch((e) => sendResponse({ ok: false, error: String(e && e.message ? e.message : e) }));
    return true;
  }

  if (msg.type === "UNLOAD_BROWSER_MODEL") {
    chrome.runtime.sendMessage({ target: "offscreen", type: "OFFSCREEN_UNLOAD_MODEL" })
      .then(() => sendResponse({ ok: true }))
      .catch(() => sendResponse({ ok: true }));
    return true;
  }

  if (msg.type === "NATIVE_PROXY") {
    sendNative(msg.payload || {})
      .then((res) => sendResponse(res))
      .catch((e) => sendResponse({ ok: false, error: String(e.message || e) }));
    return true;
  }

  return false;
});

chrome.runtime.onInstalled.addListener((details) => {
  setToolbarState(false);
  if (details.reason === "install") {
    // Open standalone full-tab Options page (never embedded inside chrome://extensions)
    chrome.tabs.create({ url: chrome.runtime.getURL("options.html") });
  }
});

chrome.runtime.onStartup.addListener(() => {
  setToolbarState(false);
});

setToolbarState(false);
