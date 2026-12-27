// Blaze ASR v2.0 — Hybrid Setup & Options Controller
// Supports Standalone In-Browser (WebGPU/WASM zero-install) + Optional Desktop Turbo (CUDA)

const DEFAULT_SETTINGS = {
  engineMode: "browser",
  browserModel: "onnx-community/whisper-tiny.en",
  browserModelReady: false,
  vramPolicy: "idle_5m",
  flushMode: "live_vad",
  silenceMs: 1200,
  chimeEnabled: true,
  autoSpace: true,
  autoEnter: false,
  language: "auto",
  micGranted: false,
};

const el = {
  statusBadge: document.getElementById("statusBadge"),
  statusBadgeText: document.getElementById("statusBadgeText"),
  micStatus: document.getElementById("micStatus"),
  btnEnableMic: document.getElementById("btnEnableMic"),
  tabsStatus: document.getElementById("tabsStatus"),
  btnEnableTabs: document.getElementById("btnEnableTabs"),
  browserPanel: document.getElementById("browserPanel"),
  desktopPanel: document.getElementById("desktopPanel"),
  browserModelSelect: document.getElementById("browserModelSelect"),
  btnDownloadBrowserModel: document.getElementById("btnDownloadBrowserModel"),
  btnFreeBrowserMem: document.getElementById("btnFreeBrowserMem"),
  dlProgressWrap: document.getElementById("dlProgressWrap"),
  dlProgressFill: document.getElementById("dlProgressFill"),
  dlProgressText: document.getElementById("dlProgressText"),
  nativeStatus: document.getElementById("nativeStatus"),
  btnReconnect: document.getElementById("btnReconnect"),
  btnCopyId: document.getElementById("btnCopyId"),
  setupNote: document.getElementById("setupNote"),
  extIdInline: document.getElementById("extIdInline"),
  desktopModelSelect: document.getElementById("desktopModelSelect"),
  btnFreeDesktopVram: document.getElementById("btnFreeDesktopVram"),
  cadenceRow: document.getElementById("cadenceRow"),
  silenceSlider: document.getElementById("silenceSlider"),
  silenceValue: document.getElementById("silenceValue"),
  chkChime: document.getElementById("chkChime"),
  btnTestChime: document.getElementById("btnTestChime"),
  chkAutoSpace: document.getElementById("chkAutoSpace"),
  chkAutoEnter: document.getElementById("chkAutoEnter"),
  vramSelect: document.getElementById("vramSelect"),
  langSelect: document.getElementById("langSelect"),
  toast: document.getElementById("toast"),
};

el.extIdInline.textContent = chrome.runtime.id;

function showToast(msg) {
  el.toast.textContent = msg;
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => {
    el.toast.textContent = "";
  }, 3000);
}

function playTestChime() {
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const ctx = new Ctx();
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(660, now);
    osc.frequency.exponentialRampToValueAtTime(990, now + 0.08);
    gain.gain.setValueAtTime(0.001, now);
    gain.gain.linearRampToValueAtTime(0.18, now + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.24);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.26);
    setTimeout(() => ctx.close().catch(() => {}), 380);
  } catch (_) {}
}

function nativeCall(payload) {
  return new Promise((resolve) => {
    chrome.runtime.sendMessage({ type: "NATIVE_PROXY", payload }, (res) => {
      resolve(res || { ok: false, error: "No response from background worker" });
    });
  });
}

function setBadge(kind, text) {
  el.statusBadge.className = `badge ${kind ? `badge-${kind}` : ""}`;
  el.statusBadgeText.textContent = text;
}

function updateEnginePanels(mode) {
  el.browserPanel.classList.toggle("hidden", mode !== "browser");
  el.desktopPanel.classList.toggle("hidden", mode !== "desktop");
  if (mode === "desktop") {
    refreshDesktopStatus();
  } else {
    chrome.storage.local.get({ browserModelReady: false }, (i) => {
      setBadge(i.browserModelReady ? "ok" : "", i.browserModelReady ? "Browser Ready" : "Model Not Cached");
    });
  }
}

function updateCadenceUi(mode) {
  el.cadenceRow.classList.toggle("disabled", mode !== "live_vad");
}

// ── 1-Click Mic Permission ─────────────────────────────────────────────────
async function refreshMicStatus() {
  try {
    const perm = await navigator.permissions.query({ name: "microphone" });
    if (perm.state === "granted") {
      el.micStatus.textContent = "✓ Granted — ready for 1-click dictation";
      el.btnEnableMic.textContent = "✓ Mic Enabled";
      el.btnEnableMic.disabled = true;
      chrome.storage.local.set({ micGranted: true });
      return;
    }
    if (perm.state === "denied") {
      el.micStatus.textContent = "Blocked — allow microphone in Chrome site settings";
      el.btnEnableMic.textContent = "🎙 Retry Mic";
      el.btnEnableMic.disabled = false;
      return;
    }
  } catch (_) {}
  el.micStatus.textContent = "Click once to grant microphone permission";
  el.btnEnableMic.textContent = "🎙 1-Click Enable Mic";
  el.btnEnableMic.disabled = false;
}

el.btnEnableMic.addEventListener("click", async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    for (const t of stream.getTracks()) t.stop();
    await chrome.storage.local.set({ micGranted: true });
    await refreshMicStatus();
    playTestChime();
    showToast("✓ Microphone enabled!");
  } catch (err) {
    el.micStatus.textContent = `Error: ${err.name || err.message || err}`;
  }
});

// ── Optional All-Tabs Permission ───────────────────────────────────────────
async function refreshTabsStatus() {
  if (!chrome.permissions) return;
  const ok = await chrome.permissions.contains({ origins: ["http://*/*", "https://*/*"] });
  if (ok) {
    el.tabsStatus.textContent = "✓ Enabled across all websites";
    el.btnEnableTabs.textContent = "✓ All Tabs Enabled";
    el.btnEnableTabs.disabled = true;
  }
}

el.btnEnableTabs.addEventListener("click", async () => {
  const granted = await chrome.permissions.request({ origins: ["http://*/*", "https://*/*"] });
  if (granted) {
    await refreshTabsStatus();
    showToast("✓ 1-click paste enabled across all tabs.");
  }
});

// ── Standalone In-Browser Model Download (Live Progress) ───────────────────
chrome.runtime.onMessage.addListener((msg) => {
  if (!msg || msg.type !== "OFFSCREEN_MODEL_PROGRESS") return;
  const info = msg.info || {};
  el.dlProgressWrap.classList.remove("hidden");
  if (typeof info.progress === "number") {
    const pct = Math.max(0, Math.min(100, Math.round(info.progress)));
    el.dlProgressFill.style.width = `${pct}%`;
    el.dlProgressText.textContent = `Downloading ${info.file || "model"}… ${pct}%`;
  } else if (info.status === "initiate") {
    el.dlProgressText.textContent = `Fetching ${info.file || "model weights"}…`;
  } else if (info.status === "ready") {
    el.dlProgressFill.style.width = "100%";
    el.dlProgressText.textContent = "✓ Model cached locally and ready offline!";
  }
});

el.btnDownloadBrowserModel.addEventListener("click", () => {
  const modelId = el.browserModelSelect.value;
  el.btnDownloadBrowserModel.disabled = true;
  el.btnDownloadBrowserModel.textContent = "⏳ Loading…";
  el.dlProgressWrap.classList.remove("hidden");
  el.dlProgressFill.style.width = "5%";
  el.dlProgressText.textContent = "Initializing WebGPU / WASM engine…";
  setBadge("", "Downloading…");

  chrome.runtime.sendMessage({ type: "PRELOAD_BROWSER_MODEL", modelId }, (res) => {
    el.btnDownloadBrowserModel.disabled = false;
    el.btnDownloadBrowserModel.textContent = "⬇ Download & Cache Model";
    if (!res || !res.ok) {
      el.dlProgressText.textContent = `Error: ${(res && res.error) || "Download failed"}`;
      setBadge("err", "Load Failed");
      return;
    }
    el.dlProgressFill.style.width = "100%";
    const devLabel = String(res.backend || "wasm").toUpperCase();
    el.dlProgressText.textContent = `✓ Ready offline (${devLabel}): ${res.modelId}`;
    setBadge("ok", `Ready · ${devLabel}`);
    chrome.storage.local.set({ browserModel: modelId, browserModelReady: true });
    showToast(`✓ Cached in browser (${devLabel})! Click the toolbar icon to speak.`);
  });
});

el.btnFreeBrowserMem.addEventListener("click", () => {
  chrome.runtime.sendMessage({ type: "UNLOAD_BROWSER_MODEL" }, () => {
    showToast("✓ Browser model unloaded from RAM/VRAM.");
  });
});

el.browserModelSelect.addEventListener("change", () => {
  chrome.storage.local.set({ browserModel: el.browserModelSelect.value, browserModelReady: false });
  el.dlProgressText.textContent = "Click 'Download & Cache Model' to fetch this model into browser storage.";
});

// ── Optional Desktop Turbo Host ────────────────────────────────────────────
async function refreshDesktopStatus() {
  setBadge("", "Connecting…");
  const res = await nativeCall({ action: "ping" });

  if (!res || !res.ok) {
    setBadge("err", "Desktop Offline");
    el.nativeStatus.textContent = (res && res.error) || "Blaze ASR desktop host not registered";
    el.setupNote.classList.remove("hidden");
    el.btnFreeDesktopVram.disabled = true;
    return;
  }

  setBadge("ok", res.vram_warm ? "Turbo · VRAM Warm" : "Turbo · 0 VRAM");
  el.nativeStatus.textContent = `✓ ${res.device_label || "Local"} · ${res.model_short || "Ready"}`;
  el.setupNote.classList.add("hidden");
  el.btnFreeDesktopVram.disabled = !res.vram_warm;

  el.desktopModelSelect.innerHTML = "";
  const models = Array.isArray(res.models) ? res.models : [];
  if (models.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No models installed in Blaze ASR";
    el.desktopModelSelect.appendChild(opt);
  } else {
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = `${m.engine}::${m.name}`;
      opt.textContent = `${m.short} (${m.size_label})`;
      if (m.engine === res.engine && m.name === res.model) opt.selected = true;
      el.desktopModelSelect.appendChild(opt);
    }
  }
}

el.btnReconnect.addEventListener("click", refreshDesktopStatus);
el.btnCopyId.addEventListener("click", async () => {
  await navigator.clipboard.writeText(chrome.runtime.id);
  showToast("✓ Copied Extension ID.");
});

el.desktopModelSelect.addEventListener("change", async () => {
  const val = el.desktopModelSelect.value;
  if (!val || !val.includes("::")) return;
  const [engine, model] = val.split("::");
  const res = await nativeCall({ action: "set_model", engine, model });
  if (res.ok) {
    showToast(`Switched Desktop Turbo model to ${res.model_short}.`);
    refreshDesktopStatus();
  }
});

el.btnFreeDesktopVram.addEventListener("click", async () => {
  const res = await nativeCall({ action: "free_vram" });
  if (res.ok) {
    showToast("✓ Desktop GPU VRAM freed (0 MB).");
    refreshDesktopStatus();
  }
});

// ── Shared Dictation Settings ──────────────────────────────────────────────
chrome.storage.local.get(DEFAULT_SETTINGS, (items) => {
  const s = { ...DEFAULT_SETTINGS, ...items };
  const engRadio = document.querySelector(`input[name="engineMode"][value="${s.engineMode}"]`);
  if (engRadio) engRadio.checked = true;
  el.browserModelSelect.value = s.browserModel || DEFAULT_SETTINGS.browserModel;
  if (s.browserModelReady && s.engineMode === "browser") {
    el.dlProgressText.textContent = `✓ Cached locally and ready offline: ${s.browserModel}`;
  }
  updateEnginePanels(s.engineMode);

  const flushRadio = document.querySelector(`input[name="flushMode"][value="${s.flushMode}"]`);
  if (flushRadio) flushRadio.checked = true;
  updateCadenceUi(s.flushMode);

  el.silenceSlider.value = String(s.silenceMs);
  el.silenceValue.textContent = `${(Number(s.silenceMs) / 1000).toFixed(1)} s`;
  el.chkChime.checked = Boolean(s.chimeEnabled);
  el.chkAutoSpace.checked = Boolean(s.autoSpace);
  el.chkAutoEnter.checked = Boolean(s.autoEnter);
  el.vramSelect.value = s.vramPolicy || "idle_5m";
  el.langSelect.value = s.language || "auto";
});

document.querySelectorAll('input[name="engineMode"]').forEach((r) => {
  r.addEventListener("change", () => {
    chrome.storage.local.set({ engineMode: r.value });
    updateEnginePanels(r.value);
    showToast(`Engine set to ${r.value === "browser" ? "Standalone In-Browser" : "Desktop Turbo"}.`);
  });
});

document.querySelectorAll('input[name="flushMode"]').forEach((r) => {
  r.addEventListener("change", () => {
    chrome.storage.local.set({ flushMode: r.value });
    updateCadenceUi(r.value);
    showToast(`Flush mode set to ${r.value === "live_vad" ? "Live Phrase Fill" : "Flush on Stop"}.`);
  });
});

el.silenceSlider.addEventListener("input", () => {
  const ms = Number(el.silenceSlider.value);
  el.silenceValue.textContent = `${(ms / 1000).toFixed(1)} s`;
  chrome.storage.local.set({ silenceMs: ms });
});

el.chkChime.addEventListener("change", () => {
  chrome.storage.local.set({ chimeEnabled: el.chkChime.checked });
  showToast("Saved.");
});
el.btnTestChime.addEventListener("click", playTestChime);
el.chkAutoSpace.addEventListener("change", () => {
  chrome.storage.local.set({ autoSpace: el.chkAutoSpace.checked });
  showToast("Saved.");
});
el.chkAutoEnter.addEventListener("change", () => {
  chrome.storage.local.set({ autoEnter: el.chkAutoEnter.checked });
  showToast("Saved.");
});

el.vramSelect.addEventListener("change", async () => {
  const policy = el.vramSelect.value;
  chrome.storage.local.set({ vramPolicy: policy });
  if (!el.desktopPanel.classList.contains("hidden")) {
    await nativeCall({ action: "set_vram_policy", policy });
  }
  showToast("Updated idle memory / VRAM policy.");
});

el.langSelect.addEventListener("change", async () => {
  const lang = el.langSelect.value;
  chrome.storage.local.set({ language: lang });
  if (!el.desktopPanel.classList.contains("hidden")) {
    await nativeCall({ action: "set_language", language: lang });
  }
  showToast(`Language set to ${lang}.`);
});

const btnThemeToggle = document.getElementById("btnThemeToggle");
function applyTheme(mode) {
  const resolved = mode === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", resolved);
  if (btnThemeToggle) {
    btnThemeToggle.textContent = resolved === "dark" ? "☀️ Light" : "🌙 Dark";
  }
}
chrome.storage.local.get({ uiTheme: "light" }, (items) => {
  applyTheme(items.uiTheme || "light");
});
if (btnThemeToggle) {
  btnThemeToggle.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
    const next = cur === "dark" ? "light" : "dark";
    applyTheme(next);
    chrome.storage.local.set({ uiTheme: next });
  });
}

// Initialize
refreshMicStatus();
refreshTabsStatus();
