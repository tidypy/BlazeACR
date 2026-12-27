// Blaze ASR v2.0 — Offscreen Audio Capture, Audible Chimes & Hybrid ASR Router
// Runs BOTH:
//   • Standalone In-Browser Mode (default): WebGPU / WASM SIMD via local extension/vendor/
//   • Desktop Turbo Mode (optional): forwards 16 kHz WAV base64 to com.blazeasr.native

let _browserAsrMod = null;
let _browserAsrLoadErr = null;
async function getBrowserAsr() {
  if (_browserAsrMod) return _browserAsrMod;
  if (_browserAsrLoadErr) throw _browserAsrLoadErr;
  try {
    _browserAsrMod = await import("./browser_asr.js");
    return _browserAsrMod;
  } catch (err) {
    _browserAsrLoadErr = err;
    throw err;
  }
}

let stream = null;
let audioCtx = null;
let sourceNode = null;
let workletNode = null;
let srcRate = 48000;
let recording = false;

let activeSettings = {
  engineMode: "browser", // "browser" (default zero-install) | "desktop" (native host CUDA)
  browserModel: "onnx-community/whisper-tiny.en",
  flushMode: "live_vad", // "live_vad" (Option A) | "on_stop" (Option B)
  silenceMs: 1200,
  chimeEnabled: true,
  language: "auto",
};

let phraseChunks = [];
let preRollChunks = [];
let preRollSamples = 0;
let hasSpeechInPhrase = false;
let silenceAccumMs = 0;
let phraseSamples = 0;
let lastLevelAt = 0;
let idleUnloadTimer = null;

const SPEECH_RMS_THRESHOLD = 0.018;
const MAX_PHRASE_SECONDS = 25;
const PRE_ROLL_MS = 250; // Keep ~250 ms leading audio so first syllable is never clipped

// ── Synthesized Audible Chimes (Zero External Audio Files) ─────────────────
function playChime(kind) {
  if (!activeSettings.chimeEnabled) return;
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const ctx = new Ctx();
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain);
    gain.connect(ctx.destination);

    if (kind === "zoop") {
      // Longer (~550 ms) smooth ascending "zoop" chime while Parakeet Redux warms up from cold state
      osc.type = "triangle";
      osc.frequency.setValueAtTime(320, now);
      osc.frequency.exponentialRampToValueAtTime(760, now + 0.34);
      osc.frequency.exponentialRampToValueAtTime(1040, now + 0.52);
      gain.gain.setValueAtTime(0.001, now);
      gain.gain.linearRampToValueAtTime(0.15, now + 0.04);
      gain.gain.setValueAtTime(0.14, now + 0.36);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.56);
      osc.start(now);
      osc.stop(now + 0.58);
      setTimeout(() => {
        if (ctx.state !== "closed") ctx.close().catch(() => {});
      }, 720);
      return;
    }

    if (kind === "start") {
      osc.type = "sine";
      osc.frequency.setValueAtTime(660, now);
      osc.frequency.exponentialRampToValueAtTime(990, now + 0.08);
      gain.gain.setValueAtTime(0.001, now);
      gain.gain.linearRampToValueAtTime(0.18, now + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.24);
      osc.start(now);
      osc.stop(now + 0.26);
    } else {
      osc.type = "sine";
      osc.frequency.setValueAtTime(560, now);
      osc.frequency.exponentialRampToValueAtTime(360, now + 0.11);
      gain.gain.setValueAtTime(0.001, now);
      gain.gain.linearRampToValueAtTime(0.12, now + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.18);
      osc.start(now);
      osc.stop(now + 0.20);
    }
    setTimeout(() => {
      if (ctx.state !== "closed") ctx.close().catch(() => {});
    }, 400);
  } catch (_) {}
}

// ── PCM Resampling & WAV Helper ────────────────────────────────────────────
function resampleTo16kFloat32(chunks, inputRate) {
  const total = chunks.reduce((acc, c) => acc + c.length, 0);
  if (total < Math.round(inputRate * 0.18)) return new Float32Array(0);

  const merged = new Float32Array(total);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.length;
  }

  const targetRate = 16000;
  if (inputRate === targetRate) return merged;

  const outLen = Math.max(1, Math.round(merged.length * (targetRate / inputRate)));
  const out = new Float32Array(outLen);
  const ratio = merged.length / outLen;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = merged[idx] || 0;
    const s1 = merged[Math.min(idx + 1, merged.length - 1)] || 0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

function float32ToWavBase64(samples16k) {
  const pcm16 = new Int16Array(samples16k.length);
  for (let i = 0; i < samples16k.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples16k[i]));
    pcm16[i] = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
  }

  const dataBytes = pcm16.length * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);
  const writeStr = (pos, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(pos + i, s.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true);
  view.setUint32(28, 32000, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);
  new Int16Array(buffer, 44).set(pcm16);

  const bytes = new Uint8Array(buffer);
  const step = 0x8000;
  let bin = "";
  for (let i = 0; i < bytes.length; i += step) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + step));
  }
  return btoa(bin);
}

function scheduleIdleUnload() {
  if (idleUnloadTimer) {
    clearTimeout(idleUnloadTimer);
    idleUnloadTimer = null;
  }
  const pol = activeSettings.vramPolicy || "idle_5m";
  if (pol === "pinned") return;
  const ms = pol === "after_paste" ? 500 : pol === "idle_15m" ? 900000 : 300000;
  idleUnloadTimer = setTimeout(async () => {
    if (!recording) {
      try {
        const mod = await getBrowserAsr();
        await mod.unloadBrowserEngine();
      } catch (_) {}
    }
  }, ms);
}

// ── Phrase Flush & Hybrid Routing ──────────────────────────────────────────
async function flushPhrase(isFinal) {
  if (phraseChunks.length === 0 || !hasSpeechInPhrase) {
    phraseChunks = [];
    phraseSamples = 0;
    silenceAccumMs = 0;
    hasSpeechInPhrase = false;
    return;
  }

  const batch = phraseChunks;
  phraseChunks = [];
  preRollChunks = [];
  preRollSamples = 0;
  phraseSamples = 0;
  silenceAccumMs = 0;
  hasSpeechInPhrase = false;

  const samples16k = resampleTo16kFloat32(batch, srcRate);
  if (samples16k.length < 2400) return;

  if (activeSettings.engineMode === "desktop") {
    const wavBase64 = float32ToWavBase64(samples16k);
    chrome.runtime.sendMessage({
      type: "OFFSCREEN_WAV_CHUNK",
      wavBase64,
      isFinal: Boolean(isFinal),
    }).catch(() => {});
    return;
  }

  // Standalone In-Browser Mode (WebGPU / WASM SIMD) — zero desktop app needed!
  chrome.runtime.sendMessage({
    type: "OFFSCREEN_STATUS",
    state: "transcribing",
  }).catch(() => {});

  try {
    const mod = await getBrowserAsr();
    const res = await mod.transcribeFloat32(
      samples16k,
      activeSettings.browserModel,
      activeSettings.language,
      (prog) => {
        chrome.runtime.sendMessage({ type: "OFFSCREEN_MODEL_PROGRESS", info: prog }).catch(() => {});
      }
    );
    chrome.runtime.sendMessage({
      type: "OFFSCREEN_TEXT_RESULT",
      ok: true,
      text: res.text,
      latencyMs: res.latencyMs,
      backend: res.backend,
      isFinal: Boolean(isFinal),
    }).catch(() => {});
    scheduleIdleUnload();
  } catch (err) {
    chrome.runtime.sendMessage({
      type: "OFFSCREEN_TEXT_RESULT",
      ok: false,
      error: String(err && err.message ? err.message : err),
      isFinal: Boolean(isFinal),
    }).catch(() => {});
  }
}

async function startCapture(settings) {
  if (recording) return { ok: true };
  if (idleUnloadTimer) {
    clearTimeout(idleUnloadTimer);
    idleUnloadTimer = null;
  }
  activeSettings = { ...activeSettings, ...(settings || {}) };
  phraseChunks = [];
  preRollChunks = [];
  preRollSamples = 0;
  phraseSamples = 0;
  silenceAccumMs = 0;
  hasSpeechInPhrase = false;

  // Check if Parakeet Redux is cold before kicking off parallel warmup
  let useZoopWarmupChime = false;
  if (activeSettings.engineMode === "browser") {
    try {
      const mod = await getBrowserAsr();
      const st = mod.getBrowserEngineState();
      const targetId = activeSettings.browserModel || "";
      if (targetId.toLowerCase().includes("parakeet") && (!st.loaded || st.modelId !== targetId)) {
        useZoopWarmupChime = true;
      }
      mod.loadBrowserModel(targetId, (prog) => {
        chrome.runtime.sendMessage({ type: "OFFSCREEN_MODEL_PROGRESS", info: prog }).catch(() => {});
      }).catch(() => {});
    } catch (_) {}
  }

  stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
    video: false,
  });

  const Ctx = window.AudioContext || window.webkitAudioContext;
  audioCtx = new Ctx();
  srcRate = audioCtx.sampleRate || 48000;

  await audioCtx.audioWorklet.addModule(chrome.runtime.getURL("pcm_worklet.js"));
  sourceNode = audioCtx.createMediaStreamSource(stream);
  workletNode = new AudioWorkletNode(audioCtx, "blaze-pcm-capture");

  workletNode.port.onmessage = (evt) => {
    if (!recording) return;
    const frame = evt.data;
    if (!(frame instanceof Float32Array) || frame.length === 0) return;

    let sumSq = 0;
    for (let i = 0; i < frame.length; i++) sumSq += frame[i] * frame[i];
    const rms = Math.sqrt(sumSq / frame.length);
    const frameMs = (frame.length / srcRate) * 1000;

    if (rms >= SPEECH_RMS_THRESHOLD) {
      if (!hasSpeechInPhrase && preRollChunks.length > 0 && activeSettings.flushMode !== "on_stop") {
        // Prepend ~250 ms pre-roll so the very first word/syllable is captured cleanly
        phraseChunks.push(...preRollChunks);
        phraseSamples += preRollSamples;
        preRollChunks = [];
        preRollSamples = 0;
      }
      hasSpeechInPhrase = true;
      silenceAccumMs = 0;
    } else if (hasSpeechInPhrase) {
      silenceAccumMs += frameMs;
    }

    if (hasSpeechInPhrase || activeSettings.flushMode === "on_stop") {
      phraseChunks.push(frame);
      phraseSamples += frame.length;
    } else {
      // Maintain rolling ~250 ms pre-roll ring buffer while waiting for speech onset
      preRollChunks.push(frame);
      preRollSamples += frame.length;
      const maxPreRollSamples = Math.round((srcRate * PRE_ROLL_MS) / 1000);
      while (preRollSamples > maxPreRollSamples && preRollChunks.length > 1) {
        const dropped = preRollChunks.shift();
        preRollSamples -= dropped.length;
      }
    }

    const now = performance.now();
    if (now - lastLevelAt >= 80) {
      lastLevelAt = now;
      chrome.runtime.sendMessage({
        type: "OFFSCREEN_LEVEL",
        level: Math.min(1, rms * 6),
      }).catch(() => {});
    }

    if (activeSettings.flushMode === "live_vad") {
      const targetSilenceMs = Math.max(400, Math.min(3500, Number(activeSettings.silenceMs) || 1200));
      const hitSilence = hasSpeechInPhrase && silenceAccumMs >= targetSilenceMs;
      const hitMaxLen = hasSpeechInPhrase && phraseSamples / srcRate >= MAX_PHRASE_SECONDS;
      if (hitSilence || hitMaxLen) {
        flushPhrase(false);
      }
    }
  };

  const silent = audioCtx.createGain();
  silent.gain.value = 0;
  sourceNode.connect(workletNode);
  workletNode.connect(silent);
  silent.connect(audioCtx.destination);

  // Start capturing BEFORE playing the single wake chime so no opening syllable is clipped.
  // Cold Parakeet Redux plays a slightly longer "zoop" chime (~550 ms) to mask warmup preload;
  // once loaded (or on Whisper Tiny), plays the crisp "bling!" chime once until icon goes grey.
  recording = true;
  playChime(useZoopWarmupChime ? "zoop" : "start");
  return { ok: true };
}

async function stopCapture() {
  if (!recording) return { ok: true };
  recording = false;
  playChime("stop");

  const flushPromise = flushPhrase(true);

  try {
    if (workletNode) {
      workletNode.port.onmessage = null;
      workletNode.disconnect();
    }
    if (sourceNode) sourceNode.disconnect();
    if (stream) {
      for (const t of stream.getTracks()) t.stop();
    }
    if (audioCtx && audioCtx.state !== "closed") {
      await audioCtx.close();
    }
  } catch (_) {}

  workletNode = null;
  sourceNode = null;
  stream = null;
  audioCtx = null;
  await flushPromise;
  return { ok: true };
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || msg.target !== "offscreen") return false;

  if (msg.type === "OFFSCREEN_START") {
    startCapture(msg.settings)
      .then((res) => sendResponse(res))
      .catch((err) => sendResponse({ ok: false, error: `${err.name || "Error"}: ${err.message || err}` }));
    return true;
  }

  if (msg.type === "OFFSCREEN_STOP") {
    stopCapture().then((res) => sendResponse(res));
    return true;
  }

  if (msg.type === "OFFSCREEN_PRELOAD_MODEL") {
    getBrowserAsr()
      .then((mod) =>
        mod.loadBrowserModel(msg.modelId, (prog) => {
          chrome.runtime.sendMessage({ type: "OFFSCREEN_MODEL_PROGRESS", info: prog }).catch(() => {});
        })
      )
      .then((res) => sendResponse(res))
      .catch((err) => sendResponse({ ok: false, error: String(err && err.message ? err.message : err) }));
    return true;
  }

  if (msg.type === "OFFSCREEN_UNLOAD_MODEL") {
    getBrowserAsr()
      .then((mod) => mod.unloadBrowserEngine())
      .then(() => sendResponse({ ok: true }))
      .catch(() => sendResponse({ ok: true }));
    return true;
  }

  if (msg.type === "OFFSCREEN_ENGINE_STATE") {
    getBrowserAsr()
      .then((mod) => sendResponse({ ok: true, ...mod.getBrowserEngineState() }))
      .catch((err) => sendResponse({ ok: false, error: String(err && err.message ? err.message : err) }));
    return true;
  }

  return false;
});

// Signal background service worker that ES modules finished parsing and listener is live
chrome.runtime.sendMessage({ type: "OFFSCREEN_READY" }).catch(() => {});
