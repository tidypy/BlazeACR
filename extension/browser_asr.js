// Blaze ASR v2.1 — Unified In-Browser Local ASR Router (Whisper Tiny/Base + Parakeet Redux)
// 100% locally bundled runtimes in extension/vendor/ (Transformers.js + MIT Parakeet.js + ORT 1.24.1 WASM).
// Model weights cache permanently in Chrome's local Cache API for 100% offline dictation.

import { pipeline, env } from "./vendor/transformers.min.js";
import {
  PARAKEET_REDUX_ID,
  isParakeetModelId,
  isParakeetLoaded,
  loadParakeetRedux,
  transcribeParakeetFloat32,
  unloadParakeetModel,
} from "./parakeet_browser.js";

env.allowLocalModels = false;
env.allowRemoteModels = true;
env.useBrowserCache = true;

if (env.backends && env.backends.onnx && env.backends.onnx.wasm) {
  env.backends.onnx.wasm.wasmPaths = {
    mjs: chrome.runtime.getURL("vendor/ort-wasm-simd-threaded.jsep.mjs"),
    wasm: chrome.runtime.getURL("vendor/ort-wasm-simd-threaded.jsep.wasm"),
  };
  env.backends.onnx.wasm.proxy = false;
  env.backends.onnx.wasm.numThreads = 1;
}

export const BROWSER_MODELS = [
  {
    id: "onnx-community/whisper-tiny.en",
    label: "⚡ Whisper Tiny (English — ~39 MB, Fastest)",
    sizeMb: 39,
    multilingual: false,
  },
  {
    id: PARAKEET_REDUX_ID,
    label: "🎯 Parakeet Redux (25 Languages — ~152 MB, Best Accuracy)",
    sizeMb: 152,
    multilingual: true,
  },
  {
    id: "onnx-community/whisper-tiny",
    label: "🌐 Whisper Tiny (99 Languages — ~39 MB)",
    sizeMb: 39,
    multilingual: true,
  },
  {
    id: "onnx-community/whisper-base.en",
    label: "🎯 Whisper Base (English — ~73 MB)",
    sizeMb: 73,
    multilingual: false,
  },
];

let transcriber = null;
let loadedModelId = null;
let activeBackend = null;
let loadingPromise = null;

export function getBrowserEngineState() {
  if (isParakeetLoaded()) {
    return { loaded: true, modelId: PARAKEET_REDUX_ID, backend: "parakeet-wasm-simd" };
  }
  return {
    loaded: Boolean(transcriber),
    modelId: loadedModelId,
    backend: activeBackend,
  };
}

export async function unloadBrowserEngine() {
  await unloadParakeetModel().catch(() => {});
  if (transcriber) {
    try {
      if (typeof transcriber.dispose === "function") {
        await transcriber.dispose();
      }
    } catch (_) {}
    transcriber = null;
    loadedModelId = null;
    activeBackend = null;
  }
}

export async function loadBrowserModel(modelId, onProgress) {
  const targetId = modelId || BROWSER_MODELS[0].id;

  if (isParakeetModelId(targetId)) {
    if (transcriber) await unloadBrowserEngine();
    const res = await loadParakeetRedux(onProgress);
    loadedModelId = PARAKEET_REDUX_ID;
    activeBackend = res.backend;
    return res;
  }

  if (isParakeetLoaded()) {
    await unloadParakeetModel();
  }

  if (transcriber && loadedModelId === targetId) {
    return { ok: true, modelId: loadedModelId, backend: activeBackend };
  }
  if (loadingPromise) {
    return loadingPromise;
  }

  loadingPromise = (async () => {
    await unloadBrowserEngine();
    const pipe = await pipeline("automatic-speech-recognition", targetId, {
      device: "wasm",
      dtype: "q8",
      progress_callback: (info) => {
        if (typeof onProgress === "function") onProgress(info);
      },
    });
    transcriber = pipe;
    loadedModelId = targetId;
    activeBackend = "wasm-simd";
    return { ok: true, modelId: targetId, backend: "wasm-simd" };
  })();

  try {
    return await loadingPromise;
  } finally {
    loadingPromise = null;
  }
}

export async function transcribeFloat32(samples16k, modelId, language, onProgress) {
  if (!samples16k || samples16k.length < 2400) {
    return { ok: true, text: "", latencyMs: 0, backend: activeBackend || "wasm-simd" };
  }

  const targetId = modelId || BROWSER_MODELS[0].id;
  if (isParakeetModelId(targetId)) {
    if (transcriber) {
      try {
        await transcriber.dispose?.();
      } catch (_) {}
      transcriber = null;
    }
    return transcribeParakeetFloat32(samples16k, onProgress);
  }

  if (!transcriber || loadedModelId !== targetId) {
    await loadBrowserModel(targetId, onProgress);
  }

  const t0 = performance.now();
  const isMultilingual = !targetId.endsWith(".en");
  const opts = {
    chunk_length_s: 30,
    stride_length_s: 5,
    return_timestamps: false,
  };
  if (isMultilingual && language && language !== "auto") {
    opts.language = language;
    opts.task = "transcribe";
  }

  const out = await transcriber(samples16k, opts);
  const text = String((out && out.text) || "")
    .replace(/\[BLANK_AUDIO\]|\(silence\)|<\|[^|]+\|>/gi, " ")
    .replace(/\s+/g, " ")
    .trim();
  const latencyMs = Math.round(performance.now() - t0);

  return { ok: true, text, latencyMs, backend: activeBackend || "wasm-simd", modelId: loadedModelId };
}
