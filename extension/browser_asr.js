// Blaze ASR v2.0 — Standalone In-Browser Local ASR Engine (WebGPU + WASM SIMD fallback)
// Uses 100% locally bundled Transformers.js + ONNX Runtime Web in extension/vendor/.
// Downloads ONLY .onnx data weights & tokenizer JSON into Chrome's local Cache API on first use.

import { pipeline, env } from "./vendor/transformers.min.js";

// Point ONNX Runtime strictly to our local extension vendor/ folder (zero remote JS/WASM!)
env.allowLocalModels = false;
env.allowRemoteModels = true;
env.useBrowserCache = true;
if (env.backends && env.backends.onnx && env.backends.onnx.wasm) {
  env.backends.onnx.wasm.wasmPaths = chrome.runtime.getURL("vendor/");
  // Single-threaded SIMD avoids COOP/COEP SharedArrayBuffer requirements inside MV3 pages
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
    id: "onnx-community/whisper-tiny",
    label: "🌐 Whisper Tiny (99 Languages — ~39 MB)",
    sizeMb: 39,
    multilingual: true,
  },
  {
    id: "onnx-community/whisper-base.en",
    label: "🎯 Whisper Base (English — ~73 MB, Higher Accuracy)",
    sizeMb: 73,
    multilingual: false,
  },
];

let transcriber = null;
let loadedModelId = null;
let activeBackend = null; // "webgpu" | "wasm"
let loadingPromise = null;

async function detectPreferredDevice() {
  try {
    if (navigator.gpu && typeof navigator.gpu.requestAdapter === "function") {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) return "webgpu";
    }
  } catch (_) {}
  return "wasm";
}

export function getBrowserEngineState() {
  return {
    loaded: Boolean(transcriber),
    modelId: loadedModelId,
    backend: activeBackend,
  };
}

export async function unloadBrowserEngine() {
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
  if (transcriber && loadedModelId === targetId) {
    return { ok: true, modelId: loadedModelId, backend: activeBackend };
  }
  if (loadingPromise) {
    return loadingPromise;
  }

  loadingPromise = (async () => {
    await unloadBrowserEngine();
    const preferred = await detectPreferredDevice();
    const candidates = preferred === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];

    let lastErr = null;
    for (const dev of candidates) {
      try {
        const pipe = await pipeline("automatic-speech-recognition", targetId, {
          device: dev,
          dtype: dev === "webgpu" ? { encoder_model: "fp16", decoder_model_merged: "q4" } : "q8",
          progress_callback: (info) => {
            if (typeof onProgress === "function") onProgress(info);
          },
        });
        transcriber = pipe;
        loadedModelId = targetId;
        activeBackend = dev;
        return { ok: true, modelId: targetId, backend: dev };
      } catch (err) {
        lastErr = err;
        // Fall through from WebGPU to WASM SIMD if adapter/shader unsupported
      }
    }
    throw lastErr || new Error("Failed to initialize in-browser speech engine.");
  })();

  try {
    return await loadingPromise;
  } finally {
    loadingPromise = null;
  }
}

export async function transcribeFloat32(samples16k, modelId, language, onProgress) {
  if (!samples16k || samples16k.length < 2400) {
    return { ok: true, text: "", latencyMs: 0, backend: activeBackend || "wasm" };
  }

  const targetId = modelId || BROWSER_MODELS[0].id;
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

  return { ok: true, text, latencyMs, backend: activeBackend || "wasm", modelId: loadedModelId };
}
