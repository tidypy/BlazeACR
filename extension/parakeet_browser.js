// Blaze ASR v2.1 — In-Browser Parakeet Redux (1.58-bit Ternary TDT, 25 Languages, CPU WASM SIMD)
// Powered by MIT parakeet.js@1.4.4 + local onnxruntime-web@1.24.1 + CC-BY-4.0 Olicorne/parakeet-tdt-0.6b-v3-redux-onnx.
// Caches ONNX weights permanently in Chrome's Cache API ("blaze-parakeet-cache-v1") for 100% offline use.

import { ParakeetModel } from "./vendor/parakeet/parakeet.js";

export const PARAKEET_REDUX_ID = "Olicorne/parakeet-tdt-0.6b-v3-redux-onnx";

const CACHE_NAME = "blaze-parakeet-cache-v1";
const REDUX_GH_BASE = "https://github.com/tidypy/BlazeACR/releases/download/models-parakeet-v1";
const REDUX_HF_BASE = "https://huggingface.co/Olicorne/parakeet-tdt-0.6b-v3-redux-onnx/resolve/main";

const REDUX_ASSETS = [
  {
    key: "vocab",
    file: "vocab.txt",
    url: `${REDUX_GH_BASE}/vocab.txt`,
    fallbackUrl: `${REDUX_HF_BASE}/vocab.txt`,
    approxBytes: 93_939,
  },
  {
    key: "decoder",
    file: "decoder_joint-model.int8.onnx",
    url: `${REDUX_GH_BASE}/decoder_joint-model.int8.onnx`,
    fallbackUrl: `${REDUX_HF_BASE}/int8/decoder_joint-model.int8.onnx`,
    approxBytes: 18_203_490,
  },
  {
    key: "encoder",
    file: "encoder-model.w2a8.onnx",
    url: `${REDUX_GH_BASE}/encoder-model.w2a8.onnx`,
    fallbackUrl: `${REDUX_HF_BASE}/w2a8/encoder-model.w2a8.onnx`,
    approxBytes: 189_893_007,
  },
];

let parakeetInstance = null;
let loadingPromise = null;

async function fetchAndCacheBytes(asset, onFileProgress) {
  const cache = await caches.open(CACHE_NAME);
  const cached = await cache.match(asset.url);
  if (cached && cached.ok) {
    const buf = await cached.arrayBuffer();
    if (buf.byteLength > 1024) {
      if (onFileProgress) onFileProgress(buf.byteLength, buf.byteLength);
      return new Uint8Array(buf);
    }
  }

  let resp = await fetch(asset.url, { credentials: "omit" }).catch(() => null);
  if ((!resp || !resp.ok) && asset.fallbackUrl) {
    resp = await fetch(asset.fallbackUrl, { credentials: "omit" });
  }
  if (!resp || !resp.ok) {
    throw new Error(`Failed downloading ${asset.file} (HTTP ${resp ? resp.status : "network"})`);
  }

  const total = Number(resp.headers.get("content-length")) || asset.approxBytes;
  if (!resp.body || typeof resp.body.getReader !== "function") {
    const buf = await resp.arrayBuffer();
    await cache.put(asset.url, new Response(buf.slice(0), { status: 200 }));
    if (onFileProgress) onFileProgress(buf.byteLength, buf.byteLength);
    return new Uint8Array(buf);
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value && value.byteLength) {
      chunks.push(value);
      loaded += value.byteLength;
      if (onFileProgress) onFileProgress(loaded, Math.max(total, loaded));
    }
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }

  // Persist into Chrome's Cache API so subsequent runs work 100% offline with 0 network calls
  try {
    await cache.put(
      asset.url,
      new Response(merged.buffer.slice(0), {
        status: 200,
        headers: { "Content-Type": "application/octet-stream", "Content-Length": String(merged.byteLength) },
      })
    );
  } catch (_) {}

  return merged;
}

export function isParakeetModelId(modelId) {
  return String(modelId || "").toLowerCase().includes("parakeet");
}

export function isParakeetLoaded() {
  return Boolean(parakeetInstance);
}

export async function unloadParakeetModel() {
  if (parakeetInstance) {
    try {
      parakeetInstance.encoderSession?.release?.();
      parakeetInstance.joinerSession?.release?.();
    } catch (_) {}
    parakeetInstance = null;
  }
}

export async function loadParakeetRedux(onProgress) {
  if (parakeetInstance) {
    return { ok: true, modelId: PARAKEET_REDUX_ID, backend: "parakeet-wasm-simd" };
  }
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    const totalApprox = REDUX_ASSETS.reduce((acc, a) => acc + a.approxBytes, 0);
    const loadedByKey = { vocab: 0, decoder: 0, encoder: 0 };

    const emitOverall = (fileLabel) => {
      if (typeof onProgress !== "function") return;
      const sum = loadedByKey.vocab + loadedByKey.decoder + loadedByKey.encoder;
      const pct = Math.min(99, Math.round((sum / totalApprox) * 100));
      onProgress({ status: "progress", file: fileLabel, progress: pct });
    };

    const assetBytes = {};
    for (const asset of REDUX_ASSETS) {
      if (typeof onProgress === "function") {
        onProgress({ status: "initiate", file: asset.file });
      }
      assetBytes[asset.key] = await fetchAndCacheBytes(asset, (loaded) => {
        loadedByKey[asset.key] = loaded;
        emitOverall(asset.file);
      });
    }

    if (typeof onProgress === "function") {
      onProgress({ status: "progress", file: "Compiling Parakeet Redux WASM sessions…", progress: 99 });
    }

    const vocabBlobUrl = URL.createObjectURL(new Blob([assetBytes.vocab], { type: "text/plain;charset=utf-8" }));
    try {
      const model = await ParakeetModel.fromUrls({
        encoderUrl: assetBytes.encoder,
        decoderUrl: assetBytes.decoder,
        tokenizerUrl: vocabBlobUrl,
        preprocessorBackend: "js",
        nMels: 128,
        subsampling: 8,
        backend: "wasm",
        cpuThreads: 1,
        wasmPaths: {
          mjs: chrome.runtime.getURL("vendor/ort/ort-wasm-simd-threaded.mjs"),
          wasm: chrome.runtime.getURL("vendor/ort/ort-wasm-simd-threaded.wasm"),
        },
      });
      parakeetInstance = model;
    } finally {
      URL.revokeObjectURL(vocabBlobUrl);
    }

    if (typeof onProgress === "function") {
      onProgress({ status: "ready", file: "Parakeet Redux", progress: 100 });
    }
    return { ok: true, modelId: PARAKEET_REDUX_ID, backend: "parakeet-wasm-simd" };
  })();

  try {
    return await loadingPromise;
  } finally {
    loadingPromise = null;
  }
}

export async function transcribeParakeetFloat32(samples16k, onProgress) {
  if (!samples16k || samples16k.length < 2400) {
    return { ok: true, text: "", latencyMs: 0, backend: "parakeet-wasm-simd", modelId: PARAKEET_REDUX_ID };
  }
  if (!parakeetInstance) {
    await loadParakeetRedux(onProgress);
  }

  const t0 = performance.now();
  const res = await parakeetInstance.transcribe(samples16k, 16000, {
    returnTimestamps: false,
    returnConfidences: false,
    enableProfiling: false,
  });
  const raw = String((res && (res.utterance_text ?? res.text)) || "");
  const text = raw
    .replace(/<\|[^|]+\|>|<unk>|<pad>|<blk>/gi, " ")
    .replace(/\s+/g, " ")
    .trim();
  const latencyMs = Math.round(performance.now() - t0);

  return {
    ok: true,
    text,
    latencyMs,
    backend: "parakeet-wasm-simd",
    modelId: PARAKEET_REDUX_ID,
  };
}
