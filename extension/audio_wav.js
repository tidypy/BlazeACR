// Zero-dependency 16 kHz Mono PCM_16 WAV capture using Web Audio AudioWorklet.

class BlazeWavRecorder {
  constructor(onLevel) {
    this._onLevel = onLevel || (() => {});
    this._stream = null;
    this._ctx = null;
    this._src = null;
    this._node = null;
    this._chunks = [];
    this._sampleRate = 48000;
    this._recording = false;
    this._startedAt = 0;
    this._lastLevelAt = 0;
  }

  get isRecording() {
    return this._recording;
  }

  get elapsedSeconds() {
    return this._recording ? (performance.now() - this._startedAt) / 1000 : 0;
  }

  async start() {
    if (this._recording) return;
    this._chunks = [];

    this._stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
      video: false,
    });

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    this._ctx = new AudioCtx();
    this._sampleRate = this._ctx.sampleRate || 48000;

    await this._ctx.audioWorklet.addModule(chrome.runtime.getURL("pcm_worklet.js"));
    this._src = this._ctx.createMediaStreamSource(this._stream);
    this._node = new AudioWorkletNode(this._ctx, "blaze-pcm-capture");

    this._node.port.onmessage = (evt) => {
      if (!this._recording) return;
      const frame = evt.data;
      if (!(frame instanceof Float32Array) || frame.length === 0) return;
      this._chunks.push(frame);

      const now = performance.now();
      if (now - this._lastLevelAt >= 55) {
        this._lastLevelAt = now;
        let sumSq = 0;
        for (let i = 0; i < frame.length; i++) sumSq += frame[i] * frame[i];
        const rms = Math.sqrt(sumSq / frame.length);
        this._onLevel(Math.min(1, Math.max(0, rms * 5.5)));
      }
    };

    // Route through a muted gain node so the worklet pulls frames without echoing mic audio
    const silent = this._ctx.createGain();
    silent.gain.value = 0;
    this._src.connect(this._node);
    this._node.connect(silent);
    silent.connect(this._ctx.destination);

    this._startedAt = performance.now();
    this._recording = true;
  }

  async pauseAndExportWavBase64() {
    if (!this._recording) return "";
    this._recording = false;

    try {
      if (this._node) {
        this._node.port.onmessage = null;
        this._node.disconnect();
      }
      if (this._src) this._src.disconnect();
      if (this._stream) {
        for (const track of this._stream.getTracks()) track.stop();
      }
      if (this._ctx && this._ctx.state !== "closed") {
        await this._ctx.close();
      }
    } catch (_) {
      // Best-effort cleanup
    } finally {
      this._node = null;
      this._src = null;
      this._stream = null;
      this._ctx = null;
    }

    const totalSamples = this._chunks.reduce((acc, c) => acc + c.length, 0);
    if (totalSamples < 1600) {
      this._chunks = [];
      return "";
    }

    const merged = new Float32Array(totalSamples);
    let offset = 0;
    for (const c of this._chunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    this._chunks = [];

    const pcm16 = this._resampleTo16kInt16(merged, this._sampleRate);
    const wavBuf = this._encodeWav(pcm16, 16000);
    return this._arrayBufferToBase64(wavBuf);
  }

  _resampleTo16kInt16(input, srcRate) {
    const targetRate = 16000;
    let outLen = input.length;
    let samples = input;

    if (srcRate !== targetRate) {
      outLen = Math.max(1, Math.round(input.length * (targetRate / srcRate)));
      samples = new Float32Array(outLen);
      const ratio = input.length / outLen;
      for (let i = 0; i < outLen; i++) {
        const pos = i * ratio;
        const idx = Math.floor(pos);
        const frac = pos - idx;
        const s0 = input[idx] || 0;
        const s1 = input[Math.min(idx + 1, input.length - 1)] || 0;
        samples[i] = s0 + (s1 - s0) * frac;
      }
    }

    const int16 = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const clamped = Math.max(-1, Math.min(1, samples[i]));
      int16[i] = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
    }
    return int16;
  }

  _encodeWav(pcm16, sampleRate) {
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
    view.setUint32(16, 16, true); // PCM chunk size
    view.setUint16(20, 1, true); // PCM format
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true); // byte rate
    view.setUint16(32, 2, true); // block align
    view.setUint16(34, 16, true); // bits per sample
    writeStr(36, "data");
    view.setUint32(40, dataBytes, true);

    new Int16Array(buffer, 44).set(pcm16);
    return buffer;
  }

  _arrayBufferToBase64(buffer) {
    const bytes = new Uint8Array(buffer);
    const chunkSize = 0x8000;
    let binary = "";
    for (let i = 0; i < bytes.length; i += chunkSize) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
    }
    return btoa(binary);
  }
}
