// AudioWorkletProcessor that streams raw mono Float32 PCM frames off the UI thread.
class BlazePcmCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input.length > 0 && input[0] && input[0].length > 0) {
      // Clone the Float32Array slice because Web Audio reuses input buffers
      this.port.postMessage(new Float32Array(input[0]));
    }
    return true;
  }
}

registerProcessor("blaze-pcm-capture", BlazePcmCaptureProcessor);
