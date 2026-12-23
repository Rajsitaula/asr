// AudioWorkletProcessor that resamples microphone audio to 16 kHz mono, optionally applies
// whisper-safe soft-knee adaptive gain, and posts transferable 320 ms (5120-sample) Float32Array
// chunks directly to the ASR Web Worker. Each chunk carries the gain that was applied to it
// (gainStart to gainEnd, ramped linearly), so speech detection can still see the original level.
const TARGET_SR = 16000;
const CHUNK_SAMPLES = 5120; // 320 ms at 16 kHz (8 encoder frames x 4x subsample x 160 hop)
const AGC_TARGET_RMS = 0.199526; // -14 dBFS
const AGC_NOISE_FLOOR = 0.003162; // -50 dBFS
const AGC_MAX_GAIN = 12.589254; // +22 dB
const AGC_CEILING = 0.96;
const AGC_KNEE = 0.85;

function softLimit(x) {
  const ax = Math.abs(x);
  if (ax <= AGC_KNEE) return x;
  const span = AGC_CEILING - AGC_KNEE;
  const shaped = AGC_KNEE + span * Math.tanh((ax - AGC_KNEE) / span);
  return x < 0 ? -shaped : shaped;
}

class PcmChunkProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.chunkSamples = opts.chunkSamples || CHUNK_SAMPLES;
    this.whisperBoost = opts.whisperBoost !== false;
    this.ratio = sampleRate / TARGET_SR;
    this.pos = 0;
    this.acc = 0;
    this.count = 0;
    this.buf = new Float32Array(this.chunkSamples);
    this.offset = 0;
    this.agcGain = 1.0;
    this.gainStart = 1.0;
    this.gainEnd = 1.0;
    this.workerPort = null;
    this.pending = [];
    this.stopped = false;

    this.port.onmessage = (e) => {
      const msg = e.data;
      if (!msg) return;
      if (msg.type === "port" && msg.port) {
        this.workerPort = msg.port;
        for (const item of this.pending) {
          this.workerPort.postMessage(item, item.pcm.buffer.byteLength ? [item.pcm.buffer] : []);
        }
        this.pending.length = 0;
      } else if (msg.type === "flush") {
        this.stopped = true;
        const tail = this.offset > 0 ? this._applyAgc(this.buf.slice(0, this.offset)) : new Float32Array(0);
        this.offset = 0;
        this._post({ type: "audio-chunk", pcm: tail, finalChunk: true, gainStart: this.gainStart, gainEnd: this.gainEnd });
        this.port.postMessage({ type: "flushed" });
      }
    };
  }

  _applyAgc(pcm) {
    this.gainStart = this.gainEnd = 1.0;
    if (!this.whisperBoost || !pcm.length) return pcm;
    let sumSq = 0;
    for (let i = 0; i < pcm.length; i++) sumSq += pcm[i] * pcm[i];
    const rms = Math.sqrt(sumSq / pcm.length);

    let desired = this.agcGain;
    if (rms >= AGC_NOISE_FLOOR) {
      desired = Math.min(AGC_MAX_GAIN, Math.max(1.0, AGC_TARGET_RMS / Math.max(rms, 1e-9)));
    } else {
      desired = Math.max(1.0, this.agcGain * 0.92);
    }

    const coeff = desired < this.agcGain ? 0.45 : 0.14;
    const prev = this.agcGain;
    const next = prev + coeff * (desired - prev);
    this.agcGain = next;
    this.gainStart = prev;
    this.gainEnd = next;

    const invN = pcm.length > 1 ? 1 / (pcm.length - 1) : 0;
    for (let i = 0; i < pcm.length; i++) {
      const g = prev + (next - prev) * (i * invN);
      pcm[i] = softLimit(pcm[i] * g);
    }
    return pcm;
  }

  _post(msg) {
    if (this.workerPort) {
      this.workerPort.postMessage(msg, msg.pcm.buffer.byteLength ? [msg.pcm.buffer] : []);
    } else {
      this.pending.push(msg);
    }
  }

  _emitChunk() {
    const out = this._applyAgc(this.buf);
    this.buf = new Float32Array(this.chunkSamples);
    this.offset = 0;
    this._post({ type: "audio-chunk", pcm: out, finalChunk: false, gainStart: this.gainStart, gainEnd: this.gainEnd });
  }

  process(inputs) {
    if (this.stopped) return false;
    const input = inputs[0];
    if (!input || !input.length) return true;
    const ch0 = input[0];
    if (!ch0 || !ch0.length) return true;

    const ratio = this.ratio;
    let pos = this.pos;
    let acc = this.acc;
    let count = this.count;

    for (let i = 0; i < ch0.length; i++) {
      acc += ch0[i];
      count++;
      pos += 1;
      if (pos >= ratio) {
        this.buf[this.offset++] = acc / count;
        acc = 0;
        count = 0;
        pos -= ratio;
        if (this.offset >= this.chunkSamples) {
          this._emitChunk();
        }
      }
    }

    this.pos = pos;
    this.acc = acc;
    this.count = count;
    return true;
  }
}

registerProcessor("pcm-chunk-processor", PcmChunkProcessor);
