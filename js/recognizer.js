// Pause-segmented live recognizer for Shrota's offline (whole utterance) Conformer-CTC graph.
//
// Audio accumulates in a bounded in-memory segment. While the speaker talks, the whole segment is
// re-decoded now and then for a preview. The segment is finalized after a pause, or split at its
// quietest recent point when it reaches the maximum length. Finalized text is never revised and
// the audio of a finalized segment is overwritten and dropped, so memory stays bounded however
// long the dictation runs.
//
// Ported from Project Akshar's Android implementation (ShrotaRecognizer.kt), which uses the same
// thresholds on phones. The acoustic model is injected through `decode`, so this module has no
// dependency on ONNX Runtime or the GGUF runtime and is unit-tested without either.
import { SAMPLE_RATE, HOP_LENGTH, N_FFT, HISTORY_SAMPLES } from "./features.js";

/** Energy analysis block: 20 ms. */
export const BLOCK_SAMPLES = 320;
/** Largest chunk `accept` takes in one call. */
export const MAX_CHUNK_SAMPLES = SAMPLE_RATE;

const MIN_DECODE_FRAMES = 20;
const SILENCE_TRIM_SLACK = SAMPLE_RATE;
const FORCED_SPLIT_GUARD = SAMPLE_RATE / 2;
const NOISE_FLOOR_START = 0.003;
const NOISE_FLOOR_MIN = 1e-4;
const NOISE_FLOOR_MAX = 0.05;
const NOISE_SPEECH_RATIO = 3;

/** All durations are counted in 16 kHz samples so behaviour is deterministic and testable. */
export const DEFAULT_RECOGNIZER_CONFIG = Object.freeze({
  /** A segment that reaches this length without a pause is split at its quietest recent point. */
  maxSegmentSamples: 12 * SAMPLE_RATE,
  /** Trailing silence that finalizes the current segment (700 ms). */
  endpointSilenceSamples: (700 * SAMPLE_RATE) / 1000,
  /** New audio required between two preview decodes of the same segment (800 ms). */
  partialIntervalSamples: (800 * SAMPLE_RATE) / 1000,
  /** Silence kept in front of speech so word onsets are not clipped (320 ms). */
  prerollSamples: (320 * SAMPLE_RATE) / 1000,
  /** How far back from the end a forced split may look for a quiet point. */
  splitSearchSamples: 4 * SAMPLE_RATE,
  /** Speech blocks (20 ms each) required before a segment is worth decoding. */
  minSpeechBlocks: 8,
  /** Absolute RMS floor (full scale = 1.0) below which a block is never speech. */
  minSpeechRms: 0.006,
});

/** Number of complete log-mel frames for `samples` samples of audio after the zero history. */
export function frameCount(samples) {
  const total = HISTORY_SAMPLES + samples;
  return total < N_FFT ? 0 : Math.floor((total - N_FFT) / HOP_LENGTH) + 1;
}

const NONE = Object.freeze({ type: "none", text: "", samples: 0 });

/**
 * Turns a live 16 kHz mono stream into finalized text segments.
 *
 * `decode(pcm, { final })` receives a view of the samples to recognize and returns the text (or a
 * promise of it). The view is only valid until the returned promise settles.
 *
 * Calls must not overlap: await `step()` or `finish()` before the next `accept()`.
 */
export class SegmentingRecognizer {
  #decode;
  #config;
  #capacity;
  #pcm;
  #length = 0;
  #blockRms;
  #blockSpeech;
  #blocks = 0;
  #noiseFloor = NOISE_FLOOR_START;
  #speechBlocks = 0;
  #lastSpeechEnd = 0;
  #lengthAtLastDecode = 0;
  #samplesSinceSpeech = 0;
  #level = 0;
  #busy = false;

  constructor({ decode, config = {} } = {}) {
    if (typeof decode !== "function") throw new TypeError("SegmentingRecognizer needs a decode function");
    this.#decode = decode;
    this.#config = Object.freeze({ ...DEFAULT_RECOGNIZER_CONFIG, ...config });
    for (const [key, value] of Object.entries(this.#config)) {
      if (!Number.isFinite(value) || value < 0) throw new RangeError(`Invalid recognizer config ${key}`);
    }
    this.#capacity = Math.ceil(this.#config.maxSegmentSamples) + 2 * MAX_CHUNK_SAMPLES;
    this.#pcm = new Float32Array(this.#capacity);
    const maxBlocks = Math.floor(this.#capacity / BLOCK_SAMPLES) + 1;
    this.#blockRms = new Float32Array(maxBlocks);
    this.#blockSpeech = new Uint8Array(maxBlocks);
  }

  get config() {
    return this.#config;
  }

  /** Samples received since the last block classified as speech, across segments. */
  get samplesSinceSpeech() {
    return this.#samplesSinceSpeech;
  }

  /** RMS of the most recent 20 ms block before any capture gain, for a level meter. */
  get level() {
    return this.#level;
  }

  /** Samples currently held. Never more than the maximum segment plus two chunks. */
  get bufferedSamples() {
    return this.#length;
  }

  /**
   * Appends up to MAX_CHUNK_SAMPLES samples. Call `step()` after every chunk.
   *
   * `gainStart` and `gainEnd` describe a gain the capture path already applied to this chunk,
   * ramped linearly across it (the microphone worklet's whisper boost). Speech detection divides
   * it out again, so boosted room noise is not mistaken for speech. Decoding uses the samples as
   * they are.
   */
  accept(samples, { gainStart = 1, gainEnd = gainStart } = {}) {
    this.#assertIdle();
    const count = samples.length;
    if (count > MAX_CHUNK_SAMPLES) throw new RangeError("Chunk too large");
    if (this.#length + count > this.#capacity) throw new Error("step() must run after every accept()");
    const chunkStart = this.#length;
    this.#pcm.set(samples, chunkStart);
    this.#length += count;
    while ((this.#blocks + 1) * BLOCK_SAMPLES <= this.#length) {
      const mid = (this.#blocks + 0.5) * BLOCK_SAMPLES - chunkStart;
      const at = count > 0 ? Math.min(1, Math.max(0, mid / count)) : 0;
      const gain = gainStart + (gainEnd - gainStart) * at;
      this.#classifyBlock(gain > 0 && Number.isFinite(gain) ? gain : 1);
    }
  }

  #classifyBlock(gain) {
    const start = this.#blocks * BLOCK_SAMPLES;
    const pcm = this.#pcm;
    let sum = 0;
    for (let i = start; i < start + BLOCK_SAMPLES; i++) sum += pcm[i] * pcm[i];
    const rms = Math.sqrt(sum / BLOCK_SAMPLES) / gain;
    const isSpeech = rms > Math.max(this.#config.minSpeechRms, this.#noiseFloor * NOISE_SPEECH_RATIO);
    let floor = isSpeech ? this.#noiseFloor * 1.0005 : 0.95 * this.#noiseFloor + 0.05 * rms;
    floor = Math.min(Math.max(floor, NOISE_FLOOR_MIN), NOISE_FLOOR_MAX);
    this.#noiseFloor = floor;
    this.#blockRms[this.#blocks] = rms;
    this.#blockSpeech[this.#blocks] = isSpeech ? 1 : 0;
    this.#blocks++;
    this.#level = rms;
    if (isSpeech) {
      this.#speechBlocks++;
      this.#lastSpeechEnd = this.#blocks * BLOCK_SAMPLES;
      this.#samplesSinceSpeech = 0;
    } else {
      this.#samplesSinceSpeech += BLOCK_SAMPLES;
    }
  }

  /**
   * Advances segmentation after new audio. Pass `allowPartial: false` while the caller is behind
   * real time, so preview decodes never delay finalization.
   *
   * @returns {Promise<{type: "none" | "partial" | "final", text: string, samples: number}>}
   *   `samples` is how much audio the text covers. A final with empty text is a segment that held
   *   no recognizable speech (for example a click).
   */
  async step({ allowPartial = true } = {}) {
    this.#assertIdle();
    const cfg = this.#config;
    if (this.#speechBlocks === 0) {
      // Only silence so far: keep a short pre-roll and drop the rest.
      if (this.#length > cfg.prerollSamples + SILENCE_TRIM_SLACK) this.#dropLeading(this.#length - cfg.prerollSamples);
      return NONE;
    }
    if (this.#length - this.#lastSpeechEnd >= cfg.endpointSilenceSamples) {
      const samples = this.#length;
      const text = this.#speechBlocks >= cfg.minSpeechBlocks ? await this.#run(samples, true) : "";
      this.#dropLeading(this.#length - Math.min(cfg.prerollSamples, this.#length - this.#lastSpeechEnd));
      return { type: "final", text, samples };
    }
    if (this.#length >= cfg.maxSegmentSamples) {
      const samples = this.#quietestSplitPoint();
      const text = await this.#run(samples, true);
      this.#dropLeading(samples);
      return { type: "final", text, samples };
    }
    const due = this.#length - this.#lengthAtLastDecode >= cfg.partialIntervalSamples;
    if (allowPartial && due && this.#speechBlocks >= cfg.minSpeechBlocks) {
      const samples = this.#length;
      return { type: "partial", text: await this.#run(samples, false), samples };
    }
    return NONE;
  }

  /** Finalizes whatever is buffered (the user pressed stop) and clears the segment. */
  async finish() {
    this.#assertIdle();
    const samples = this.#length;
    const text = this.#speechBlocks >= this.#config.minSpeechBlocks ? await this.#run(samples, true) : "";
    this.reset();
    return { type: "final", text, samples };
  }

  /** Discards all buffered audio without decoding it (cancel). */
  reset() {
    this.#assertIdle();
    this.#pcm.fill(0, 0, this.#length);
    this.#length = 0;
    this.#blocks = 0;
    this.#speechBlocks = 0;
    this.#lastSpeechEnd = 0;
    this.#lengthAtLastDecode = 0;
    this.#level = 0;
  }

  #assertIdle() {
    if (this.#busy) throw new Error("SegmentingRecognizer is decoding; await step() or finish() first");
  }

  async #run(samples, final) {
    this.#lengthAtLastDecode = this.#length;
    if (frameCount(samples) < MIN_DECODE_FRAMES) return "";
    this.#busy = true;
    try {
      const text = await this.#decode(this.#pcm.subarray(0, samples), { final });
      return typeof text === "string" ? text : "";
    } finally {
      this.#busy = false;
    }
  }

  /** Block-aligned start of the quietest block in the recent search window. */
  #quietestSplitPoint() {
    const lastBlock = Math.max(1, Math.floor((this.#length - FORCED_SPLIT_GUARD) / BLOCK_SAMPLES));
    const firstBlock = Math.max(
      1,
      Math.min(lastBlock, Math.floor((this.#length - this.#config.splitSearchSamples) / BLOCK_SAMPLES)),
    );
    let best = firstBlock;
    const end = Math.min(lastBlock, this.#blocks);
    for (let b = firstBlock; b < end; b++) {
      if (this.#blockRms[b] < this.#blockRms[best]) best = b;
    }
    return best * BLOCK_SAMPLES;
  }

  /** Removes the first `requested` samples (rounded down to a whole block) from the segment. */
  #dropLeading(requested) {
    const dropBlocks = Math.min(Math.floor(Math.max(requested, 0) / BLOCK_SAMPLES), this.#blocks);
    const drop = dropBlocks * BLOCK_SAMPLES;
    if (drop === 0) return;
    const oldLength = this.#length;
    this.#pcm.copyWithin(0, drop, oldLength);
    this.#length -= drop;
    // Zero the vacated tail so no finalized audio lingers in memory.
    this.#pcm.fill(0, this.#length, oldLength);
    this.#blockRms.copyWithin(0, dropBlocks, this.#blocks);
    this.#blockSpeech.copyWithin(0, dropBlocks, this.#blocks);
    this.#blocks -= dropBlocks;
    this.#speechBlocks = 0;
    this.#lastSpeechEnd = 0;
    for (let b = 0; b < this.#blocks; b++) {
      if (this.#blockSpeech[b]) {
        this.#speechBlocks++;
        this.#lastSpeechEnd = (b + 1) * BLOCK_SAMPLES;
      }
    }
    this.#lengthAtLastDecode = 0;
  }
}
