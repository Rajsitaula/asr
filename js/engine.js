// Shrota main-thread client: delegates model loading, feature extraction, ONNX WASM inference,
// stateful 320 ms streaming, pause-segmented dictation, and CTC decoding to js/asr-worker.js so the
// UI thread never stalls.
import { SAMPLE_RATE } from "./features.js";

let sharedWorker = null;
let nextId = 1;
const pending = new Map();
const statusListeners = new Map();
const engines = new Set();
let streamOwner = null;
let nextStreamId = 1;
// Events of a recording that has been stopped, discarded or replaced never reach the new one.
const isCurrentStream = (msg) => Boolean(streamOwner) && (msg.streamId == null || msg.streamId === streamOwner.streamId);

function makeAbortError(message = "Download cancelled") {
  const err = new Error(message);
  err.name = "AbortError";
  return err;
}

function getWorker() {
  if (sharedWorker) return sharedWorker;
  const worker = new Worker(new URL("./asr-worker.js", import.meta.url), { type: "module" });
  sharedWorker = worker;
  sharedWorker.onmessage = (e) => {
    if (worker !== sharedWorker) return;
    const msg = e.data;
    if (!msg) return;
    if (msg.type === "status") {
      const fn = statusListeners.get(msg.id);
      if (fn) fn(msg.text);
    } else if (msg.type === "lm-status") {
      if (!msg.aborted) {
        for (const engine of engines) {
          if (engine.tierKey !== msg.tierKey) continue;
          engine.lm = Boolean(msg.ok);
          engine.lmError = msg.ok ? null : new Error(msg.error || "LM load failed");
        }
      }
    } else if (msg.type === "partial") {
      if (isCurrentStream(msg)) streamOwner.onPartial?.(msg);
    } else if (msg.type === "stream-error") {
      if (isCurrentStream(msg)) {
        streamOwner.onStatus?.(
          msg.streamingMode === "dictation"
            ? "Recognition stopped. Press Stop to keep the text so far."
            : "Live captions interrupted. Recovering from recorded audio on Stop."
        );
      }
    } else if (msg.type === "stream-auto-stop") {
      if (isCurrentStream(msg)) streamOwner.onAutoStop?.(msg);
    } else if (msg.type === "response") {
      const p = pending.get(msg.id);
      if (!p) return;
      pending.delete(msg.id);
      statusListeners.delete(msg.id);
      if (p.cleanup) p.cleanup();
      if (msg.ok) p.resolve(msg.data);
      else if (msg.aborted) p.reject(makeAbortError(msg.error || "Download cancelled"));
      else p.reject(new Error(msg.error || "Worker error"));
    }
  };
  worker.onerror = worker.onmessageerror = (event) => {
    if (sharedWorker !== worker) return;
    const error = new Error(event.message || "ASR worker stopped unexpectedly");
    sharedWorker = null;
    streamOwner = null;
    worker.terminate();
    for (const job of pending.values()) {
      job.cleanup?.();
      job.reject(error);
    }
    pending.clear();
    statusListeners.clear();
    const failed = [...engines];
    engines.clear();
    for (const engine of failed) {
      engine.disposed = true;
      engine.onFailure?.(error);
    }
  };
  return sharedWorker;
}

function callWorker(payload, { transfer = [], onStatus = null, signal = null } = {}) {
  if (signal?.aborted) return Promise.reject(makeAbortError());
  const worker = getWorker();
  const id = nextId++;
  return new Promise((resolve, reject) => {
    let cleanup = null;
    if (signal) {
      const onAbort = () => {
        worker.postMessage({ type: "cancel", targetId: id, tierKey: payload.tierKey || null });
      };
      signal.addEventListener("abort", onAbort, { once: true });
      cleanup = () => signal.removeEventListener("abort", onAbort);
    }
    pending.set(id, { resolve, reject, cleanup });
    if (onStatus) statusListeners.set(id, onStatus);
    try {
      worker.postMessage({ ...payload, id }, transfer);
    } catch (error) {
      pending.delete(id);
      statusListeners.delete(id);
      cleanup?.();
      reject(error);
    }
  });
}

export class Shrota {
  constructor(tierKey, info) {
    this.tierKey = tierKey;
    this.meta = info.meta || {};
    this.hasStreaming = Boolean(info.hasStreaming);
    this.lmUrl = info.lmUrl || null;
    this.lm = Boolean(info.lmReady);
    this.lmError = info.lmError ? new Error(info.lmError) : null;

    this.lmPromise = this.lm || this.lmError ? Promise.resolve(this.lm || null) : null;
    this.disposed = false;
    engines.add(this);
  }

  assertReady() {
    if (this.disposed) throw new Error("ASR engine disposed. Reload the model.");
  }

  async dispose() {
    if (this.disposed) return;
    if (streamOwner === this) throw new Error("Stop recording before disposal");
    this.disposed = true;
    this.onFailure = null;
    engines.delete(this);
    if ([...engines].some((engine) => engine.tierKey === this.tierKey)) return;
    await callWorker({ type: "dispose", tierKey: this.tierKey });
  }

  static async load(base = "model/", onStatus = () => {}, { loadLm = false, signal = null, preferGguf = true } = {}) {
    const pageBase = new URL("./", document.baseURI).href;
    const baseUrl = new URL(base.endsWith("/") ? base : base + "/", pageBase).href;
    const tierKey = baseUrl;
    const info = await callWorker(
      { type: "load", tierKey, baseUrl, pageBase, loadLm: Boolean(loadLm), preferGguf: Boolean(preferGguf) },
      { onStatus, signal }
    );
    return new Shrota(tierKey, info);
  }

  /** Lazily download and initialize the optional 3-gram language model for Beam + LM decoding. */
  async loadLM(onStatus = null, { signal = null } = {}) {
    this.assertReady();
    if (this.lm) return true;
    const res = await callWorker(
      { type: "load-lm", tierKey: this.tierKey },
      { onStatus, signal }
    );
    this.lm = Boolean(res && res.lmReady);
    this.lmError = res && res.lmError ? new Error(res.lmError) : null;
    if (this.lm) this.lmPromise = Promise.resolve(true);
    return this.lm;
  }

  /** @returns {Promise<{devanagari:string, romanized:{standard:string,casual:string}, ms:number, audioSec:number, mode:string, lmError:string|null}>} */
  async transcribe(wave, opts = {}, onStatus = null) {
    this.assertReady();
    const { transfer = false, signal = null, ...workerOpts } = opts || {};
    const canTransfer =
      Boolean(transfer) &&
      wave instanceof Float32Array &&
      wave.byteOffset === 0 &&
      wave.byteLength === wave.buffer.byteLength;
    const arr = canTransfer
      ? wave
      : wave instanceof Float32Array
        ? new Float32Array(wave)
        : Float32Array.from(wave);
    const res = await callWorker(
      { type: "transcribe", tierKey: this.tierKey, wave: arr, opts: workerOpts },
      { transfer: [arr.buffer], onStatus, signal }
    );
    if (res && res.mode === "beam+LM") {
      this.lm = true;
      this.lmError = null;
    }
    return res;
  }

  /** Start a recording session in the worker. Optionally pass a MessagePort from AudioWorklet.
   *  livePreview=false runs the offline model on completed segments and returns text on stop.
   *
   *  dictation=true segments the stream at pauses instead: each finished segment is decoded once
   *  with the offline model (`mode`: "greedy" or "beam") and never revised, onPartial carries the
   *  finalized text (`stable`) and a preview of the segment still being spoken (`preview`), and
   *  audio is not kept unless retainAudio is set. onAutoStop({ reason }) fires after
   *  autoStopSilenceSec of continuous silence ("silence") or maxSessionSec in total
   *  ("max-duration"); the caller then stops the recording. Pass 0 to switch either limit off. */
  async startStream({
    useStreaming = true,
    livePreview = true,
    dictation = false,
    mode = "greedy",
    autoStopSilenceSec,
    maxSessionSec,
    retainAudio = false,
    audioPort = null,
    onPartial = null,
    onStatus = null,
    onAutoStop = null,
    signal = null,
  } = {}) {
    this.assertReady();
    if (streamOwner) throw new Error("Recording already active");
    streamOwner = this;
    this.streamId = nextStreamId++;
    this.onPartial = onPartial;
    this.onStatus = onStatus;
    this.onAutoStop = onAutoStop;
    const payload = { type: "start-stream", tierKey: this.tierKey, streamId: this.streamId, useStreaming, livePreview };
    if (dictation) Object.assign(payload, { dictation: true, mode, autoStopSilenceSec, maxSessionSec, retainAudio });
    try {
      return await callWorker(payload, { transfer: audioPort ? [audioPort] : [], onStatus, signal });
    } catch (error) {
      if (streamOwner === this) streamOwner = null;
      this.onPartial = this.onStatus = this.onAutoStop = null;
      throw error;
    }
  }

  /** Push a 16 kHz Float32Array PCM chunk directly (used when not streaming via AudioWorklet MessagePort). */
  pushChunk(pcm, finalChunk = false) {
    this.assertReady();
    if (streamOwner !== this) throw new Error("No active recording");
    const worker = getWorker();
    const arr = pcm instanceof Float32Array && pcm.byteLength === pcm.buffer.byteLength
      ? pcm : Float32Array.from(pcm);
    worker.postMessage({ type: "audio-chunk", pcm: arr, finalChunk }, [arr.buffer]);
  }

  /** Stop the active streaming session and run optional worker-side finalization. */
  async stopStream({ mode = "beam", finalize = true, waitFlushMs = 5000, onStatus = null, signal = null } = {}) {
    this.assertReady();
    if (streamOwner !== this || this.stopping) throw new Error("No active recording");
    this.stopping = true;
    try {
      return await callWorker(
        { type: "stop-stream", mode, finalize, waitFlushMs },
        { onStatus, signal }
      );
    } finally {
      this.stopping = false;
      if (streamOwner === this) streamOwner = null;
      this.onPartial = this.onStatus = this.onAutoStop = null;
    }
  }

  /** Stop the active recording and discard it. Audio that was not transcribed yet is never decoded. */
  async cancelStream() {
    this.assertReady();
    if (streamOwner !== this || this.stopping) throw new Error("No active recording");
    this.stopping = true;
    // Results that are already on their way are dropped from here on.
    this.onPartial = this.onStatus = this.onAutoStop = null;
    try {
      return await callWorker({ type: "cancel-stream" });
    } finally {
      this.stopping = false;
      if (streamOwner === this) streamOwner = null;
    }
  }
}

/** Decode any browser-readable audio to 16 kHz mono Float32Array. */
export async function decodeAudio(arrayBuffer, { clone = true } = {}) {
  const g = typeof window !== "undefined" ? window : globalThis;
  const OAC = g.OfflineAudioContext || g.webkitOfflineAudioContext;
  const AC = g.AudioContext || g.webkitAudioContext;

  let ctx = null;
  let closeable = false;
  if (OAC) {
    try {
      ctx = new OAC(1, 1, SAMPLE_RATE);
    } catch {
      ctx = null;
    }
  }
  if (!ctx && AC) {
    try {
      ctx = new AC({ sampleRate: SAMPLE_RATE });
      closeable = true;
    } catch {
      ctx = new AC();
      closeable = true;
    }
  }
  if (!ctx) throw new Error("Web Audio API is not supported in this browser");

  let buf;
  try {
    buf = await ctx.decodeAudioData(clone ? arrayBuffer.slice(0) : arrayBuffer);
  } finally {
    if (closeable && typeof ctx.close === "function") void ctx.close();
  }

  const channels = buf.numberOfChannels;
  if (buf.sampleRate === SAMPLE_RATE) {
    if (channels === 1) return buf.getChannelData(0);
    const mono = new Float32Array(buf.length);
    for (let c = 0; c < channels; c++) {
      const d = buf.getChannelData(c);
      for (let i = 0; i < d.length; i++) mono[i] += d[i] / channels;
    }
    return mono;
  }

  try {
    if (!OAC) throw new Error("OfflineAudioContext is not supported");
    const n = Math.max(1, Math.ceil(buf.duration * SAMPLE_RATE));
    const off = new OAC(1, n, SAMPLE_RATE);
    const src = off.createBufferSource();
    src.buffer = buf;
    src.connect(off.destination);
    src.start();
    return (await off.startRendering()).getChannelData(0);
  } catch {
    // Fallback for browsers that cannot render offline at 16 kHz: box-filter resample.
    let mono;
    if (channels === 1) {
      mono = buf.getChannelData(0);
    } else {
      mono = new Float32Array(buf.length);
      for (let c = 0; c < channels; c++) {
        const d = buf.getChannelData(c);
        for (let i = 0; i < d.length; i++) mono[i] += d[i] / channels;
      }
    }
    const ratio = buf.sampleRate / SAMPLE_RATE;
    const out = new Float32Array(Math.floor(mono.length / ratio));
    for (let i = 0; i < out.length; i++) {
      const a = Math.floor(i * ratio), b = Math.min(mono.length, Math.max(a + 1, Math.floor((i + 1) * ratio)));
      let sum = 0;
      for (let j = a; j < b; j++) sum += mono[j];
      out[i] = sum / (b - a);
    }
    return out;
  }
}
