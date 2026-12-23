// Pause-segmented dictation, discard and safe disposal, exercised through the worker's message
// handler with the real Tiny v9 GGUF model and the bundled sample clips. No network, no ONNX Runtime.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const RATE = 16000;
const CHUNK = 5120; // one microphone worklet packet, 320 ms
const TIER = "http://localhost/model_tiny_v8/";
const FIRST = "धर्मशाला पनि बनाउन";
const SECOND = "महाभारतमा लेखिएको छ कि";

function readWav(name) {
  const buf = fs.readFileSync(path.join(ROOT, "samples", name));
  for (let off = 12; off + 8 <= buf.length; ) {
    const id = buf.toString("ascii", off, off + 4);
    const size = buf.readUInt32LE(off + 4);
    if (id === "data") {
      const out = new Float32Array(Math.floor(size / 2));
      for (let i = 0; i < out.length; i++) out[i] = buf.readInt16LE(off + 8 + i * 2) / 32768;
      return out;
    }
    off += 8 + size + (size & 1);
  }
  throw new Error(`${name}: no data chunk`);
}

function join(...parts) {
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

const silence = (seconds) => new Float32Array(Math.round(seconds * RATE));
const clipA = readWav("test_slr54_03.wav");
const clipB = readWav("test_slr54_04.wav");

const fetched = [];
globalThis.fetch = async (url) => {
  fetched.push(String(url));
  const local = path.join(ROOT, new URL(String(url)).pathname.replace(/^\/+/, ""));
  if (!fs.existsSync(local) || fs.statSync(local).isDirectory()) return { ok: false, status: 404, headers: new Headers() };
  const bytes = fs.readFileSync(local);
  return {
    ok: true,
    status: 200,
    headers: new Headers({ "content-length": String(bytes.byteLength) }),
    body: null,
    json: async () => JSON.parse(bytes.toString("utf8")),
    arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
  };
};
const posted = [];
globalThis.self = { postMessage: (msg) => posted.push(msg) };
const { handleWorkerMessage, clearTiers } = await import("../js/asr-worker.js");

let nextId = 1;
async function rpc(payload, ports = []) {
  const id = nextId++;
  await handleWorkerMessage({ data: { ...payload, id }, ports });
  const resp = posted.find((m) => m.type === "response" && m.id === id);
  assert.ok(resp, `missing response for ${payload.type}`);
  if (!resp.ok) throw new Error(resp.error);
  return resp.data;
}

const nextTask = () => new Promise((resolve) => setImmediate(resolve));

/** Sends audio as microphone packets. `realtime` lets the worker finish each packet first. */
async function speak(wave, { realtime = true, final = true } = {}) {
  for (let p = 0; p < wave.length; p += CHUNK) {
    const last = p + CHUNK >= wave.length;
    await handleWorkerMessage({ data: { type: "audio-chunk", pcm: wave.slice(p, p + CHUNK), finalChunk: final && last } });
    if (realtime) await nextTask();
  }
}

async function loadTier(options = {}) {
  await rpc({ type: "load", tierKey: TIER, baseUrl: TIER, pageBase: "http://localhost/", preferGguf: true, ...options });
}

test.before(() => loadTier());
test.after(async () => {
  await rpc({ type: "dispose", tierKey: TIER }).catch(() => {});
  clearTiers();
});

test("each utterance is finalized at its pause, previewed while spoken, and never revised", async () => {
  const start = await rpc({ type: "start-stream", tierKey: TIER, streamId: 41, dictation: true });
  assert.deepEqual(start, { streamingMode: "dictation", decoder: "greedy" });
  const mark = posted.length;
  await speak(join(clipA, silence(1.2), clipB));
  const events = posted.slice(mark).filter((m) => m.type === "partial");
  const stop = await rpc({ type: "stop-stream", mode: "greedy" });

  assert.ok(events.every((m) => m.streamingMode === "dictation" && m.streamId === 41));
  const previews = events.filter((m) => !m.segmentFinal);
  assert.ok(previews.length >= 2, `expected previews while speaking, got ${previews.length}`);
  assert.ok(previews.every((m) => m.devanagari === [m.stable.devanagari, m.preview.devanagari].filter(Boolean).join(" ")));
  // A preview is only sent when its text changed.
  assert.ok(previews.every((m, i) => i === 0 || m.devanagari !== previews[i - 1].devanagari));
  // The first sentence is final while the second is still being spoken, and stays untouched.
  const finals = events.filter((m) => m.segmentFinal);
  assert.equal(finals[0].stable.devanagari, FIRST);
  assert.equal(finals[0].preview.devanagari, "");
  assert.ok(finals[0].stable.romanized.standard.length > 0);
  const later = events.slice(events.indexOf(finals[0]) + 1);
  assert.ok(later.length > 0 && later.every((m) => m.stable.devanagari.startsWith(FIRST)));
  assert.ok(later.some((m) => m.preview.devanagari && m.stable.devanagari === FIRST));

  assert.equal(stop.result.devanagari, `${FIRST} ${SECOND}`);
  assert.equal(stop.result.segments, 2);
  assert.equal(stop.result.mode, "greedy");
  assert.equal(stop.result.romanized.casual.length > 0, true);
  assert.ok(Math.abs(stop.result.audioSec - (clipA.length + clipB.length) / RATE - 1.2) < 0.01);
  assert.equal(stop.stats.streamingMode, "dictation");
  assert.equal(stop.stats.autoStop, null);
  assert.equal(stop.stats.inferenceError, null);
  // Audio is not kept once its segment is final.
  assert.equal(stop.pcm.length, 0);
});

test("dictation matches whole-clip offline decoding on a clip without pauses", async () => {
  const offline = await rpc({ type: "transcribe", tierKey: TIER, wave: clipB.slice(), opts: { mode: "greedy" } });
  await rpc({ type: "start-stream", tierKey: TIER, dictation: true });
  await speak(clipB);
  const stop = await rpc({ type: "stop-stream" });
  assert.equal(stop.result.devanagari, offline.devanagari);
  assert.equal(stop.result.devanagari, SECOND);
});

test("audio that arrives in a burst gets no previews but the same final text", async () => {
  await rpc({ type: "start-stream", tierKey: TIER, dictation: true });
  const mark = posted.length;
  await speak(join(clipA, silence(1.2), clipB), { realtime: false });
  const stop = await rpc({ type: "stop-stream" });
  const events = posted.slice(mark).filter((m) => m.type === "partial");
  assert.equal(events.filter((m) => !m.segmentFinal).length, 0);
  assert.equal(stop.result.devanagari, `${FIRST} ${SECOND}`);
});

test("silence and clicks never reach the model", async () => {
  await rpc({ type: "start-stream", tierKey: TIER, dictation: true, autoStopSilenceSec: 0 });
  const mark = posted.length;
  const click = silence(3);
  click.fill(0.4, RATE, RATE + 640);
  await speak(join(silence(4), click));
  const stop = await rpc({ type: "stop-stream" });
  assert.equal(stop.result.devanagari, "");
  assert.equal(stop.stats.chunks, 0, "no decode may run on silence");
  assert.equal(posted.slice(mark).some((m) => m.type === "partial" && m.devanagari), false);
});

test("the microphone is released after continuous silence and at the session limit", async () => {
  await rpc({ type: "start-stream", tierKey: TIER, streamId: 7, dictation: true, autoStopSilenceSec: 1 });
  let mark = posted.length;
  await speak(join(clipA, silence(2.5)), { final: false });
  let stops = posted.slice(mark).filter((m) => m.type === "stream-auto-stop");
  assert.deepEqual(stops, [{ type: "stream-auto-stop", reason: "silence", streamId: 7 }]);
  // The request to stop does not lose the sentence that was already spoken.
  let stop = await rpc({ type: "stop-stream" });
  assert.equal(stop.result.devanagari, FIRST);
  assert.equal(stop.stats.autoStop, "silence");

  await rpc({ type: "start-stream", tierKey: TIER, dictation: true, autoStopSilenceSec: 0, maxSessionSec: 2 });
  mark = posted.length;
  await speak(clipA, { final: false });
  stops = posted.slice(mark).filter((m) => m.type === "stream-auto-stop");
  assert.deepEqual(stops.map((m) => m.reason), ["max-duration"]);
  stop = await rpc({ type: "stop-stream" });
  assert.equal(stop.result.devanagari, FIRST);
  assert.equal(stop.stats.autoStop, "max-duration");
});

test("a dictation whose last microphone packet is lost still returns the finalized text", async () => {
  const { port1, port2 } = new MessageChannel();
  try {
    await rpc({ type: "start-stream", tierKey: TIER, dictation: true }, [port2]);
    const mark = posted.length;
    const wave = join(clipA, silence(1.2));
    for (let p = 0; p < wave.length; p += CHUNK) {
      const pcm = wave.slice(p, p + CHUNK);
      // The worklet reports the gain it applied; a neutral gain must behave like none at all.
      port1.postMessage({ type: "audio-chunk", pcm, finalChunk: false, gainStart: 1, gainEnd: 1 }, [pcm.buffer]);
    }
    for (let i = 0; i < 2000 && !posted.slice(mark).some((m) => m.segmentFinal); i++) await nextTask();
    assert.equal(posted.slice(mark).find((m) => m.segmentFinal)?.stable.devanagari, FIRST);
    const stop = await rpc({ type: "stop-stream", waitFlushMs: 20 });
    assert.equal(stop.result.devanagari, FIRST);
    assert.equal(stop.stats.finalReceived, false);
  } finally {
    port1.close();
  }
});

test("retainAudio returns the recording for playback", async () => {
  await rpc({ type: "start-stream", tierKey: TIER, dictation: true, retainAudio: true });
  await speak(clipA);
  const stop = await rpc({ type: "stop-stream" });
  assert.equal(stop.pcm.length, clipA.length);
  assert.equal(stop.result.devanagari, FIRST);
});

test("Beam + LM decodes finished segments and is fetched before the first word", async () => {
  const lmFetches = () => fetched.filter((u) => u.endsWith("lm.bin.gz")).length;
  assert.equal(lmFetches(), 0);
  const start = await rpc({ type: "start-stream", tierKey: TIER, dictation: true, mode: "beam" });
  assert.equal(start.decoder, "beam");
  assert.equal(lmFetches(), 1);
  await speak(join(clipA, silence(1.2), clipB));
  const stop = await rpc({ type: "stop-stream" });
  assert.equal(stop.result.mode, "beam+LM");
  assert.equal(stop.result.devanagari, `${FIRST} ${SECOND}`);
  assert.equal(lmFetches(), 1);
});

test("discarding a dictation decodes nothing more and frees the recorder", async () => {
  await rpc({ type: "start-stream", tierKey: TIER, dictation: true });
  await speak(clipA.subarray(0, 2 * RATE), { final: false });
  const mark = posted.length;
  assert.deepEqual(await rpc({ type: "cancel-stream" }), { cancelled: true, streamingMode: "dictation" });
  // Late packets of the discarded recording are ignored.
  await speak(clipA.subarray(2 * RATE), { final: true });
  assert.equal(posted.slice(mark).some((m) => m.type === "partial"), false);
  assert.deepEqual(await rpc({ type: "cancel-stream" }), { cancelled: false });
  assert.deepEqual(await rpc({ type: "stop-stream" }), { result: null, pcm: new Float32Array(0), stats: null });
  // A fresh recording starts clean: nothing of the discarded one leaks into it.
  await rpc({ type: "start-stream", tierKey: TIER, dictation: true });
  await speak(clipB);
  assert.equal((await rpc({ type: "stop-stream" })).result.devanagari, SECOND);
});

test("discarding a normal recording skips transcription", async () => {
  await rpc({ type: "start-stream", tierKey: TIER, livePreview: false });
  await speak(clipA, { final: false });
  const mark = posted.length;
  assert.deepEqual(await rpc({ type: "cancel-stream" }), { cancelled: true, streamingMode: "record-only" });
  assert.equal(posted.slice(mark).some((m) => m.type === "status" || m.type === "partial"), false);
  // The recorder is free again and the next recording contains only its own audio.
  await rpc({ type: "start-stream", tierKey: TIER, livePreview: false });
  await speak(clipB);
  const stop = await rpc({ type: "stop-stream", mode: "greedy" });
  assert.equal(stop.result.devanagari, SECOND);
  assert.equal(stop.pcm.length, clipB.length);
});

test("disposing a model waits for transcription that is still running", async () => {
  const long = join(clipA, clipB, clipA, clipB, clipA, clipB, clipA, clipB); // 28 s: two offline segments
  assert.ok(long.length > 22 * RATE);
  const transcribing = rpc({ type: "transcribe", tierKey: TIER, wave: long, opts: { mode: "greedy" } });
  const disposing = rpc({ type: "dispose", tierKey: TIER });
  const result = await transcribing;
  assert.ok(result.devanagari.includes(FIRST) && result.devanagari.includes(SECOND));
  await disposing;
  await assert.rejects(rpc({ type: "transcribe", tierKey: TIER, wave: clipA.slice() }), /not loaded/);
  await loadTier();
});

test("a model cannot be disposed underneath an active dictation", async () => {
  await rpc({ type: "start-stream", tierKey: TIER, dictation: true });
  await assert.rejects(rpc({ type: "dispose", tierKey: TIER }), /Stop recording before disposal/);
  await rpc({ type: "cancel-stream" });
});
