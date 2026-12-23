#!/usr/bin/env node
// Compares whole-clip offline decoding with pause-segmented dictation on the bundled sample
// clips, through the same worker code the browser runs (GGUF runtime, no network).
//
//   node tools/bench_dictation.mjs [model_dir] [--beam] [--chunk-ms 320]
//
// It reports word error rate for both paths, how often dictation reproduces the offline
// transcript exactly, and decode latency. Timings describe the machine it runs on, never a
// browser or a phone. Ported from Project Akshar's ShrotaBench.kt.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const flag = (name) => args.includes(name);
const option = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const positional = args.filter((a, i) => !a.startsWith("--") && args[i - 1] !== "--chunk-ms");
const modelDir = (positional[0] || "model_tiny_v8").replace(/\/+$/, "");
const mode = flag("--beam") ? "beam" : "greedy";
const chunkSamples = Math.round((Number(option("--chunk-ms", 320)) / 1000) * 16000);

function readWav(file) {
  const buf = fs.readFileSync(file);
  for (let off = 12; off + 8 <= buf.length; ) {
    const id = buf.toString("ascii", off, off + 4);
    const size = buf.readUInt32LE(off + 4);
    if (id === "data") {
      const out = new Float32Array(Math.floor(Math.min(size, buf.length - off - 8) / 2));
      for (let i = 0; i < out.length; i++) out[i] = buf.readInt16LE(off + 8 + i * 2) / 32768;
      return out;
    }
    off += 8 + size + (size & 1);
  }
  throw new Error(`${file}: no data chunk`);
}

function wordErrors(reference, hypothesis) {
  const r = reference.trim().split(/\s+/).filter(Boolean);
  const h = hypothesis.trim().split(/\s+/).filter(Boolean);
  let d = Array.from({ length: h.length + 1 }, (_, j) => j);
  for (let i = 1; i <= r.length; i++) {
    const next = [i];
    for (let j = 1; j <= h.length; j++) {
      next[j] = Math.min(d[j] + 1, next[j - 1] + 1, d[j - 1] + (r[i - 1] === h[j - 1] ? 0 : 1));
    }
    d = next;
  }
  return [d[h.length], r.length];
}

const percentile = (values, p) => {
  if (!values.length) return NaN;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))];
};

// The worker fetches model files by URL. Serve them from the working tree instead.
globalThis.fetch = async (url) => {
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
const { handleWorkerMessage } = await import("../js/asr-worker.js");

let nextId = 1;
async function rpc(payload) {
  const id = nextId++;
  await handleWorkerMessage({ data: { ...payload, id }, ports: [] });
  const resp = posted.find((m) => m.type === "response" && m.id === id);
  if (!resp?.ok) throw new Error(resp?.error || `no response to ${payload.type}`);
  return resp.data;
}

const tierKey = `http://localhost/${modelDir}/`;
const loadStart = performance.now();
const info = await rpc({ type: "load", tierKey, baseUrl: tierKey, pageBase: "http://localhost/", preferGguf: true, loadLm: mode === "beam" });
const loadMs = performance.now() - loadStart;
const samples = JSON.parse(fs.readFileSync(path.join(ROOT, "samples/samples.json"), "utf8")).samples;

let words = 0, offlineErrors = 0, liveErrors = 0, identical = 0, audioSec = 0, offlineMs = 0, liveMs = 0;
const previewMs = [], finalizeMs = [];
for (const sample of samples) {
  const wave = readWav(path.join(ROOT, sample.file));
  audioSec += wave.length / 16000;

  const offline = await rpc({ type: "transcribe", tierKey, wave, opts: { mode } });
  offlineMs += offline.ms;

  // autoStopSilenceSec 0: a benchmark has no user to release the microphone for.
  await rpc({ type: "start-stream", tierKey, dictation: true, mode, autoStopSilenceSec: 0, maxSessionSec: 0 });
  const mark = posted.length;
  for (let p = 0; p < wave.length; p += chunkSamples) {
    await handleWorkerMessage({ data: { type: "audio-chunk", pcm: wave.subarray(p, p + chunkSamples), finalChunk: p + chunkSamples >= wave.length } });
    // Let the worker finish this chunk first, as it would between two real microphone packets.
    // Chunks sent in one burst count as "recognition is behind" and get no previews.
    await new Promise((resolve) => setImmediate(resolve));
  }
  const stopStart = performance.now();
  const live = await rpc({ type: "stop-stream" });
  finalizeMs.push(performance.now() - stopStart);
  liveMs += live.result.ms;
  for (const m of posted.slice(mark)) {
    if (m.type === "partial") (m.segmentFinal ? finalizeMs : previewMs).push(m.chunkMs);
  }

  const [eo, n] = wordErrors(sample.ref, offline.devanagari);
  const [el] = wordErrors(sample.ref, live.result.devanagari);
  words += n;
  offlineErrors += eo;
  liveErrors += el;
  if (offline.devanagari === live.result.devanagari) identical++;
  console.log(`${path.basename(sample.file)}\n  ref    : ${sample.ref}\n  offline: ${offline.devanagari}\n  live   : ${live.result.devanagari}  [${live.result.segments} segment(s)]`);
}
await rpc({ type: "dispose", tierKey });

const pct = (errors) => ((100 * errors) / words).toFixed(1);
console.log("---");
console.log(`model=${modelDir} backend=${info.backend} decoder=${mode} chunk=${chunkSamples} samples arch=${process.arch} node=${process.version}`);
console.log(`clips=${samples.length} audio=${audioSec.toFixed(1)}s words=${words} model load=${loadMs.toFixed(0)} ms`);
console.log(`WER offline whole clip:        ${pct(offlineErrors)}%`);
console.log(`WER dictation (pause segments): ${pct(liveErrors)}%`);
console.log(`dictation text identical to offline: ${identical}/${samples.length} clips`);
console.log(`RTF offline: ${(offlineMs / 1000 / audioSec).toFixed(3)}  dictation incl. previews: ${(liveMs / 1000 / audioSec).toFixed(3)}`);
console.log(`preview decode ms: p50=${percentile(previewMs, 0.5).toFixed(0)} p95=${percentile(previewMs, 0.95).toFixed(0)} n=${previewMs.length}`);
console.log(`finalize decode ms: p50=${percentile(finalizeMs, 0.5).toFixed(0)} p95=${percentile(finalizeMs, 0.95).toFixed(0)} n=${finalizeMs.length}`);
