// Main-thread recording sessions: dictation options, discard, and the guarantee that events of a
// stopped, discarded or replaced recording never reach the next one.
import assert from "node:assert/strict";
import test from "node:test";
import { Shrota } from "../js/engine.js";

const workers = [];
globalThis.document = { baseURI: "https://example.test/" };
globalThis.Worker = class {
  messages = [];
  constructor() { workers.push(this); }
  postMessage(message) { this.messages.push(message); }
  reply(data = {}) {
    this.onmessage({ data: { type: "response", ok: true, id: this.messages.at(-1).id, data } });
  }
  emit(data) { this.onmessage({ data }); }
  terminate() {}
};

async function load() {
  const ready = Shrota.load();
  workers.at(-1).reply();
  return ready;
}

async function start(engine, options) {
  const worker = workers.at(-1);
  const started = engine.startStream(options);
  const request = worker.messages.at(-1);
  worker.reply({ streamingMode: options?.dictation ? "dictation" : "stateful" });
  await started;
  return request;
}

test("a plain recording sends no dictation options", async () => {
  const engine = await load();
  const request = await start(engine, { useStreaming: true, livePreview: true });
  assert.deepEqual(Object.keys(request).sort(), ["id", "livePreview", "streamId", "tierKey", "type", "useStreaming"]);
  const stop = engine.stopStream();
  workers.at(-1).reply();
  await stop;
});

test("dictation passes its decoder and limits to the worker", async () => {
  const engine = await load();
  const request = await start(engine, { dictation: true, mode: "beam", autoStopSilenceSec: 5, maxSessionSec: 60 });
  assert.equal(request.type, "start-stream");
  assert.equal(request.dictation, true);
  assert.equal(request.mode, "beam");
  assert.equal(request.autoStopSilenceSec, 5);
  assert.equal(request.maxSessionSec, 60);
  assert.equal(request.retainAudio, false);
  const stop = engine.stopStream();
  workers.at(-1).reply();
  await stop;
});

test("events reach the recording they belong to and no other", async () => {
  const engine = await load();
  const worker = workers.at(-1);
  const seen = [];
  const callbacks = (tag) => ({
    onPartial: (e) => seen.push([tag, "partial", e.devanagari]),
    onAutoStop: (e) => seen.push([tag, "auto-stop", e.reason]),
    onStatus: (text) => seen.push([tag, "status", text]),
  });

  const first = await start(engine, { dictation: true, ...callbacks("first") });
  worker.emit({ type: "partial", streamId: first.streamId, devanagari: "नमस्ते" });
  worker.emit({ type: "stream-auto-stop", streamId: first.streamId, reason: "silence" });
  worker.emit({ type: "stream-error", streamId: first.streamId, streamingMode: "dictation", error: "boom" });
  assert.deepEqual(seen, [
    ["first", "partial", "नमस्ते"],
    ["first", "auto-stop", "silence"],
    ["first", "status", "Recognition stopped. Press Stop to keep the text so far."],
  ]);
  const stop = engine.stopStream();
  worker.reply();
  await stop;

  seen.length = 0;
  const second = await start(engine, { dictation: true, ...callbacks("second") });
  assert.notEqual(second.streamId, first.streamId);
  // Late events of the first recording arrive after the second one started.
  worker.emit({ type: "partial", streamId: first.streamId, devanagari: "पुरानो" });
  worker.emit({ type: "stream-auto-stop", streamId: first.streamId, reason: "silence" });
  worker.emit({ type: "stream-error", streamId: first.streamId, error: "old" });
  assert.deepEqual(seen, []);
  worker.emit({ type: "partial", streamId: second.streamId, devanagari: "नयाँ" });
  // Workers that do not tag their events (older builds) keep working.
  worker.emit({ type: "partial", devanagari: "ट्याग बिना" });
  assert.deepEqual(seen, [["second", "partial", "नयाँ"], ["second", "partial", "ट्याग बिना"]]);
  const stop2 = engine.stopStream();
  worker.reply();
  await stop2;
  worker.emit({ type: "partial", streamId: second.streamId, devanagari: "ढिलो" });
  assert.equal(seen.length, 2);
});

test("discarding frees the recorder and silences results that are still on their way", async () => {
  const engine = await load();
  const worker = workers.at(-1);
  const seen = [];
  await assert.rejects(engine.cancelStream(), /No active recording/);
  const request = await start(engine, { onPartial: (e) => seen.push(e.devanagari) });
  const cancelling = engine.cancelStream();
  assert.equal(worker.messages.at(-1).type, "cancel-stream");
  await assert.rejects(engine.stopStream(), /No active recording/);
  await assert.rejects(engine.cancelStream(), /No active recording/);
  worker.emit({ type: "partial", streamId: request.streamId, devanagari: "रद्द" });
  worker.reply({ cancelled: true });
  assert.deepEqual(await cancelling, { cancelled: true });
  assert.deepEqual(seen, []);
  // The engine can record again and can be disposed.
  await start(engine, {});
  const stop = engine.stopStream();
  worker.reply();
  await stop;
  const release = engine.dispose();
  worker.reply();
  await release;
});
