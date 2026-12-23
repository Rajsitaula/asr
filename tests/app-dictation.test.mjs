// Dictate mode and Discard in the page, driven through the real event handlers of js/app.js with
// the browser APIs replaced at their boundary.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { Shrota } from "../js/engine.js";

const samples = JSON.parse(fs.readFileSync(new URL("../samples/samples.json", import.meta.url))).samples;
const benchmarks = JSON.parse(fs.readFileSync(new URL("../benchmarks.json", import.meta.url)));
const tick = () => new Promise((resolve) => setImmediate(resolve));

class Element extends EventTarget {
  style = {};
  dataset = {};
  children = [];
  classList = { add() {}, remove() {}, toggle() {} };
  setAttribute(name, value) { this[name] = value; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  click() { this.dispatchEvent(new Event("click")); }
  scrollIntoView() {}
}

let instance = 0;
async function mount(t) {
  const elements = new Map();
  const get = (id) => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const doc = new Element();
  doc.createElement = () => new Element();
  doc.querySelector = get;
  doc.querySelectorAll = (s) => (["#decoderSeg button", "#styleSeg button", "#liveSeg button"].includes(s) ? [get(s)] : []);
  get("#sampleFilter").value = "all";
  const log = [];
  const engine = { meta: {}, dispose: t.mock.fn(), loadLM: async () => { log.push("lm"); engine.lm = true; return true; } };
  t.mock.method(Shrota, "load", async () => engine);
  const browser = {
    document: doc,
    window: globalThis,
    fetch: async (url) => ({ ok: true, json: async () => (url === "benchmarks.json" ? benchmarks : { samples }) }),
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
  };
  for (const [key, value] of Object.entries(browser)) {
    const old = globalThis[key];
    globalThis[key] = value;
    t.after(() => { globalThis[key] = old; });
  }
  const timer = globalThis.setTimeout;
  t.mock.method(globalThis, "setTimeout", (...args) => timer(...args).unref());

  // Microphone, audio graph and worklet.
  const trackStop = t.mock.fn();
  const mediaDevices = { getUserMedia: t.mock.fn(async () => { log.push("mic"); return { getTracks: () => [{ stop: trackStop }] }; }) };
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: mediaDevices });
  t.after(() => { delete navigator.mediaDevices; });
  const node = { connect() {}, disconnect() {} };
  globalThis.AudioContext = class {
    audioWorklet = { addModule() {} };
    resume() {}
    close() {}
    createGain() { return { ...node, gain: {} }; }
    createAnalyser() { return { getByteTimeDomainData() {} }; }
    createMediaStreamSource() { return node; }
  };
  globalThis.AudioWorkletNode = class {
    constructor() {
      // Stands in for pcm-worklet.js: answers a flush the way the processor does.
      this.port = {
        postMessage: (data) => {
          if (data.type === "flush") queueMicrotask(() => this.port.onmessage?.({ data: { type: "flushed" } }));
        },
      };
    }
    connect() {}
    disconnect() {}
  };
  t.after(() => { delete globalThis.AudioContext; delete globalThis.AudioWorkletNode; });

  await import("../js/app.js?dictation=" + ++instance);
  await tick();
  return { get, doc, engine, log, trackStop, mediaDevices };
}

const key = (name) => Object.assign(new Event("keydown", { cancelable: true }), { key: name, code: name });

test("Dictate starts a dictation, shows final and pending words apart and stops when the worker asks", async (t) => {
  const { get, engine, trackStop } = await mount(t);
  const createUrl = t.mock.method(URL, "createObjectURL", () => "blob:audio");
  const live = get("#liveSeg button");
  live.dataset.live = "dictate";
  live.click();
  assert.match(get("#recHint").textContent, /finalized when you pause/);

  let options;
  engine.startStream = async (o) => {
    options = o;
    t.after(() => o.audioPort.close());
    return { streamingMode: "dictation", decoder: "greedy" };
  };
  const result = { devanagari: "नमस्ते संसार", romanized: { standard: "namaste sansar", casual: "namaste sansar" }, ms: 120, audioSec: 3, mode: "greedy", segments: 2 };
  engine.stopStream = t.mock.fn(async () => ({ result, pcm: new Float32Array(0), stats: { autoStop: "silence" } }));

  get("#recBtn").click();
  await tick();
  assert.equal(options.dictation, true);
  assert.equal(options.mode, "greedy");
  assert.equal(options.useStreaming, false);
  assert.equal(get("#recLabel").textContent, "Stop");
  assert.equal(get("#recCancel").hidden, false);
  assert.equal(get("#deva").textContent, "Listening…");
  assert.match(get("#status").textContent, /pause to finalize/);

  options.onPartial({
    streamingMode: "dictation",
    devanagari: "नमस्ते संसार",
    stable: { devanagari: "नमस्ते", romanized: { standard: "namaste", casual: "namaste" } },
    preview: { devanagari: "संसार", romanized: { standard: "sansar", casual: "sansar" } },
  });
  const [stable, pending] = get("#deva").children;
  assert.equal(stable, "नमस्ते");
  assert.deepEqual([pending.className, pending.textContent], ["pending", " संसार"]);
  assert.deepEqual(get("#rom").children.map((c) => c.textContent ?? c), ["namaste", " sansar"]);

  // Before anything is final the preview stands alone, without a leading space.
  options.onPartial({
    streamingMode: "dictation",
    devanagari: "नम",
    stable: { devanagari: "", romanized: { standard: "", casual: "" } },
    preview: { devanagari: "नम", romanized: { standard: "nam", casual: "nam" } },
  });
  assert.deepEqual(get("#deva").children.map((c) => c.textContent ?? c), ["नम"]);

  options.onAutoStop({ reason: "silence" });
  await tick();
  await tick();
  assert.equal(engine.stopStream.mock.callCount(), 1);
  assert.match(get("#toast").textContent, /Microphone turned off/);
  assert.equal(trackStop.mock.callCount(), 1);
  assert.equal(get("#deva").textContent, "नमस्ते संसार");
  assert.equal(get("#rom").textContent, "namaste sansar");
  // Dictation keeps no audio: nothing to play back.
  assert.equal(createUrl.mock.callCount(), 0);
  assert.equal(get("#player").hidden, true);
  assert.equal(get("#recLabel").textContent, "Record");
  assert.equal(get("#recCancel").hidden, true);
  assert.equal(get("#recBtn").disabled, false);
  // A late request from the finished dictation is ignored.
  options.onAutoStop({ reason: "silence" });
  await tick();
  assert.equal(engine.stopStream.mock.callCount(), 1);
});

test("Beam + LM dictation loads the language model before the microphone opens", async (t) => {
  const { get, engine, log } = await mount(t);
  get("#liveSeg button").dataset.live = "dictate";
  get("#liveSeg button").click();
  get("#decoderSeg button").dataset.mode = "beam";
  get("#decoderSeg button").click();
  let options;
  engine.startStream = async (o) => {
    options = o;
    log.push("start");
    t.after(() => o.audioPort.close());
    return { streamingMode: "dictation", decoder: "beam" };
  };
  engine.cancelStream = async () => ({ cancelled: true });
  get("#recBtn").click();
  await tick();
  await tick();
  assert.deepEqual(log, ["lm", "mic", "start"]);
  assert.equal(options.mode, "beam");
  get("#recCancel").click();
  await tick();
});

test("Escape and Discard throw a recording away: microphone released, nothing transcribed", async (t) => {
  const { get, doc, engine, trackStop } = await mount(t);
  engine.startStream = async (o) => {
    t.after(() => o.audioPort.close());
    return { streamingMode: "record-only" };
  };
  engine.stopStream = t.mock.fn();
  engine.cancelStream = t.mock.fn(async () => ({ cancelled: true }));

  for (const [round, discard] of [[1, () => doc.dispatchEvent(key("Escape"))], [2, () => get("#recCancel").click()]]) {
    get("#recBtn").click();
    await tick();
    assert.equal(get("#recLabel").textContent, "Stop");
    assert.equal(get("#recCancel").hidden, false);
    discard();
    // The microphone is released before the worker has answered.
    assert.equal(trackStop.mock.callCount(), round);
    await tick();
    assert.equal(engine.cancelStream.mock.callCount(), round);
    assert.equal(engine.stopStream.mock.callCount(), 0);
    assert.equal(get("#result").hidden, true);
    assert.equal(get("#toast").textContent, "Recording discarded.");
    assert.equal(get("#recLabel").textContent, "Record");
    assert.equal(get("#recCancel").hidden, true);
    assert.equal(get("#recBtn").disabled, false);
  }
  // With nothing recording, Escape does nothing.
  doc.dispatchEvent(key("Escape"));
  await tick();
  assert.equal(engine.cancelStream.mock.callCount(), 2);
});

test("the capture mode is remembered and unknown stored values fall back to Off", async (t) => {
  const saved = new Map([["shrota.live", "dictate"]]);
  globalThis.localStorage = { getItem: (k) => saved.get(k) ?? null, setItem: (k, v) => saved.set(k, v) };
  t.after(() => { delete globalThis.localStorage; });
  let { get } = await mount(t);
  assert.equal(get("#liveSeg button")["aria-pressed"], "false", "the single test button carries no mode yet");
  assert.match(get("#recHint").textContent, /finalized when you pause/);
  get("#liveSeg button").dataset.live = "on";
  get("#liveSeg button").click();
  assert.equal(saved.get("shrota.live"), "on");

  saved.set("shrota.live", "bogus");
  ({ get } = await mount(t));
  assert.match(get("#recHint").textContent, /transcribed when you stop/);
});
