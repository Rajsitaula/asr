// Pause-segmented recognizer. The first eight cases mirror Project Akshar's ShrotaRecognizerTest.kt
// one for one, so the web and Android segmenters are held to the same behaviour.
import assert from "node:assert/strict";
import test from "node:test";
import {
  SegmentingRecognizer,
  DEFAULT_RECOGNIZER_CONFIG,
  BLOCK_SAMPLES,
  MAX_CHUNK_SAMPLES,
  frameCount,
} from "../js/recognizer.js";
import { logMel } from "../js/features.js";

const RATE = 16000;
const CHUNK = RATE / 10;
const WORD = "शब्द";

/** Emits one word per decode and records how much audio each decode covered. */
function harness(config) {
  const decoded = [];
  const recognizer = new SegmentingRecognizer({
    config,
    decode: (pcm, { final }) => {
      decoded.push({ samples: pcm.length, final });
      return WORD;
    },
  });
  let phase = 0;
  const speech = (amplitude = 9000 / 32768) => {
    const out = new Float32Array(CHUNK);
    for (let i = 0; i < CHUNK; i++) out[i] = amplitude * Math.sin((2 * Math.PI * 300 * phase++) / RATE);
    return out;
  };
  const silence = () => new Float32Array(CHUNK);
  /** Feeds `chunks` 100 ms chunks and returns every result that is not "none". */
  const feed = async (chunks, source, options) => {
    const results = [];
    for (let i = 0; i < chunks; i++) {
      recognizer.accept(source(), options);
      const result = await recognizer.step();
      if (result.type !== "none") results.push(result);
    }
    return results;
  };
  return { recognizer, decoded, speech, silence, feed };
}

const texts = (results, type) => results.filter((r) => r.type === type).map((r) => r.text);

test("silence alone never reaches the model and never produces text", async () => {
  const { recognizer, decoded, silence, feed } = harness();
  assert.deepEqual(await feed(100, silence), []);
  assert.equal(decoded.length, 0);
  const last = await recognizer.finish();
  assert.deepEqual([last.type, last.text], ["final", ""]);
  assert.equal(decoded.length, 0);
  assert.ok(recognizer.samplesSinceSpeech >= 9 * RATE);
});

test("speech followed by a pause is previewed and then finalized exactly once", async () => {
  const { recognizer, speech, silence, feed } = harness();
  const during = await feed(20, speech);
  assert.ok(during.length > 0 && during.every((r) => r.type === "partial"));
  const after = await feed(10, silence);
  assert.deepEqual(texts(after, "final"), [WORD]);
  // The finalized segment is gone: more silence and stop produce nothing further.
  assert.deepEqual(await feed(20, silence), []);
  assert.equal((await recognizer.finish()).text, "");
});

test("previews are throttled and can be suppressed when the caller is behind", async () => {
  const { recognizer, decoded, speech, feed } = harness();
  await feed(20, speech);
  const previews = decoded.length;
  assert.ok(previews >= 1 && previews <= 3, `expected a few previews in two seconds but got ${previews}`);
  for (let i = 0; i < 20; i++) {
    recognizer.accept(speech());
    assert.equal((await recognizer.step({ allowPartial: false })).type, "none");
  }
  assert.equal(decoded.length, previews);
});

test("stop finalizes the words spoken so far", async () => {
  const { recognizer, speech, feed } = harness();
  await feed(15, speech);
  assert.equal((await recognizer.finish()).text, WORD);
  assert.equal((await recognizer.finish()).text, "");
});

test("cancel discards buffered speech without decoding it", async () => {
  const { recognizer, decoded, speech, feed } = harness();
  await feed(5, speech);
  const decodes = decoded.length;
  recognizer.reset();
  assert.equal(decoded.length, decodes);
  assert.equal(recognizer.bufferedSamples, 0);
  assert.equal((await recognizer.finish()).text, "");
  assert.equal(decoded.length, decodes);
});

test("a very short noise burst is not treated as speech", async () => {
  const { recognizer, decoded, silence, feed } = harness();
  const click = new Float32Array(CHUNK);
  click.fill(12000 / 32768, 0, 640);
  recognizer.accept(click);
  await recognizer.step();
  assert.deepEqual(texts(await feed(12, silence), "final"), [""]);
  assert.equal(decoded.length, 0);
});

test("continuous speech is split so memory and decode size stay bounded", async () => {
  const { recognizer, decoded, speech } = harness();
  const maxSamples = DEFAULT_RECOGNIZER_CONFIG.maxSegmentSamples + CHUNK;
  const finals = [];
  let peak = 0;
  for (let i = 0; i < 400; i++) {
    recognizer.accept(speech());
    peak = Math.max(peak, recognizer.bufferedSamples);
    const result = await recognizer.step();
    if (result.type === "final") finals.push(result.text);
  }
  assert.ok(finals.length >= 3, `40 s of speech should be split several times, got ${finals.length}`);
  assert.ok(finals.every((text) => text === WORD));
  assert.ok(decoded.every((d) => d.samples <= maxSamples));
  assert.ok(peak <= maxSamples, `buffer peaked at ${peak} samples`);
});

test("two utterances separated by a pause produce two final segments in order", async () => {
  const { speech, silence, feed } = harness();
  const results = [
    ...(await feed(12, speech)),
    ...(await feed(10, silence)),
    ...(await feed(12, speech)),
    ...(await feed(10, silence)),
  ];
  assert.deepEqual(texts(results, "final"), [WORD, WORD]);
});

test("previews decode with final=false and finished segments with final=true", async () => {
  const { recognizer, decoded, speech, silence, feed } = harness();
  await feed(20, speech);
  assert.ok(decoded.length > 0 && decoded.every((d) => d.final === false));
  await feed(10, silence);
  assert.equal(decoded.at(-1).final, true);
  await feed(10, speech);
  await recognizer.finish();
  assert.equal(decoded.at(-1).final, true);
});

test("a forced split lands on the quietest recent block, not mid-word", async () => {
  const { recognizer, speech } = harness();
  const finals = [];
  // 95 chunks of speech with one 60 ms dip at 10.0 s: too short to end the segment by itself.
  for (let i = 0; i < 125 && finals.length === 0; i++) {
    const chunk = speech();
    if (i === 100) chunk.fill(0, 0, 3 * BLOCK_SAMPLES);
    recognizer.accept(chunk);
    const result = await recognizer.step();
    if (result.type === "final") finals.push(result);
  }
  assert.equal(finals.length, 1);
  assert.ok(
    finals[0].samples >= 100 * CHUNK && finals[0].samples < 100 * CHUNK + 3 * BLOCK_SAMPLES,
    `split at sample ${finals[0].samples}`,
  );
  // The audio after the split is kept for the next segment.
  assert.equal(recognizer.bufferedSamples, 120 * CHUNK - finals[0].samples);
});

test("room noise lifted by a reported capture gain is not mistaken for speech", async () => {
  const noise = (seed) => {
    let state = seed;
    const out = new Float32Array(CHUNK);
    for (let i = 0; i < CHUNK; i++) {
      state = (state * 1664525 + 1013904223) >>> 0;
      out[i] = (state / 2 ** 32 - 0.5) * 0.2; // RMS about 0.058 after a +21.6 dB boost
    }
    return out;
  };
  const boosted = { gainStart: 12, gainEnd: 12 };

  const aware = harness();
  for (let i = 0; i < 40; i++) {
    aware.recognizer.accept(noise(i + 1), boosted);
    assert.equal((await aware.recognizer.step()).type, "none");
  }
  assert.equal(aware.decoded.length, 0);
  // A pause filled with the same boosted noise still ends the utterance.
  await aware.feed(12, aware.speech);
  const finals = [];
  for (let i = 0; i < 12; i++) {
    aware.recognizer.accept(noise(100 + i), boosted);
    const result = await aware.recognizer.step();
    if (result.type === "final") finals.push(result.text);
  }
  assert.deepEqual(finals, [WORD]);

  // Without the gain hint the same samples look like speech, which is why the hint exists.
  const unaware = harness();
  for (let i = 0; i < 40; i++) {
    unaware.recognizer.accept(noise(i + 1));
    await unaware.recognizer.step();
  }
  assert.ok(unaware.decoded.length > 0);
});

test("a ramped gain is divided out block by block", async () => {
  const { recognizer, speech } = harness();
  const quiet = speech(0.002);
  for (let i = 0; i < quiet.length; i++) quiet[i] *= 1 + (11 * i) / (quiet.length - 1);
  recognizer.accept(quiet, { gainStart: 1, gainEnd: 12 });
  await recognizer.step();
  assert.ok(Math.abs(recognizer.level - 0.002 * Math.SQRT1_2) < 2e-4, `level ${recognizer.level}`);
  assert.equal(recognizer.samplesSinceSpeech, CHUNK);
});

test("overlapping calls are rejected while a decode is still running", async () => {
  const gate = Promise.withResolvers();
  const recognizer = new SegmentingRecognizer({ decode: () => gate.promise });
  const tone = new Float32Array(MAX_CHUNK_SAMPLES);
  for (let i = 0; i < tone.length; i++) tone[i] = 0.3 * Math.sin((2 * Math.PI * 300 * i) / RATE);
  recognizer.accept(tone);
  const pending = recognizer.step();
  assert.throws(() => recognizer.accept(tone), /decoding/);
  assert.throws(() => recognizer.reset(), /decoding/);
  await assert.rejects(recognizer.finish(), /decoding/);
  gate.resolve(WORD);
  assert.deepEqual(await pending, { type: "partial", text: WORD, samples: MAX_CHUNK_SAMPLES });
  recognizer.accept(tone);
});

test("a failed decode leaves the recognizer usable and the audio intact", async () => {
  let fail = true;
  const recognizer = new SegmentingRecognizer({
    decode: () => {
      if (fail) throw new Error("inference failed");
      return WORD;
    },
  });
  const tone = new Float32Array(MAX_CHUNK_SAMPLES);
  for (let i = 0; i < tone.length; i++) tone[i] = 0.3 * Math.sin((2 * Math.PI * 300 * i) / RATE);
  recognizer.accept(tone);
  await assert.rejects(recognizer.step(), /inference failed/);
  assert.equal(recognizer.bufferedSamples, MAX_CHUNK_SAMPLES);
  fail = false;
  assert.equal((await recognizer.finish()).text, WORD);
});

test("input limits and configuration are validated", () => {
  assert.throws(() => new SegmentingRecognizer(), /decode function/);
  assert.throws(() => new SegmentingRecognizer({ decode: () => "", config: { minSpeechRms: NaN } }), /minSpeechRms/);
  const recognizer = new SegmentingRecognizer({ decode: () => "" });
  assert.throws(() => recognizer.accept(new Float32Array(MAX_CHUNK_SAMPLES + 1)), /too large/);
  const full = new Float32Array(MAX_CHUNK_SAMPLES).fill(0.2);
  for (let i = 0; i < 14; i++) recognizer.accept(full);
  assert.throws(() => recognizer.accept(full), /step\(\) must run/);
});

test("frameCount agrees with the log-mel front end", () => {
  const cmvn = { mean: new Array(80).fill(0), std: new Array(80).fill(1) };
  for (const samples of [0, 159, 160, 161, 400, 3040, 3200, 16000, 16001]) {
    assert.equal(frameCount(samples), logMel(new Float32Array(samples), cmvn).frames, `${samples} samples`);
  }
});
