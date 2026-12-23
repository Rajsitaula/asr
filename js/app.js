import { Shrota, decodeAudio } from "./engine.js";
import { wer } from "./ctc.js";
import { enhanceWave, meterPercentFromByteTimeDomain } from "./audio-enhance.js";
import { Romanizer } from "./romanize.js";

const romanizers = { standard: new Romanizer("standard"), casual: new Romanizer("casual") };

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const MODELS = {
  model_swara: { label: "Shrota Swara (27.7M)", dir: "https://huggingface.co/NikitHamal/shrota-swara/resolve/main" },
  model_tiny_v8: { label: "Shrota Tiny v9 (27.7M)", dir: "https://huggingface.co/NikitHamal/shrota-tiny-v9/resolve/main" },
  model_tiny_v85: { label: "Shrota Tiny v8.5 (27.7M)", dir: "https://huggingface.co/NikitHamal/shrota-tiny-v8.5/resolve/main" },
};
const MAX_BYTES = 200 * 1024 * 1024;
const LIVE_MODES = ["off", "on", "dictate"];
const DATASETS = { test_fleurs: "FLEURS", test_slr54: "OpenSLR54", test_cv17: "Common Voice 17", test_iv: "IndicVoices" };

const store = {
  get(k, d) { try { return localStorage.getItem("shrota." + k) || d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("shrota." + k, v); } catch { /* storage can be blocked */ } },
};
const state = {
  asr: null,
  loading: null,
  lmLoading: null,
  downloadController: null,
  busy: false,
  recording: null,
  mode: store.get("decoder", "greedy") === "beam" ? "beam" : "greedy",
  style: store.get("style", "standard") === "casual" ? "casual" : "standard",
  // Live captions are opt-in. By default the offline transcript appears on stop.
  // "dictate" finalizes each sentence at a pause and releases the microphone after silence.
  liveMode: LIVE_MODES.includes(store.get("live", "off")) ? store.get("live", "off") : "off",
  whisper: store.get("whisper", "on") !== "off",
  last: null,
  playerUrl: null,
  samples: [],
  sampleViews: [],
  bench: null,
  family: "tiny",
  model: store.get("model", "model_swara"),
  exam: store.get("exam", "fleurs"),
};

/* ---------- small helpers ---------- */
function toast(message) {
  const el = $("#toast");
  el.textContent = message;
  el.classList.add("show");
  clearTimeout(toast.t);
  toast.t = setTimeout(() => el.classList.remove("show"), 3600);
}
const setStatus = (text) => {
  const el = $("#status");
  el.textContent = text || "";
  el.hidden = !text;
};
const isAbort = (err) => Boolean(err && (err.name === "AbortError" || err.aborted === true));
const styleLabel = () => (state.style === "casual" ? "Casual" : "Standard");
function setPressed(buttons, test) {
  buttons.forEach((b) => b.setAttribute("aria-pressed", String(test(b))));
}
function el(tag, props = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  node.append(...kids.filter((k) => k != null));
  return node;
}
function toWav(samples, rate = 16000) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); w(8, "WAVEfmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, "data"); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, samples[i])) * 32767, true);
  return new Blob([buf], { type: "audio/wav" });
}

/* ---------- model ---------- */
function paintModel() {
  const ready = Boolean(state.asr);
  const lmReady = Boolean(state.asr && state.asr.lm);
  const downloading = Boolean(state.loading || state.lmLoading);
  const dot = $("#modelDot");
  dot.classList.toggle("on", ready && !downloading);
  dot.classList.toggle("busy", downloading);

  $("#modelState").textContent = state.loading
    ? "Downloading acoustic model…"
    : state.lmLoading
      ? "Downloading language model…"
      : ready
        ? (lmReady ? "Ready · acoustic model + LM cached on this device" : "Ready · acoustic model cached on this device")
        : "Not loaded · 31 MB model + 11 MB runtime (cached locally)";

  $("#modelSub").textContent = ready && lmReady
    ? "Greedy and Beam + LM ready locally"
    : ready
      ? "LM (+29 MB) downloads only for Beam + LM"
      : "LM (+29 MB) downloads only for Beam + LM";

  const btn = $("#loadBtn");
  const showLoadBtn = !ready || (state.mode === "beam" && !lmReady && !state.lmLoading);
  btn.hidden = !showLoadBtn || downloading;
  btn.disabled = downloading || state.busy || Boolean(state.recording);
  btn.textContent = ready ? "Load LM (+29 MB)" : "Load model";

  const cancelBtn = $("#cancelBtn");
  cancelBtn.hidden = !downloading;

  if (modelSel) modelSel.disabled = downloading || state.busy || Boolean(state.recording);
  $("#recBtn").disabled = state.busy || (downloading && !state.recording) || Boolean(state.recording?.stopping);
  $("#recHint").textContent = state.recording
    ? "Recording… press to stop"
    : state.loading
      ? "Loading model…"
      : ready
        ? `Tap to start · ${recHintFor(state.liveMode)}`
        : `Tap to start · auto-loads model, ${recHintFor(state.liveMode)}`;
  const discard = $("#recCancel");
  if (discard) discard.hidden = !state.recording || Boolean(state.recording.stopping);
  $("#progress").hidden = !downloading;
  const foot = $("#foot");
  if (foot && MODELS[state.model]) foot.textContent = `${MODELS[state.model].label} · int8 · runs in your browser`;
}
function recHintFor(liveMode) {
  if (liveMode === "dictate") return "each sentence is finalized when you pause, stops after silence";
  return liveMode === "on" ? "live captions on" : "transcribed when you stop";
}
function onLoadStatus(text) {
  setStatus(text);
  const m = /(\d+)\s*\/\s*(\d+)\s*MB/.exec(text);
  const box = $("#progress");
  if (m) {
    box.classList.remove("indeterminate");
    $("#progressBar").style.width = `${Math.min(100, (Number(m[1]) / Number(m[2])) * 100)}%`;
  } else {
    box.classList.add("indeterminate");
    $("#progressBar").style.width = "";
  }
}
function cancelDownload() {
  if (state.downloadController) {
    state.downloadController.abort();
  }
}
function loadLanguageModel() {
  if (!state.asr) return Promise.resolve(false);
  if (state.asr.lm) return Promise.resolve(true);
  if (state.lmLoading) return state.lmLoading;
  const controller = new AbortController();
  state.downloadController = controller;
  state.lmLoading = Promise.resolve().then(async () => {
    $("#progress").classList.add("indeterminate");
    try {
      const ok = await state.asr.loadLM(onLoadStatus, { signal: controller.signal });
      if (!ok) {
        state.mode = "greedy";
        syncDecoder({ triggerLm: false });
        setStatus("");
        toast("Language model unavailable, using greedy decoding.");
        return false;
      }
      setStatus("");
      toast("Language model ready.");
      return true;
    } catch (error) {
      if (isAbort(error)) {
        setStatus("");
        toast("Language model download cancelled.");
        throw error;
      }
      console.error(error);
      setStatus(`LM download failed: ${error.message}`);
      toast("Could not load the language model. Using greedy decoding.");
      state.mode = "greedy";
      syncDecoder({ triggerLm: false });
      return false;
    } finally {
      if (state.downloadController === controller) state.downloadController = null;
      state.lmLoading = null;
      paintModel();
    }
  });
  paintModel();
  state.lmLoading.catch(() => {});
  return state.lmLoading;
}
function loadModel({ loadLm = false } = {}) {
  if (state.asr) {
    if (loadLm && !state.asr.lm) {
      return loadLanguageModel().then(() => state.asr);
    }
    return Promise.resolve(state.asr);
  }
  if (state.loading) return state.loading;
  const controller = new AbortController();
  state.downloadController = controller;
  state.loading = Promise.resolve().then(async () => {
    $("#progress").classList.add("indeterminate");
    try {
      const dir = (MODELS[state.model] || MODELS.model_tiny_v8).dir;
      const engine = await Shrota.load(`${dir}/`, onLoadStatus, { loadLm: false, signal: controller.signal });
      if (controller.signal.aborted) {
        await engine.dispose();
        controller.signal.throwIfAborted();
      }
      state.asr = engine;
      engine.onFailure = (error) => {
        if (state.asr !== engine) return;
        state.asr = null;
        state.recording?.fail();
        setStatus("");
        paintModel();
        toast(error.message + ". Reload the model to retry.");
      };
      $("#foot").textContent = engine.meta.build || "Tiny v9 · int8 · runs in your browser";
      setStatus("");
      toast("Model ready.");
      return engine;
    } catch (error) {
      if (isAbort(error)) {
        setStatus("");
        toast("Download cancelled.");
        throw error;
      }
      console.error(error);
      setStatus(`Download failed: ${error.message}`);
      toast("Could not load the model. Check your connection and try again.");
      throw error;
    } finally {
      if (state.downloadController === controller) state.downloadController = null;
      state.loading = null;
      paintModel();
    }
  });
  paintModel();
  state.loading.catch(() => {});
  if (loadLm) {
    return state.loading.then(async (engine) => {
      await loadLanguageModel();
      return engine;
    });
  }
  return state.loading;
}

/* ---------- transcription ---------- */
function showResult(result, url) {
  state.last = result;
  $("#result").hidden = false;
  $("#deva").textContent = result.devanagari || "No speech detected";
  paintRoman();
  const audio = Number(result.audioSec || 0);
  const sec = Number(result.ms || 0) / 1000;
  const chips = $("#stats");
  chips.replaceChildren(
    ...[
      `${audio.toFixed(1)}s audio`,
      `${sec.toFixed(2)}s compute`,
      sec > 0 ? `${(audio / sec).toFixed(0)}× realtime` : null,
      result.mode,
      result.segments > 1 ? `${result.segments} segments` : null,
      result.boostDb ? `+${result.boostDb} dB whisper boost` : null,
    ].filter(Boolean).map((t) => el("span", { text: t })),
  );
  if (url) setPlayer(url);
  else clearPlayer();
  $("#result").scrollIntoView({ block: "nearest", behavior: "smooth" });
}
function updateSamplesInPlace() {
  for (const update of state.sampleViews) update();
}
function paintRoman() {
  setPressed($$("#styleSeg button"), (b) => b.dataset.style === state.style);
  const romHead = $("#romHead");
  if (romHead) romHead.textContent = `Romanized · ${styleLabel()}`;
  if (state.last) {
    $("#rom").textContent = state.last.devanagari ? state.last.romanized?.[state.style] || "" : "";
  }
  updateSamplesInPlace();
}
function setPlayer(url) {
  const player = $("#player");
  if (state.playerUrl) URL.revokeObjectURL(state.playerUrl);
  state.playerUrl = url;
  player.src = url;
  player.hidden = false;
}
// Dictation keeps no audio, so there is nothing to play back.
function clearPlayer() {
  const player = $("#player");
  if (state.playerUrl) URL.revokeObjectURL(state.playerUrl);
  state.playerUrl = null;
  player.removeAttribute?.("src");
  player.hidden = true;
}
// Finalized text in the normal colour, the segment still being spoken muted after it.
function paintDictation(e) {
  const parts = (stable, preview) => {
    const nodes = [];
    if (stable) nodes.push(stable);
    if (preview) nodes.push(el("span", { class: "pending", text: stable ? ` ${preview}` : preview }));
    return nodes;
  };
  const deva = parts(e.stable.devanagari, e.preview.devanagari);
  if (deva.length) $("#deva").replaceChildren(...deva);
  else $("#deva").textContent = "Listening…";
  $("#rom").replaceChildren(...parts(e.stable.romanized?.[state.style] || "", e.preview.romanized?.[state.style] || ""));
}
async function transcribe(wave, file) {
  try {
    const engine = await loadModel({ loadLm: false });
    if (state.mode === "beam" && !engine.lm) {
      await loadLanguageModel();
    }
    setStatus("Transcribing…");
    const enhanced = enhanceWave(wave, { enabled: state.whisper });
    const result = await engine.transcribe(enhanced.pcm, { mode: state.mode, transfer: true }, onLoadStatus);
    if (enhanced.boosted) result.boostDb = enhanced.gainDb;
    showResult(result, URL.createObjectURL(file));
    setStatus("");
  } catch (error) {
    if (isAbort(error)) {
      setStatus("");
      return;
    }
    console.error(error);
    setStatus("");
    toast(`Transcription failed: ${error.message || error}`);
  }
}
async function fromFile(file) {
  if (!file) return;
  if (file.size > MAX_BYTES) return toast("That file is over 200 MB. Please trim it first.");
  if (state.busy || state.recording) return toast("Finish the current job first.");
  state.busy = true;
  paintModel();
  try {
    setStatus("Reading audio…");
    const wave = await decodeAudio(await file.arrayBuffer(), { clone: false });
    if (wave.length < 1600) return toast("That clip is too short.");
    await transcribe(wave, file);
  } catch (error) {
    console.error(error);
    toast("This browser can't decode that file. Try WAV, MP3 or M4A.");
  } finally {
    state.busy = false;
    setStatus("");
    paintModel();
  }
}

/* ---------- recording ---------- */
async function toggleRecording() {
  if (state.recording) return state.recording.stop();
  if (state.busy || state.loading || state.lmLoading) return toast("Wait for the current job to finish.");
  state.busy = true;
  paintModel();
  const btn = $("#recBtn");
  let stream, ctx;
  try {
    if (!state.asr) {
      try { await loadModel(); } catch { return; }
    }
    const engine = state.asr;
    const liveMode = state.liveMode;
    const live = liveMode !== "off";
    const dictate = liveMode === "dictate";
    // Fetch the language model before the microphone opens, never in the middle of a sentence.
    if (dictate && state.mode === "beam" && !engine.lm) {
      try { await loadLanguageModel(); } catch { return; }
    }
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: !state.whisper, autoGainControl: true, channelCount: 1 } });
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    await ctx.resume();
    if (!ctx.audioWorklet) throw new Error("AudioWorklet is not supported in this browser");
    await ctx.audioWorklet.addModule(new URL("./pcm-worklet.js", import.meta.url).href);
    const source = ctx.createMediaStreamSource(stream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 512;
    source.connect(analyser);
    const worklet = new AudioWorkletNode(ctx, "pcm-chunk-processor", { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1, processorOptions: { whisperBoost: state.whisper } });
    const mute = ctx.createGain();
    mute.gain.value = 0;
    source.connect(worklet); worklet.connect(mute); mute.connect(ctx.destination);
    const channel = new MessageChannel();
    worklet.port.postMessage({ type: "port", port: channel.port1 }, [channel.port1]);

    let raf = 0, stopping = false, released = false, releaseTimer;
    const cleanup = () => {
      if (released) return;
      released = true;
      clearTimeout(releaseTimer);
      cancelAnimationFrame(raf);
      try { worklet.disconnect(); source.disconnect(); } catch { /* already disconnected */ }
      stream.getTracks().forEach((t) => t.stop());
      void ctx.close();
      $("#level").style.width = "0";
    };
    worklet.port.onmessage = ({ data }) => {
      if (data?.type === "flushed") cleanup();
    };
    const finish = () => {
      cleanup();
      state.recording = null;
      btn.classList.remove("on");
      $("#recLabel").textContent = "Record";
      btn.setAttribute("aria-label", "Start recording");
      setStatus("");
      paintModel();
    };
    const formatLiveMode = (mode) =>
      mode === "record-only" ? "recording"
        : mode === "dictation" ? "dictation · finalized at pauses"
          : mode === "stateful" ? "live · stateful 320ms" : "live · stitched preview";
    let activeMode = dictate ? "dictation" : live ? "sliding-window" : "record-only";
    const recStart = performance.now();
    let lastTimer = 0;
    btn.disabled = true;
    const startInfo = await engine.startStream({
      useStreaming: live && !dictate,
      livePreview: live,
      dictation: dictate,
      mode: state.mode,
      audioPort: channel.port2,
      onStatus: onLoadStatus,
      // The worker asks for the microphone to be released; the words so far are kept.
      onAutoStop: ({ reason }) => {
        if (stopping) return;
        toast(reason === "silence" ? "No speech for a while. Microphone turned off." : "Dictation time limit reached. Microphone turned off.");
        void state.recording?.stop();
      },
      onPartial: (e) => {
        if (stopping) return;
        const mode = e.streamingMode || activeMode;
        activeMode = mode;
        $("#result").hidden = false;
        state.last = e;
        if (mode === "dictation" && e.stable && e.preview) {
          paintDictation(e);
          return;
        }
        $("#deva").textContent = e.devanagari || "Listening…";
        paintRoman();
        $("#stats").replaceChildren(
          el("span", { text: formatLiveMode(mode) }),
          el("span", { text: `${Number(e.audioSec || 0).toFixed(1)}s` })
        );
      },
    });
    $("#progress").hidden = true;
    activeMode = (startInfo && startInfo.streamingMode) || activeMode;
    state.streamingMode = activeMode;
    setStatus(
      activeMode === "record-only"
        ? "Recording… press Stop and the full clip will be transcribed."
        : activeMode === "dictation"
          ? "Dictating… pause to finalize a sentence. The microphone turns off after a few seconds of silence."
          : activeMode === "stateful" ? "Listening (stateful 320 ms)…" : "Listening (stitched live preview)…"
    );
    $("#result").hidden = false;
    if (activeMode === "record-only" || activeMode === "dictation") {
      state.last = null;
      $("#deva").textContent = activeMode === "dictation" ? "Listening…" : "Recording… the transcript appears when you stop.";
      $("#rom").textContent = "";
    }
    $("#stats").replaceChildren(el("span", { text: formatLiveMode(activeMode) }), el("span", { text: "0.0s" }));
    const buf = new Uint8Array(analyser.fftSize);
    const tick = () => {
      analyser.getByteTimeDomainData(buf);
      $("#level").style.width = `${meterPercentFromByteTimeDomain(buf).toFixed(1)}%`;
      const now = performance.now();
      if ((activeMode === "record-only" || activeMode === "dictation") && !stopping && now - lastTimer > 250) {
        lastTimer = now;
        $("#stats").replaceChildren(
          el("span", { text: formatLiveMode(activeMode) }),
          el("span", { text: `${((now - recStart) / 1000).toFixed(1)}s` })
        );
      }
      raf = requestAnimationFrame(tick);
    };
    tick();
    state.recording = {
      get stopping() { return stopping; },
      fail() {
        stopping = true;
        state.last = null;
        $("#result").hidden = true;
        finish();
      },
      // Discard: release the microphone at once and never decode what was not transcribed yet.
      async cancel() {
        if (stopping) return;
        stopping = true;
        btn.disabled = true;
        cleanup();
        try {
          await engine.cancelStream();
        } catch (error) {
          console.error(error);
        }
        state.last = null;
        $("#result").hidden = true;
        toast("Recording discarded.");
        finish();
      },
      async stop() {
        if (stopping) return;
        stopping = true;
        btn.disabled = true;
        $("#recCancel").hidden = true;
        setStatus(activeMode === "record-only" ? "Transcribing your recording…" : "Finishing transcript…");
        if (activeMode === "record-only") $("#deva").textContent = "Transcribing…";
        try {
          releaseTimer = setTimeout(cleanup, 5000);
          worklet.port.postMessage({ type: "flush" });
          const { result, pcm, stats } = await engine.stopStream({ mode: state.mode, finalize: true, onStatus: onLoadStatus });
          if (stats?.inferenceError) {
            toast(activeMode === "dictation"
              ? "Recognition stopped early. The text up to that point was kept."
              : "Live captions interrupted. Recovered transcript from recorded audio.");
          }
          if (!result || (activeMode !== "dictation" && pcm.length < 6400)) {
            $("#result").hidden = true;
            toast("That was too short. Try at least one second of speech.");
          } else showResult(result, pcm.length ? URL.createObjectURL(toWav(pcm)) : null);
        } catch (error) {
          console.error(error);
          state.last = null;
          $("#result").hidden = true;
          toast(`Recording failed: ${error.message || error}`);
        } finally {
          finish();
        }
      },
    };
    btn.classList.add("on");
    btn.setAttribute("aria-label", "Stop recording");
    $("#recLabel").textContent = "Stop";
    paintModel();
  } catch (error) {
    btn.disabled = false;
    $("#progress").hidden = true;
    stream?.getTracks().forEach((t) => t.stop());
    if (ctx) void ctx.close();
    console.error(error);
    toast(error.name === "NotAllowedError" ? "Microphone permission was denied." : `Microphone unavailable: ${error.message}`);
  } finally {
    state.busy = false;
    paintModel();
  }
}

/* ---------- decoder / style / copy ---------- */
function syncDecoder({ triggerLm = false } = {}) {
  store.set("decoder", state.mode);
  setPressed($$("#decoderSeg button"), (b) => b.dataset.mode === state.mode);
  updateSamplesInPlace();
  paintModel();
  if (triggerLm && state.mode === "beam" && state.asr && !state.asr.lm && !state.lmLoading) {
    void loadLanguageModel().catch(() => {});
  }
}

/* ---------- samples ---------- */
function sampleCard(s) {
  let liveResult = null;
  let liveModel = null;
  const precomputed = new Map();
  const badge = el("span", { class: "sample-badge" });
  const devaDd = el("dd", { lang: "ne" });
  const romLabel = el("span");
  const romDd = el("dd", { class: "rom" });
  const scoreEl = el("div", { class: "sample-score" });

  const out = el("dl", {},
    el("div", {}, el("dt", {}, el("span", { text: "Tiny output" }), badge), devaDd),
    el("div", {}, el("dt", {}, romLabel), romDd),
    scoreEl,
  );

  const update = () => {
    romLabel.textContent = `Romanized · ${styleLabel()}`;
    if (liveResult && liveModel === state.model && liveResult.mode === (state.mode === "beam" ? "beam+LM" : "greedy")) {
      badge.className = "sample-badge live";
      badge.textContent = `In-browser · ${MODELS[liveModel].label} · ${liveResult.mode}`;
      devaDd.textContent = liveResult.devanagari || "—";
      romDd.textContent = liveResult.romanized?.[state.style] || "—";
      scoreEl.textContent = `${wer(s.ref, liveResult.devanagari).toFixed(1)}% word error (live) · ${(liveResult.ms / 1000).toFixed(2)}s`;
      return;
    }
    const useGreedy = state.mode === "greedy";
    badge.className = "sample-badge";
    badge.textContent = useGreedy ? "Precomputed · Tiny v9 · Greedy" : "Precomputed · Tiny v9 · Beam + LM";
    const text = useGreedy ? s.greedy : s.beam;
    devaDd.textContent = text || "—";
    const key = state.mode + state.style;
    if (!precomputed.has(key)) precomputed.set(key, text ? romanizers[state.style].text(text) : "—");
    romDd.textContent = precomputed.get(key);
    const werBeam = s.wer_beam != null ? `${Number(s.wer_beam).toFixed(1)}%` : "—";
    const werGreedy = s.wer_greedy != null ? `${Number(s.wer_greedy).toFixed(1)}%` : "—";
    scoreEl.textContent = `Precomputed WER · Beam + LM ${werBeam} · Greedy ${werGreedy}`;
  };
  update();
  state.sampleViews.push(update);

  const run = el("button", { class: "btn", type: "button", text: "Run live in browser" });
  run.addEventListener("click", async () => {
    if (state.busy || state.recording) return toast("Finish the current job first.");
    state.busy = true;
    run.disabled = true;
    run.textContent = "Working…";
    paintModel();
    try {
      const engine = await loadModel({ loadLm: false });
      if (state.mode === "beam" && !engine.lm) {
        await loadLanguageModel();
      }
      const wave = await decodeAudio(await (await fetch(s.file)).arrayBuffer(), { clone: false });
      liveResult = await engine.transcribe(wave, { mode: state.mode, transfer: true }, onLoadStatus);
      liveModel = state.model;
      update();
      setStatus("");
      run.textContent = "Run live again";
    } catch (error) {
      if (isAbort(error)) {
        run.textContent = liveResult ? "Run live again" : "Run live in browser";
        return;
      }
      console.error(error);
      toast(`Could not run this clip: ${error.message || error}`);
      run.textContent = "Try again";
    } finally {
      state.busy = false;
      run.disabled = false;
      paintModel();
    }
  });
  return el("article", { class: "card sample" },
    el("div", { class: "sample-top" }, el("span", { text: DATASETS[s.split] || s.split }), el("span", { class: "mono", text: `${s.dur}s` })),
    el("audio", { controls: "", preload: "none", src: s.file }),
    el("dl", {}, el("div", {}, el("dt", { text: "Reference" }), el("dd", { text: s.ref, lang: "ne" }))),
    out, run);
}
function renderSamples() {
  const f = $("#sampleFilter").value;
  const list = state.samples.filter((s) => f === "all" || s.split === f);
  $("#sampleCount").textContent = `${list.length} clip${list.length === 1 ? "" : "s"}`;
  state.sampleViews = [];
  $("#sampleGrid").replaceChildren(...list.map(sampleCard));
}
async function loadSamples() {
  try {
    const r = await fetch("samples/samples.json");
    if (!r.ok) throw new Error(r.status);
    state.samples = (await r.json()).samples || [];
    const select = $("#sampleFilter");
    for (const key of [...new Set(state.samples.map((s) => s.split))]) select.append(el("option", { value: key, text: DATASETS[key] || key }));
    renderSamples();
  } catch (error) {
    console.error(error);
    $("#sampleGrid").replaceChildren(el("p", { class: "empty", text: "Samples could not be loaded." }));
  }
}

/* ---------- benchmarks ---------- */
function renderBench() {
  const d = state.bench;
  if (!d) return;
  const systems = d.systems.filter((s) => state.family === "all" || s.family === "tiny" || s.family === "both");
  const exam = d.exams.find((e) => e.id === state.exam) || d.exams[0];

  const ranked = systems.filter((s) => s.metrics[exam.id] != null).sort((a, b) => a.metrics[exam.id] - b.metrics[exam.id]);
  const max = Math.max(...ranked.map((s) => s.metrics[exam.id]), 1);
  $("#chart").replaceChildren(
    ...(ranked.length ? ranked.map((s) => {
      const v = s.metrics[exam.id];
      return el("div", { class: `bar-row${s.mine ? " mine" : ""}` },
        el("span", { class: "name", text: s.name, title: s.name }),
        el("div", { class: "track", role: "img", "aria-label": `${s.name}: ${v.toFixed(1)}% word error rate` }, el("i", { style: `width:${Math.max(2, (v / max) * 100)}%` })),
        el("span", { class: "val", text: v.toFixed(1) }));
    }) : [el("p", { class: "empty", text: "No measurements for this dataset yet." })]),
  );

  const best = Object.fromEntries(d.exams.map((e) => [e.id, Math.min(...systems.map((s) => s.metrics[e.id] ?? Infinity))]));
  const head = el("thead", {}, el("tr", {}, el("th", { scope: "col", text: "System" }), ...d.exams.map((e) => el("th", { scope: "col", text: e.short, title: e.description }))));
  const body = el("tbody", {}, ...systems.map((s) =>
    el("tr", { class: s.mine ? "mine" : "" },
      el("td", {}, s.name, el("small", { text: `${s.size} · ${s.decoder}` })),
      ...d.exams.map((e) => {
        const v = s.metrics[e.id];
        return el("td", { class: v == null ? "na" : v === best[e.id] ? "best" : "", text: v == null ? "—" : v.toFixed(1) });
      }))));
  $("#table").replaceChildren(head, body);
  $("#method").textContent = d.methodology;
  $("#caveat").textContent = `${d.baseline_status} ${d.iv_note}`;
}
async function loadBench() {
  try {
    const r = await fetch("benchmarks.json");
    if (!r.ok) throw new Error(r.status);
    state.bench = await r.json();
    const select = $("#examSelect");
    select.replaceChildren(...state.bench.exams.map((e) => el("option", { value: e.id, text: e.label })));
    if (!state.bench.exams.some((e) => e.id === state.exam)) state.exam = state.bench.exams[0].id;
    select.value = state.exam;
    renderBench();
  } catch (error) {
    console.error(error);
    $("#chart").replaceChildren(el("p", { class: "empty", text: "Benchmarks could not be loaded." }));
  }
}

/* ---------- wiring ---------- */
const modelSel = $("#modelSelect");
if (modelSel) {
  if (!MODELS[state.model]) state.model = "model_tiny_v8";
  modelSel.value = state.model;
  modelSel.addEventListener("change", async () => {
    if (state.recording || state.busy || state.loading || state.lmLoading) {
      modelSel.value = state.model;
      return toast("Finish the current job first.");
    }
    const previous = state.asr;
    state.busy = true;
    state.model = modelSel.value;
    store.set("model", state.model);
    state.asr = null;
    paintModel();
    updateSamplesInPlace();
    try {
      if (previous) {
        await previous.dispose();
        await loadModel({ loadLm: state.mode === "beam" });
      }
    } catch (error) {
      if (!isAbort(error)) toast(error.message);
    } finally {
      state.busy = false;
      paintModel();
    }
  });
}
$("#loadBtn").addEventListener("click", () => void loadModel({ loadLm: state.mode === "beam" }).catch(() => {}));
$("#cancelBtn").addEventListener("click", () => cancelDownload());
$("#recBtn").addEventListener("click", () => void toggleRecording());
$("#file").addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; void fromFile(f); });
const drop = $("#drop");
drop.addEventListener("click", () => $("#file").click());
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("#file").click(); } });
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => void fromFile(e.dataTransfer.files[0]));
$$("#decoderSeg button").forEach((b) => b.addEventListener("click", () => { state.mode = b.dataset.mode; syncDecoder({ triggerLm: true }); }));
function syncLive() {
  store.set("live", state.liveMode);
  setPressed($$("#liveSeg button"), (b) => b.dataset.live === state.liveMode);
  paintModel();
}
$$("#liveSeg button").forEach((b) => b.addEventListener("click", () => {
  if (state.recording) return toast("Stop the current recording first.");
  state.liveMode = LIVE_MODES.includes(b.dataset.live) ? b.dataset.live : "off";
  syncLive();
}));
$("#recCancel")?.addEventListener("click", () => void state.recording?.cancel());
syncLive();
function syncWhisper() {
  store.set("whisper", state.whisper ? "on" : "off");
  setPressed($$("#whisperSeg button"), (b) => (b.dataset.whisper === "on") === state.whisper);
}
$$("#whisperSeg button").forEach((b) => b.addEventListener("click", () => {
  if (state.recording) return toast("Stop the current recording first.");
  state.whisper = b.dataset.whisper === "on";
  syncWhisper();
  toast(state.whisper ? "Whisper boost on (soft voices lifted)." : "Whisper boost off.");
}));
syncWhisper();
$("#copyBothBtn")?.addEventListener("click", async () => {
  if (!state.last?.devanagari) return toast("Nothing to copy yet.");
  const deva = $("#deva").textContent.trim();
  const rom = $("#rom").textContent.trim();
  const text = rom ? `${deva}\n\n${rom}` : deva;
  try { await navigator.clipboard.writeText(text); toast("Copied both scripts."); } catch { toast("Couldn't access the clipboard."); }
});
$("#downloadTxtBtn")?.addEventListener("click", () => {
  if (!state.last?.devanagari) return toast("Nothing to download yet.");
  const deva = $("#deva").textContent.trim();
  const rom = $("#rom").textContent.trim();
  const content = rom ? `${deva}\n\n${rom}\n` : `${deva}\n`;
  const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `shrota-transcript-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.txt`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
document.addEventListener("keydown", (e) => {
  if (e.defaultPrevented) return;
  if (e.key === "Escape" && (state.loading || state.lmLoading)) {
    cancelDownload();
    return;
  }
  if (e.key === "Escape" && state.recording && !state.recording.stopping) {
    e.preventDefault();
    void state.recording.cancel();
    return;
  }
  if (e.code === "Space" && !e.repeat && !e.metaKey && !e.ctrlKey && !e.altKey) {
    const tag = (e.target && e.target.tagName) || "";
    if (["INPUT", "TEXTAREA", "SELECT", "BUTTON", "A", "AUDIO", "VIDEO"].includes(tag) ||
        e.target?.isContentEditable || e.target?.closest?.('[role="button"]')) return;
    e.preventDefault();
    void toggleRecording();
  }
});
$$("#styleSeg button").forEach((b) => b.addEventListener("click", () => { state.style = b.dataset.style; store.set("style", state.style); paintRoman(); }));
$$("[data-copy]").forEach((b) => b.addEventListener("click", async () => {
  const text = $(b.dataset.copy === "deva" ? "#deva" : "#rom").textContent.trim();
  if (!text || !state.last?.devanagari) return toast("Nothing to copy yet.");
  try { await navigator.clipboard.writeText(text); toast("Copied."); } catch { toast("Couldn't access the clipboard. Select the text instead."); }
}));
$$("#familySeg button").forEach((b) => b.addEventListener("click", () => {
  state.family = b.dataset.family;
  setPressed($$("#familySeg button"), (x) => x === b);
  renderBench();
}));
$("#examSelect").addEventListener("change", (e) => { state.exam = e.target.value; store.set("exam", state.exam); renderBench(); });
$("#sampleFilter").addEventListener("change", renderSamples);

syncDecoder({ triggerLm: false });
paintRoman();
paintModel();
void loadBench();
void loadSamples();
