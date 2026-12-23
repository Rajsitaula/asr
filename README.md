# Shrota (श्रोता)

Nepali speech recognition that runs entirely in your browser. Record from your microphone or drop an audio file to get simultaneous **Devanagari** and **Romanized Nepali** output. Nothing is uploaded — your voice never leaves your device.

**Live Demo:** https://nikithamal.github.io/asr/  
**Model Downloads:** [GitHub Releases (`v9.0.0`)](https://github.com/NikitHamal/asr/releases/tag/v9.0.0)

## Models

Both browser models are 27.7M-parameter, 14-layer streaming Conformer-CTC acoustic engines quantized to **INT8 ONNX** (~31.1 MB) and run via ONNX Runtime Web (WASM) in a dedicated Web Worker:

| Model | Offline ONNX | Streaming ONNX (320 ms) | Decoder |
|---|---:|---:|---|
| **Shrota Tiny v9** *(default)* | 31.1 MB | 31.0 MB | Greedy CTC or 16-beam prefix search + optional 27 MB local 3-gram LM |
| **Shrota Tiny v8.5** | 31.1 MB | 31.0 MB | Greedy CTC or 16-beam prefix search + optional 27 MB local 3-gram LM |

Switch between **Tiny v9** and **Tiny v8.5** directly in the web app, or download standalone ONNX weights, tokenizers, CMVN stats, and the shared 3-gram language model from [Releases](https://github.com/NikitHamal/asr/releases/tag/v9.0.0).

## Benchmarks

Strict normalized word error rate (**WER %**, lower is better) evaluated on identical frozen, unseen test audio with the same text normalizer across all systems. Full details and per-split CER are in [`benchmarks.json`](benchmarks.json).

| System | Size | OpenSLR54 | FLEURS | Common Voice 17 | IndicVoices (text-disjoint) | IndicVoices (official valid) |
|---|---:|---:|---:|---:|---:|---:|
| **Shrota Tiny v9** | 31.1 MB | **19.9** | **32.0** | **32.7** | **34.8** | **34.5** |
| **Shrota Tiny v8.5** | 31.1 MB | **19.2** | 32.1 | 33.0 | 34.9 | **33.6** |
| Shruti (Udgam Labs) | ≈29 MB | — | 42.6 | 50.3 | 43.0 | 43.7 |
| Ratna (Ampixa Labs) | 35.1 MB | 40.9 | 56.4 | 47.8 | 58.1 | 58.9 |
| Wav2Vec2-Nepali | 315M | 34.4 | 47.6 | 60.3 | 79.6 | 84.3 |
| IndicConformer-ne int8 | much larger | — | 29.0 | 30.0 | 34.7 | 35.0 |

All five frozen splits for Shrota Tiny v9 and Tiny v8.5 are measured directly on the shipped INT8 ONNX models with the browser 3-gram LM. Tiny v9 also improves 320 ms live streaming WER by 1.29 points over Tiny v8.5 and computes each 320 ms chunk in ~7.9 ms (~40× faster than real time on CPU).

## Run Locally

```bash
python3 tools/serve.py
# open http://127.0.0.1:8000
```

The local server enables cross-origin isolation so ONNX Runtime can use up to four WASM threads. Hosts without isolation, including GitHub Pages, use one thread. Microphone access requires HTTPS or a loopback address.

With live captions off, the worker starts processing completed segments while you record. For recordings longer than 22 seconds, this reduces the wait after Stop. The reported compute time includes that background work.

## Capture modes

The **Captions** switch chooses how a recording is turned into text.

| Captions | While you speak | Final text |
|---|---|---|
| **Off** *(default)* | Nothing is shown | The whole recording is decoded offline when you press Stop |
| **On** | Live captions from the 320 ms streaming graph | The whole recording is decoded offline again when you press Stop |
| **Dictate** | The sentence being spoken is previewed in grey; finished sentences turn solid | Each sentence is decoded offline once, as soon as you pause, and is never changed afterwards |

Dictate is meant for long, hands-free dictation:

- A pause of 0.7 s ends a sentence. Speech that runs 12 s without a pause is split at its quietest recent point.
- Silence, clicks and other sounds shorter than 160 ms never reach the model.
- Finished audio is dropped at once, so memory stays the same however long you talk. For the same reason there is no playback of a dictation.
- The microphone turns itself off after 8 s of continuous silence or 5 minutes in total, keeping the text so far.
- Greedy or Beam + LM applies to finished sentences. Previews are always greedy.

In every mode, **Discard** (or <kbd>Esc</kbd>) stops the recording, releases the microphone and throws the audio away without transcribing it.

On the nine bundled sample clips, Dictate produces exactly the same text as decoding each whole clip offline (`node tools/bench_dictation.mjs`). The segmenting logic in `js/recognizer.js` is a port of the recognizer that [Project Akshar](https://github.com/Rajsitaula/akshar) uses for on-device Nepali voice typing on Android, and both are held to the same test cases.

## Tests

```bash
npm test
python3 tools/publish_benchmarks.py --source data/benchmark_source.json --repo-dir . --check
python3 -m unittest discover -s tests
```

## Layout

| Path | Purpose |
|---|---|
| `index.html`, `css/`, `js/app.js` | Web app UI and model selector |
| `js/asr-worker.js`, `js/engine.js`, `js/pcm-worklet.js` | Off-main-thread ONNX WASM inference, 320 ms streaming, and audio capture |
| `js/recognizer.js` | Pause-based segmentation for Dictate: speech detection, sentence endpoints, bounded audio buffer |
| `js/ctc.js`, `js/lm.js`, `js/features.js`, `js/boundary.js`, `js/romanize.js` | Prefix beam decoder, 3-gram LM, log-mel features, boundary rules, and romanization |
| `model_tiny_v8/`, `model_tiny_v85/` | Shipped INT8 ONNX models (Tiny v9 & Tiny v8.5), tokenizers, CMVN, and shared 3-gram LM |
| `samples/`, `benchmarks.json`, `tiers.json` | Held-out demo clips and schema-validated benchmark/model manifests |
## License

Code is MIT (see [LICENSE](LICENSE)). Model weights and language model assets are under the [Shrota Model License](LICENSE-MODELS.md): free for personal, educational, and commercial use with credit ("Powered by Shrota" + link), no redistribution of modified weights, and no training other speech models on them.
