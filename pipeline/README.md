# HeyDitto pipeline (v4)

A reproducible data → train → eval → export pipeline for the "Hey Ditto" wake
word. It replaces `src/data/create_data.py` + `src/train.py` for training; the
TTS generators in `src/data/` are unchanged and still feed `data/`.

```bash
just pipeline                 # all stages, default paths
just pipeline-app ../ditto-app   # ...and copy the model into a ditto-app checkout
```

| Stage | Module | Output |
| --- | --- | --- |
| manifest | `pipeline.manifest` | `artifacts/manifest.jsonl`: one row per unique clip (sha1, label, source, kind, quarantine flag, split) |
| train | `pipeline.train` | `artifacts/heyditto-v4.keras`, `train_history.json` |
| evaluate | `pipeline.evaluate` | `artifacts/metrics.json`: clip metrics + streaming FA/hour sweep + operating threshold |
| export | `pipeline.export` | `artifacts/export/heyditto-v4.{onnx,json,parity.json}` |

## What changed vs v3, and why

| Problem in v3 | Effect | v4 |
| --- | --- | --- |
| Train/test split happened **after** augmentation | augmented copies of test clips were trained on; the README's 98.5% is optimistic | split by content hash before augmentation (`manifest.py`) |
| Positives always start in the first ~0.3 s of the window | streaming detector fired only once the word scrolled to the front of the buffer, ~0.7 s late | random word placement (`augment.place`) → median latency ~0.1 s |
| Peak normalisation in training, RMS normalisation in serving | train/serve skew | one rule (`frontend.normalize`) in training, eval and the app |
| Fixed augmented copies (~17k) | same noise every epoch | fresh augmentation every batch + reverb, speed, narrowband, colored noise |
| Zero-padding gives exact digital silence (log ε = −36 bins) | model learned "padding ⇒ negative" | dither every window to a −90…−60 dBFS floor |
| `Normalization` layer never adapted | identity | adapted on training features |
| 981 exact duplicate files (ESC-50 copies in `data/0` and `background_noise`) | duplicates straddled splits | dedup by sha1 |
| Accuracy at 0.5 on isolated clips | says nothing about false wakes | streaming eval with the app's exact policy (hop 0.1 s, 2 consecutive, 2 s cooldown), FA/hour attributed by clip kind |
| TF.js export | needs a second ML runtime in the app | ONNX via `onnxruntime-web`, already shipped for Live mode VAD |

## Contracts with ditto-app

`src/lib/wakeWord/` in ditto-app mirrors `frontend.py` and `streaming.py`.
`export.py --app-dir` copies the model + metadata JSON into `public/wake-word/`
and a parity fixture into `src/lib/wakeWord/__fixtures__/`; the app's
`parity.test.ts` fails if the TypeScript frontend or ONNX runtime drift from
this pipeline. Change both sides together.

## Adding real recordings

Drop 16 kHz mono clips into `data/real/1` (wake word) and `data/real/0`
(anything else, ideally long room recordings) and rerun. They're tagged
`source=real`. Synthetic TTS is all the data has today, so the streaming
numbers are a proxy; real false-accept rate needs real hours of speech
(e.g. LibriSpeech `test-clean`) and real speakers.

## Results (held-out test split, 2026-11-29)

Test split: 409 negative + 107 positive source clips never seen in training.
Streaming numbers use the app's exact policy over a 1.02 h negative stream
(test negatives, clean + 5 augmented passes) and 107 wake words embedded at
5–25 dB SNR in 4 s noise beds.

| at threshold 0.995 | v3 (shipped) | **v4** |
| --- | --- | --- |
| streaming recall | 74.8% | **96.3%** |
| median latency after the word ends | 0.77 s | **0.07 s** |
| false accepts / h, regular speech + background | 0 | 0 |
| false accepts / h, adversarial confusables ("Hey Dido", "Hey Kiddo", …) | 11.7 | 25.4 |
| clip recall @0.5, noisy | 43.9% | **97.2%** |
| clip AUC, clean / noisy | 0.9995 / 0.896 | 0.9965 / **0.999** |

v3 trained on most of these clips (it split after augmentation), so its row is
optimistic. v4 trades some confusable-phrase rejection for far better recall
and latency; the confusable stream is adversarial by construction, so its
FA/h is a stress number, not a real-life rate. Next lever: more hard-negative
voices and real recordings (see above).

After `export --app-dir`, run `bunx oxfmt public/wake-word` in ditto-app (the
formatter collapses short JSON arrays).
