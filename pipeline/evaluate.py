"""Stage 3: evaluate on the held-out test split.

Reports (a) per-window classification on clean + noisy test clips and (b) the
number that matters for a wake word: streaming false accepts per hour on a long
negative stream vs. streaming recall/latency for wake words embedded in noise,
using the exact policy the app runs (hop, consecutive hits, cooldown). Picks the
operating threshold and writes artifacts/metrics.json.

    python -m pipeline.evaluate [--baseline ../models/HeyDittoNet-v3.keras]
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from sklearn.metrics import roc_auc_score
from tensorflow import keras

from . import config as C
from .augment import augment, dither, mix_snr, place
from .audio import speech_bounds
from .dataset import fixed_features, load_splits
from .frontend import features, legacy_v3_features
from .streaming import decide, windows

THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995]


def predict(model, feats: np.ndarray) -> np.ndarray:
    return model.predict(feats, batch_size=512, verbose=0).reshape(-1)


def negative_stream(test, bgs, passes: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Long negative stream + per-sample kind index (for FA attribution)."""
    rng = np.random.default_rng(seed)
    neg = [(c, r["kind"]) for c, l, r in zip(test.clips, test.labels, test.rows) if l == 0]
    parts, tags = [], []
    for p in range(passes):
        for j in rng.permutation(len(neg)):
            clip, kind = neg[j]
            clip = dither(clip, rng) if p == 0 else augment(clip, 0, bgs, rng)
            parts.append(place(clip, rng, 0) if len(clip) < C.WINDOW_SAMPLES else clip)
            tags.append(np.full(len(parts[-1]), KINDS.index(kind) if kind in KINDS else len(KINDS) - 1, np.int8))
    return np.concatenate(parts).astype(np.float32), np.concatenate(tags)


KINDS = ["speech_regular", "speech_hard", "background", "noise_white", "noise_pink", "noise_brown", "noise_silence", "other"]


def positive_episodes(test, bgs, seed: int):
    """Each test wake word inside a 4 s noisy bed; yields (audio, word_start, word_end)."""
    rng = np.random.default_rng(seed)
    for clip, label in zip(test.clips, test.labels):
        if label != 1:
            continue
        s, e = speech_bounds(clip)
        word = clip[s:e]
        bed_len = 4 * C.SAMPLE_RATE
        bed = np.concatenate([place(bgs[int(rng.integers(len(bgs)))], rng, 0) for _ in range(3)])[:bed_len]
        at = int(rng.integers(int(1.6 * C.SAMPLE_RATE), int(2.2 * C.SAMPLE_RATE)))
        voiced = np.zeros(bed_len, dtype=np.float32)
        voiced[at : at + len(word)] = word
        snr = rng.uniform(5, 25)
        yield dither(mix_snr(voiced, bed, snr), rng), at, at + len(word)


def streaming_eval(model, frontend, test, bgs, passes: int) -> dict:
    stream, tags = negative_stream(test, bgs, passes, seed=11)
    wins, win_ends = windows(stream)
    neg_probs = np.concatenate([predict(model, frontend(wins[i : i + 4096])) for i in range(0, len(wins), 4096)])
    hours = len(stream) / C.SAMPLE_RATE / 3600

    eps = list(positive_episodes(test, bgs, seed=12))
    ep_probs, ep_ends = [], []
    for audio, ws, we in eps:
        w, ends = windows(audio)
        ep_probs.append(predict(model, frontend(w)))
        ep_ends.append(ends)

    rows = []
    for t in THRESHOLDS:
        fired = decide(neg_probs, t)
        fa = len(fired)
        # Attribute each false accept to the clip kind under the window's last 0.75 s.
        by_kind = {}
        for i in fired:
            seg = tags[max(0, win_ends[i] - C.SAMPLE_RATE * 3 // 4) : win_ends[i]]
            k = KINDS[int(np.bincount(seg).argmax())]
            by_kind[k] = by_kind.get(k, 0) + 1
        hits, lat = 0, []
        for (audio, ws, we), probs, ends in zip(eps, ep_probs, ep_ends):
            fired = [ends[i] for i in decide(probs, t) if ws <= ends[i] <= we + C.SAMPLE_RATE]
            if fired:
                hits += 1
                lat.append((fired[0] - we) / C.SAMPLE_RATE)
        rows.append(
            {
                "threshold": t,
                "false_accepts": fa,
                "false_accepts_per_hour": round(fa / hours, 2),
                "false_accepts_by_kind": by_kind,
                "recall": round(hits / max(1, len(eps)), 4),
                "median_latency_s": round(float(np.median(lat)), 3) if lat else None,
            }
        )
    return {"negative_hours": round(hours, 3), "positive_episodes": len(eps), "sweep": rows}


def clip_eval(model, frontend, test, bgs) -> dict:
    out = {}
    for name, noisy in (("clean", False), ("noisy", True)):
        if frontend is features:
            x = fixed_features(test, bgs, 3, noisy)
        else:
            rng = np.random.default_rng(3)
            raw = [augment(c, int(l), bgs, rng) if noisy else c for c, l in zip(test.clips, test.labels)]
            raw = [dither(r, rng) for r in raw]
            x = frontend(np.stack([np.pad(r, (0, max(0, C.WINDOW_SAMPLES - len(r))))[: C.WINDOW_SAMPLES] for r in raw]))
        p = predict(model, x)
        y = test.labels
        pred = p >= 0.5
        out[name] = {
            "auc": round(float(roc_auc_score(y, p)), 4),
            "accuracy@0.5": round(float(np.mean(pred == y)), 4),
            "recall@0.5": round(float(np.mean(pred[y == 1])), 4),
            "false_accept_rate@0.5": round(float(np.mean(pred[y == 0])), 4),
        }
    return out


def pick_threshold(sweep: list[dict], max_fa_per_hour: float) -> dict:
    ok = [r for r in sweep if r["false_accepts_per_hour"] <= max_fa_per_hour]
    if not ok:
        return sweep[-1]
    best = max(r["recall"] for r in ok)
    return min((r for r in ok if r["recall"] >= best - 1e-9), key=lambda r: r["threshold"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--artifacts", type=Path, default=C.DEFAULT_ARTIFACTS_DIR)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--baseline", type=Path, default=None, help="v3 .keras for comparison")
    ap.add_argument("--passes", type=int, default=6, help="augmented passes over test negatives")
    ap.add_argument("--max-fa-per-hour", type=float, default=0.5)
    args = ap.parse_args()

    splits, bgs = load_splits(args.artifacts / "manifest.jsonl", args.data_dir)
    test, tbg = splits["test"], bgs["test"]
    model = keras.models.load_model(args.model or args.artifacts / f"{C.MODEL_VERSION}.keras")

    report = {"model": C.MODEL_VERSION, "test_clips": len(test.labels), "test_positives": int(test.labels.sum())}
    report["clips"] = clip_eval(model, features, test, tbg)
    report["streaming"] = streaming_eval(model, features, test, tbg, args.passes)
    op = pick_threshold(report["streaming"]["sweep"], args.max_fa_per_hour)
    report["operating_point"] = {**op, "policy": f"max {args.max_fa_per_hour} FA/h on held-out stream"}

    if args.baseline and args.baseline.exists():
        base = keras.models.load_model(args.baseline, compile=False)
        report["baseline_v3"] = {
            "note": "v3 saw most of these clips in training (it split after augmentation), so this is optimistic for v3",
            "clips": clip_eval(base, legacy_v3_features, test, tbg),
            "streaming": streaming_eval(base, legacy_v3_features, test, tbg, args.passes),
        }

    (args.artifacts / "metrics.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "baseline_v3"}, indent=1))
    if "baseline_v3" in report:
        b = report["baseline_v3"]
        print("baseline v3 clips:", json.dumps(b["clips"]))
        for r in b["streaming"]["sweep"]:
            print("  v3", r)


if __name__ == "__main__":
    main()
