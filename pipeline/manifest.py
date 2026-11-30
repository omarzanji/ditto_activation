"""Stage 1: scan the raw clip folders into a versioned manifest.

Every clip gets a content hash, provenance parsed from its filename, and a
deterministic split assigned from that hash. Splitting is per SOURCE CLIP and
happens before any augmentation, so no augmented copy of a test clip can leak
into training (v3 split after augmentation, which inflated its 98.5%).

    python -m pipeline.manifest --data-dir data
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config as C

AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
SPLITS = (("train", 0.8), ("val", 0.1), ("test", 0.1))


def classify(name: str) -> tuple[str, str]:
    """filename -> (source, kind)."""
    n = name.lower()
    m = re.match(r"hey_ditto_([a-z0-9]+)_", n)
    if m:
        return m.group(1), "wake"
    m = re.match(r"negative_(regular|hard)_([a-z0-9]+)_", n)
    if m:
        return m.group(2), f"speech_{m.group(1)}"
    if n.startswith("mixed_bg"):
        return "mixed", "background"
    if n.startswith("synthetic_"):
        return "synthetic", "noise_" + n.split("_")[1]
    if n.startswith("bg_"):
        return "esc50", "background"
    if n.startswith("user_") or n.startswith("rec_"):
        return "user", "user"
    return "unknown", "unknown"


def split_for(digest: str, salt: str) -> str:
    u = int(hashlib.sha1((salt + digest).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name, frac in SPLITS:
        acc += frac
        if u <= acc:
            return name
    return SPLITS[-1][0]


def scan(data_dir: Path, salt: str) -> list[dict]:
    groups = [
        ("1", 1, "clip", False),
        ("0", 0, "clip", False),
        ("background_noise", 0, "background", False),
        ("quarantine/1", 1, "clip", True),
        ("quarantine/0", 0, "clip", True),
        # Real recordings (e.g. from the in-app enrolment flow) go here.
        ("real/1", 1, "clip", False),
        ("real/0", 0, "clip", False),
    ]
    rows, seen = [], set()
    for rel, label, role, quarantined in groups:
        d = data_dir / rel
        if not d.exists():
            continue
        for f in sorted(p for p in d.rglob("*") if p.suffix.lower() in AUDIO_EXT):
            raw = f.read_bytes()
            digest = hashlib.sha1(raw).hexdigest()
            if digest in seen:  # exact duplicates across folders
                continue
            seen.add(digest)
            info = sf.info(str(f))
            audio, _ = sf.read(str(f), dtype="float32", always_2d=True)
            mono = audio.mean(axis=1)
            source, kind = classify(f.name)
            if rel.startswith("real"):
                source = "real"
            rows.append(
                {
                    "path": str(f.relative_to(data_dir)),
                    "sha1": digest,
                    "label": label,
                    "role": role,
                    "source": source,
                    "kind": kind,
                    "quarantined": quarantined,
                    "sample_rate": info.samplerate,
                    "duration": round(info.duration, 4),
                    "rms": round(float(np.sqrt(np.mean(mono**2))), 6),
                    "split": split_for(digest, salt),
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--out", type=Path, default=C.DEFAULT_ARTIFACTS_DIR / "manifest.jsonl")
    ap.add_argument("--salt", default="heyditto-v4")
    args = ap.parse_args()

    rows = scan(args.data_dir, args.salt)
    if not rows:
        raise SystemExit(f"no audio found under {args.data_dir}")
    bad_sr = [r for r in rows if r["sample_rate"] != C.SAMPLE_RATE]
    silent = [r for r in rows if r["rms"] < 1e-5 and r["kind"] != "noise_silence"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    table = Counter((r["split"], r["label"], r["role"], r["quarantined"]) for r in rows)
    print(f"manifest: {len(rows)} clips -> {args.out}")
    for key in sorted(table):
        print("  split=%-5s label=%d role=%-10s quarantined=%s : %d" % (*key, table[key]))
    print("  sources:", dict(Counter(r["source"] for r in rows)))
    if bad_sr:
        print(f"  WARNING {len(bad_sr)} clips not at {C.SAMPLE_RATE} Hz (resampled on load)")
    if silent:
        print(f"  WARNING {len(silent)} near-silent clips: {[r['path'] for r in silent[:5]]}")


if __name__ == "__main__":
    main()
