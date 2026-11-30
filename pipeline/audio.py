"""Manifest-driven clip loading (cached in memory as float32 16 kHz mono)."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config as C


def read_manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_clip(data_dir: Path, row: dict) -> np.ndarray:
    audio, sr = sf.read(str(data_dir / row["path"]), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != C.SAMPLE_RATE:
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=C.SAMPLE_RATE)
    return audio.astype(np.float32)


def speech_bounds(audio: np.ndarray, rel_threshold: float = 0.05) -> tuple[int, int]:
    """Sample range holding the utterance (10 ms energy envelope)."""
    env = np.convolve(audio.astype(np.float64) ** 2, np.ones(160) / 160, mode="same")
    if env.max() <= 0:
        return 0, len(audio)
    idx = np.flatnonzero(env > env.max() * rel_threshold)
    return int(max(0, idx[0] - 800)), int(min(len(audio), idx[-1] + 800))


def load_split(data_dir: Path, rows: list[dict]) -> list[np.ndarray]:
    return [load_clip(data_dir, r) for r in rows]
