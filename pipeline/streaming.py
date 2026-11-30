"""Streaming detector policy, shared by evaluation and mirrored in the app
(ditto-app src/lib/wakeWord/detector.ts)."""

import numpy as np

from . import config as C


def window_starts(n_samples: int) -> np.ndarray:
    hop = int(C.HOP_SECONDS * C.SAMPLE_RATE)
    return np.arange(0, max(1, n_samples - C.WINDOW_SAMPLES + 1), hop)


def windows(stream: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    starts = window_starts(len(stream))
    idx = starts[:, None] + np.arange(C.WINDOW_SAMPLES)[None, :]
    return stream[idx], starts + C.WINDOW_SAMPLES  # window END sample = decision time


def decide(probs: np.ndarray, threshold: float) -> np.ndarray:
    """Indices of hops that fire: MIN_CONSECUTIVE hops >= threshold, then cooldown."""
    cooldown_hops = int(round(C.COOLDOWN_SECONDS / C.HOP_SECONDS))
    fires, run, block_until = [], 0, -1
    for i, p in enumerate(probs):
        run = run + 1 if p >= threshold else 0
        if i >= block_until and run >= C.MIN_CONSECUTIVE:
            fires.append(i)
            block_until = i + cooldown_hops
            run = 0
    return np.array(fires, dtype=np.int64)
