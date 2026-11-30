"""Split-aware datasets built from the manifest."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config as C
from .audio import load_clip, read_manifest
from .augment import augment, dither, place
from .frontend import features


@dataclass
class Split:
    clips: list[np.ndarray]
    labels: np.ndarray
    rows: list[dict]


def load_splits(
    manifest: Path, data_dir: Path, include_quarantine: bool = False
) -> tuple[dict[str, Split], dict[str, list[np.ndarray]]]:
    rows = read_manifest(manifest)
    splits: dict[str, Split] = {}
    backgrounds: dict[str, list[np.ndarray]] = {}
    for name in ("train", "val", "test"):
        sel = [r for r in rows if r["split"] == name and (include_quarantine or not r["quarantined"])]
        clips = [load_clip(data_dir, r) for r in sel]
        splits[name] = Split(clips, np.array([r["label"] for r in sel], dtype=np.int32), sel)
        # Background beds for mixing come only from the same split.
        backgrounds[name] = [c for c, r in zip(clips, sel) if r["role"] == "background"]
    return splits, backgrounds


def fixed_features(split: Split, backgrounds: list[np.ndarray], seed: int, noisy: bool) -> np.ndarray:
    """Deterministic eval features: clean (word placed as recorded) or one noisy variant."""
    rng = np.random.default_rng(seed)
    out = []
    for clip, label in zip(split.clips, split.labels):
        x = augment(clip, int(label), backgrounds, rng) if noisy else dither(place_clean(clip), rng)
        out.append(x)
    return features(np.stack(out))


def place_clean(clip: np.ndarray) -> np.ndarray:
    out = np.zeros(C.WINDOW_SAMPLES, dtype=np.float32)
    n = min(len(clip), C.WINDOW_SAMPLES)
    out[:n] = clip[:n]
    return out


try:
    from tensorflow import keras

    class AugmentedSequence(keras.utils.PyDataset):
        """Fresh augmentation each epoch; keeps the original clip ~30% of the time."""

        def __init__(self, split: Split, backgrounds, batch_size: int, seed: int, repeats: int = 1, **kw):
            super().__init__(**kw)
            self.split, self.backgrounds, self.batch_size = split, backgrounds, batch_size
            self.rng = np.random.default_rng(seed)
            self.repeats = repeats
            self.on_epoch_end()

        def __len__(self):
            return int(np.ceil(len(self.order) / self.batch_size))

        def on_epoch_end(self):
            n = len(self.split.labels)
            self.order = np.concatenate([self.rng.permutation(n) for _ in range(self.repeats)])

        def __getitem__(self, i):
            idx = self.order[i * self.batch_size : (i + 1) * self.batch_size]
            xs = []
            for j in idx:
                clip, label = self.split.clips[j], int(self.split.labels[j])
                if self.rng.random() < 0.3:
                    xs.append(dither(place(clip, self.rng, label), self.rng))
                else:
                    xs.append(augment(clip, label, self.backgrounds, self.rng))
            return features(np.stack(xs)), self.split.labels[idx].astype(np.float32)

except ImportError:  # export-only environments
    pass
