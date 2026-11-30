"""Stage 2: train HeyDittoNet on manifest splits with on-the-fly augmentation.

    python -m pipeline.train --epochs 60
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow import keras

from . import config as C
from .dataset import AugmentedSequence, fixed_features, load_splits

sys.path.insert(0, str(C.REPO_ROOT / "src"))
from model import create_heydittonet_v3  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--artifacts", type=Path, default=C.DEFAULT_ARTIFACTS_DIR)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--repeats", type=int, default=3, help="augmented passes per epoch")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--include-quarantine", action="store_true")
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    splits, bgs = load_splits(args.artifacts / "manifest.jsonl", args.data_dir, args.include_quarantine)
    tr, va = splits["train"], splits["val"]
    print(f"train={len(tr.labels)} (pos {tr.labels.sum()})  val={len(va.labels)} (pos {va.labels.sum()})")

    x_val = np.concatenate([fixed_features(va, bgs["val"], 1, False), fixed_features(va, bgs["val"], 2, True)])
    y_val = np.concatenate([va.labels, va.labels]).astype(np.float32)

    model = create_heydittonet_v3((C.NUM_FRAMES, C.NFILT, 1))
    norm = next(l for l in model.layers if isinstance(l, keras.layers.Normalization))
    seq = AugmentedSequence(tr, bgs["train"], args.batch_size, args.seed, repeats=args.repeats)
    sample = np.concatenate([seq[i][0] for i in range(min(20, len(seq)))])
    resize = next(l for l in model.layers if isinstance(l, keras.layers.Resizing))
    norm.adapt(resize(sample))  # v3 never adapted this layer (it was an identity)
    # With ~130 steps/epoch the default 0.99 momentum leaves BatchNorm moving
    # stats far behind the batch stats; across 10 BN layers inference output
    # collapses to a constant (val_recall stuck at 0). v3 hid this with a 17k
    # pre-augmented set. 0.9 tracks within a few dozen steps.
    for layer in model.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.momentum = 0.9
    model.compile(
        loss="binary_crossentropy",
        optimizer=keras.optimizers.Adam(learning_rate=args.lr),
        metrics=["accuracy", keras.metrics.AUC(name="auc"), keras.metrics.Recall(name="recall")],
    )
    # val_loss on ~1k clips is noisy and class-weight skewed; rank by AUC.
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=args.patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=5, min_lr=1e-5),
    ]

    n_pos = int(tr.labels.sum())
    n_neg = len(tr.labels) - n_pos
    class_weight = {0: len(tr.labels) / (2 * n_neg), 1: len(tr.labels) / (2 * n_pos)}

    t0 = time.time()
    hist = model.fit(
        seq,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )
    args.artifacts.mkdir(parents=True, exist_ok=True)
    out = args.artifacts / f"{C.MODEL_VERSION}.keras"
    model.save(out)
    (args.artifacts / "train_history.json").write_text(
        json.dumps(
            {
                "seconds": round(time.time() - t0, 1),
                "epochs_run": len(hist.history["loss"]),
                "class_weight": class_weight,
                "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()},
            },
            indent=1,
        )
    )
    print(f"saved {out}")


if __name__ == "__main__":
    main()
