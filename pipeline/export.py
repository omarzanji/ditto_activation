"""Stage 4: export the trained model for the app.

Writes to artifacts/export/:
  heyditto-v4.onnx        model (input "features" [N,149,32,1] -> "prob" [N,1])
  heyditto-v4.json        frontend + detector config the app reads at runtime
  heyditto-v4.parity.json waveforms with expected features + probabilities, so
                          the TypeScript frontend/runtime is tested against
                          this exact Python pipeline

    python -m pipeline.export [--app-dir ~/code/ditto-app]
"""

import argparse
import base64
import hashlib
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import onnxruntime as ort
import tensorflow as tf
import tf2onnx
from tensorflow import keras
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from . import config as C
from .augment import augment, place
from .dataset import load_splits
from .frontend import features


def rename_io(proto, mapping: dict[str, str]) -> None:
    g = proto.graph
    for node in g.node:
        node.input[:] = [mapping.get(n, n) for n in node.input]
        node.output[:] = [mapping.get(n, n) for n in node.output]
    for value in list(g.input) + list(g.output):
        value.name = mapping.get(value.name, value.name)


def b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--artifacts", type=Path, default=C.DEFAULT_ARTIFACTS_DIR)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--app-dir", type=Path, default=None, help="ditto-app checkout to copy into")
    args = ap.parse_args()

    model = keras.models.load_model(args.model or args.artifacts / f"{C.MODEL_VERSION}.keras", compile=False)
    metrics_path = args.artifacts / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    threshold = float(metrics.get("operating_point", {}).get("threshold", 0.9))

    spec = (tf.TensorSpec((None, C.NUM_FRAMES, C.NFILT, 1), tf.float32, name="features"),)

    @tf.function(input_signature=spec)
    def serve(x):
        return model(x, training=False)

    # Freeze variables first: from_function on Keras 3 turns non-trainable
    # state (the adapted Normalization mean/variance) into graph inputs.
    frozen = convert_variables_to_constants_v2(serve.get_concrete_function())
    proto, _ = tf2onnx.convert.from_graph_def(
        frozen.graph.as_graph_def(),
        input_names=[t.name for t in frozen.inputs],
        output_names=[t.name for t in frozen.outputs],
        opset=17,
    )
    rename_io(proto, {frozen.inputs[0].name: "features", frozen.outputs[0].name: "prob"})
    out = args.artifacts / "export"
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / f"{C.MODEL_VERSION}.onnx"
    onnx_path.write_bytes(proto.SerializeToString())

    # Parity fixtures from held-out clips (clean + augmented).
    splits, bgs = load_splits(args.artifacts / "manifest.jsonl", args.data_dir)
    test = splits["test"]
    rng = np.random.default_rng(5)
    picks = list(np.flatnonzero(test.labels == 1)[:3]) + list(np.flatnonzero(test.labels == 0)[:3])
    cases = []
    for k, j in enumerate(picks):
        clip, label = test.clips[j], int(test.labels[j])
        wav = place(clip, rng, label) if k % 2 == 0 else augment(clip, label, bgs["test"], rng)
        pcm = np.clip(np.round(wav * 32767), -32768, 32767).astype(np.int16)
        wav = pcm.astype(np.float32) / 32768.0  # the fixture IS the int16 waveform
        cases.append({"name": f"{'wake' if label else 'other'}_{k}", "label": label, "wav": wav})

    sess = ort.InferenceSession(str(onnx_path))
    feats = features(np.stack([c["wav"] for c in cases]))
    keras_p = model.predict(feats, verbose=0).reshape(-1)
    onnx_p = sess.run(["prob"], {"features": feats})[0].reshape(-1)
    max_diff = float(np.max(np.abs(keras_p - onnx_p)))
    assert max_diff < 1e-4, f"onnx/keras mismatch {max_diff}"

    parity = {
        "model": C.MODEL_VERSION,
        "tolerance": {"features": 1e-3, "prob": 1e-3},
        "cases": [
            {
                "name": c["name"],
                "label": c["label"],
                "pcm16": b64((c["wav"] * 32768.0).astype(np.int16)),
                "features": b64(feats[i].reshape(-1).astype(np.float32)),
                "prob": float(onnx_p[i]),
            }
            for i, c in enumerate(cases)
        ],
    }
    (out / f"{C.MODEL_VERSION}.parity.json").write_text(json.dumps(parity))

    sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    meta = {
        "model": C.MODEL_VERSION,
        "file": onnx_path.name,
        "sha256": sha,
        "input": {"name": "features", "shape": [-1, C.NUM_FRAMES, C.NFILT, 1]},
        "output": {"name": "prob"},
        "frontend": {
            "sampleRate": C.SAMPLE_RATE,
            "windowSamples": C.WINDOW_SAMPLES,
            "frameLength": C.FRAME_LEN,
            "frameStep": C.FRAME_STEP,
            "nfft": C.NFFT,
            "nfilt": C.NFILT,
            "preemphasis": C.PREEMPH,
            "targetRms": C.TARGET_RMS,
            "maxGain": C.MAX_GAIN,
        },
        "detector": {
            "threshold": threshold,
            "hopSeconds": C.HOP_SECONDS,
            "minConsecutive": C.MIN_CONSECUTIVE,
            "cooldownSeconds": C.COOLDOWN_SECONDS,
        },
        "metrics": {
            "operatingPoint": metrics.get("operating_point"),
            "clips": metrics.get("clips"),
            "negativeHours": metrics.get("streaming", {}).get("negative_hours"),
        },
    }
    (out / f"{C.MODEL_VERSION}.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"exported {onnx_path} ({onnx_path.stat().st_size / 1024:.0f} KB) sha256={sha[:12]} onnx/keras max diff {max_diff:.2e}")

    if args.app_dir:
        pub = args.app_dir / "public" / "wake-word"
        fix = args.app_dir / "src" / "lib" / "wakeWord" / "__fixtures__"
        pub.mkdir(parents=True, exist_ok=True)
        fix.mkdir(parents=True, exist_ok=True)
        shutil.copy(onnx_path, pub / onnx_path.name)
        shutil.copy(out / f"{C.MODEL_VERSION}.json", pub / f"{C.MODEL_VERSION}.json")
        shutil.copy(out / f"{C.MODEL_VERSION}.parity.json", fix / f"{C.MODEL_VERSION}.parity.json")
        print(f"copied model + metadata to {pub} and parity fixture to {fix}")


if __name__ == "__main__":
    main()
