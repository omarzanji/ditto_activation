"""Shared constants. The browser detector (ditto-app src/lib/wakeWord) mirrors
these values exactly; export.py writes them into the model metadata JSON so the
app never hardcodes them."""

from pathlib import Path

SAMPLE_RATE = 16000
WINDOW_SECONDS = 1.5
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)  # 24000

# python_speech_features.logfbank defaults with nfilt=32
FRAME_LEN = 400  # 25 ms
FRAME_STEP = 160  # 10 ms
NFFT = 512
NFILT = 32
PREEMPH = 0.97
NUM_FRAMES = 1 + -(-(WINDOW_SAMPLES - FRAME_LEN) // FRAME_STEP)  # 149

# Loudness normalisation applied to every 1.5 s window, in training AND serving.
# v3 trained on pydub peak-normalised clips but served RMS-normalised windows;
# a single shared rule removes that skew.
TARGET_RMS = 0.1  # -20 dBFS
MAX_GAIN = 100.0  # +40 dB: never blow silence up to speech level

# Streaming detector policy (what the app runs).
HOP_SECONDS = 0.1
MIN_CONSECUTIVE = 2
COOLDOWN_SECONDS = 2.0

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "artifacts"
MODEL_VERSION = "heyditto-v4"
