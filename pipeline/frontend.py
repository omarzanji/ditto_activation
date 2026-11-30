"""Feature frontend: loudness normalisation + log mel filterbank.

Pure numpy and batched. Bit-for-bit compatible (to float tolerance) with
python_speech_features.logfbank(sig, 16000, nfilt=32), which v3 used, and
ported 1:1 to TypeScript in ditto-app (src/lib/wakeWord/logfbank.ts).
"""

from functools import lru_cache

import numpy as np

from . import config as C

EPS = np.finfo(float).eps


def hz2mel(hz):
    return 2595 * np.log10(1 + hz / 700.0)


def mel2hz(mel):
    return 700 * (10 ** (mel / 2595.0) - 1)


@lru_cache(maxsize=1)
def filterbank() -> np.ndarray:
    """(NFILT, NFFT//2+1) triangular mel filters, identical to psf.get_filterbanks."""
    lowmel, highmel = hz2mel(0), hz2mel(C.SAMPLE_RATE / 2)
    melpoints = np.linspace(lowmel, highmel, C.NFILT + 2)
    bins = np.floor((C.NFFT + 1) * mel2hz(melpoints) / C.SAMPLE_RATE)
    fb = np.zeros([C.NFILT, C.NFFT // 2 + 1])
    for j in range(C.NFILT):
        for i in range(int(bins[j]), int(bins[j + 1])):
            fb[j, i] = (i - bins[j]) / (bins[j + 1] - bins[j])
        for i in range(int(bins[j + 1]), int(bins[j + 2])):
            fb[j, i] = (bins[j + 2] - i) / (bins[j + 2] - bins[j + 1])
    return fb


def fit_window(audio: np.ndarray) -> np.ndarray:
    """Truncate / zero-pad the last axis to exactly WINDOW_SAMPLES."""
    n = audio.shape[-1]
    if n >= C.WINDOW_SAMPLES:
        return audio[..., : C.WINDOW_SAMPLES]
    pad = [(0, 0)] * (audio.ndim - 1) + [(0, C.WINDOW_SAMPLES - n)]
    return np.pad(audio, pad)


def normalize(audio: np.ndarray) -> np.ndarray:
    """RMS-normalise each window to TARGET_RMS with gain capped at MAX_GAIN."""
    audio = np.asarray(audio, dtype=np.float64)
    rms = np.sqrt(np.mean(audio**2, axis=-1, keepdims=True))
    gain = np.minimum(C.TARGET_RMS / np.maximum(rms, 1e-12), C.MAX_GAIN)
    return audio * gain


def logfbank(audio: np.ndarray) -> np.ndarray:
    """(..., WINDOW_SAMPLES) waveform -> (..., NUM_FRAMES, NFILT) log filterbank."""
    sig = np.asarray(audio, dtype=np.float64)
    sig = np.concatenate([sig[..., :1], sig[..., 1:] - C.PREEMPH * sig[..., :-1]], axis=-1)
    padlen = (C.NUM_FRAMES - 1) * C.FRAME_STEP + C.FRAME_LEN
    sig = np.pad(sig, [(0, 0)] * (sig.ndim - 1) + [(0, padlen - sig.shape[-1])])
    idx = np.arange(C.FRAME_LEN)[None, :] + C.FRAME_STEP * np.arange(C.NUM_FRAMES)[:, None]
    frames = sig[..., idx]
    pspec = (np.abs(np.fft.rfft(frames, C.NFFT)) ** 2) / C.NFFT
    with np.errstate(all="ignore"):  # spurious Accelerate matmul warnings
        feat = pspec @ filterbank().T
    feat = np.where(feat == 0, EPS, feat)
    return np.log(feat)


def features(audio: np.ndarray) -> np.ndarray:
    """Canonical model input: (..., NUM_FRAMES, NFILT, 1) float32."""
    return logfbank(normalize(fit_window(audio)))[..., None].astype(np.float32)


def legacy_v3_features(audio: np.ndarray) -> np.ndarray:
    """v3 training frontend (peak normalise, then logfbank). Baseline evals only."""
    audio = fit_window(np.asarray(audio, dtype=np.float64))
    peak = np.max(np.abs(audio), axis=-1, keepdims=True)
    audio = audio * (0.999 / np.maximum(peak, 1e-12))
    return logfbank(audio)[..., None].astype(np.float32)
