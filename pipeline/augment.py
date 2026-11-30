"""On-the-fly waveform augmentation (training split only).

Fresh random variants every epoch instead of a fixed augmented copy set.
Key additions over v3:
  * random placement of the wake word inside the 1.5 s window. v3 positives all
    started in the first 0.3 s, so the streaming detector only fired once the
    word had scrolled to the front of the buffer (~1 s late);
  * synthetic room reverb, speed perturbation and Bluetooth-style narrowband.
"""

import numpy as np

from . import config as C
from .audio import speech_bounds


def place(clip: np.ndarray, rng: np.random.Generator, label: int) -> np.ndarray:
    out = np.zeros(C.WINDOW_SAMPLES, dtype=np.float32)
    if label == 1:
        s, e = speech_bounds(clip)
        word = clip[s:e][: C.WINDOW_SAMPLES]
        # Word must END inside the window; that's when the detector should fire.
        start = int(rng.integers(0, max(1, C.WINDOW_SAMPLES - len(word) + 1)))
        out[start : start + len(word)] = word
        return out
    if len(clip) >= C.WINDOW_SAMPLES:
        o = int(rng.integers(0, len(clip) - C.WINDOW_SAMPLES + 1))
        return clip[o : o + C.WINDOW_SAMPLES].astype(np.float32)
    o = int(rng.integers(0, C.WINDOW_SAMPLES - len(clip) + 1))
    out[o : o + len(clip)] = clip
    return out


def speed(clip: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    factor = rng.uniform(0.88, 1.12)
    n = max(2, int(len(clip) / factor))
    return np.interp(np.linspace(0, len(clip) - 1, n), np.arange(len(clip)), clip).astype(np.float32)


def reverb(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    rt60 = rng.uniform(0.15, 0.7)
    n = int(C.SAMPLE_RATE * rt60)
    t = np.arange(n) / C.SAMPLE_RATE
    rir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    rir[0] = 1.0
    rir /= np.sqrt(np.sum(rir**2))
    wet = np.fft.irfft(np.fft.rfft(x, len(x) + n) * np.fft.rfft(rir, len(x) + n))[: len(x)]
    mix = rng.uniform(0.3, 1.0)
    return ((1 - mix) * x + mix * wet).astype(np.float32)


def narrowband(x: np.ndarray) -> np.ndarray:
    """Simulate an 8 kHz Bluetooth mic: crude 4 kHz lowpass via FFT mask."""
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1 / C.SAMPLE_RATE)
    spec[(freqs > 3800) | (freqs < 150)] = 0
    return np.fft.irfft(spec, len(x)).astype(np.float32)


def colored_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    exponent = rng.choice([0.0, 1.0, 2.0])  # white / pink / brown
    spec = np.fft.rfft(white)
    f = np.maximum(np.fft.rfftfreq(n), 1.0 / n)
    spec /= f ** (exponent / 2)
    noise = np.fft.irfft(spec, n)
    return (noise / (np.std(noise) + 1e-12)).astype(np.float32)


def mix_snr(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    xr = np.sqrt(np.mean(x**2)) + 1e-9
    nr = np.sqrt(np.mean(noise**2)) + 1e-9
    return (x + noise * (xr / (10 ** (snr_db / 20)) / nr)).astype(np.float32)


def dither(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add a mic-like noise floor (-90..-60 dBFS).

    Real microphones never emit exact digital zeros. Without this, zero-padded
    clips produce log(eps) = -36 feature bins that only the "silence"
    negatives share, and the model learns "padding => not the wake word"
    (v4 draft: clean recall 2.8%)."""
    return (x + rng.standard_normal(len(x)) * 10 ** rng.uniform(-4.5, -3.0)).astype(np.float32)


def augment(
    clip: np.ndarray, label: int, backgrounds: list[np.ndarray], rng: np.random.Generator
) -> np.ndarray:
    if rng.random() < 0.4:
        clip = speed(clip, rng)
    x = place(clip, rng, label)
    if rng.random() < 0.3:
        x = reverb(x, rng)
    if backgrounds and rng.random() < 0.6:
        bg = backgrounds[int(rng.integers(len(backgrounds)))]
        bg = place(bg, rng, 0)
        x = mix_snr(x, bg, rng.uniform(0, 25))
    if rng.random() < 0.25:
        x = mix_snr(x, colored_noise(len(x), rng), rng.uniform(5, 35))
    if rng.random() < 0.15:
        x = narrowband(x)
    return dither(x, rng)
