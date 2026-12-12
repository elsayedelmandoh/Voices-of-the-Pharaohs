"""Signal-level augmentation: noise mixing, gain and overlapping speakers.

The competition scores the same systems on clean and on noisy recordings, and
the second round adds overlapping speakers. These helpers build both the
training augmentation and the fixed evaluation conditions.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12)


def mix_at_snr(speech: np.ndarray, interference: np.ndarray, snr_db: float) -> np.ndarray:
    """Add `interference` to `speech` at the requested signal-to-noise ratio."""
    if speech.size == 0:
        return speech.copy()
    n = min(speech.size, interference.size)
    speech, interference = speech[:n], interference[:n]
    speech_rms, noise_rms = rms(speech), rms(interference)
    target_noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
    scaled = interference * (target_noise_rms / noise_rms)
    return (speech + scaled).astype(np.float32)


def white_noise(n: int, rng: np.random.Generator, amplitude: float = 1.0) -> np.ndarray:
    return (rng.standard_normal(n) * amplitude).astype(np.float32)


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f noise: closer to the broadband hum of a street or a car interior."""
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    spectrum = rng.standard_normal(freqs.size) + 1j * rng.standard_normal(freqs.size)
    spectrum[0] = 0.0
    spectrum /= np.sqrt(np.maximum(freqs, 1.0))
    signal = np.fft.irfft(spectrum, n=n)
    return (signal / (rms(signal) + 1e-12)).astype(np.float32)


def add_background_noise(x: np.ndarray, rng: np.random.Generator, snr_range=(5.0, 20.0)) -> np.ndarray:
    snr_db = float(rng.uniform(*snr_range))
    noise = pink_noise(x.size, rng) * rms(x)
    return mix_at_snr(x, noise, snr_db)


def mix_overlapping_speaker(x: np.ndarray, other: np.ndarray, rng: np.random.Generator, snr_range=(0.0, 10.0)) -> np.ndarray:
    """Mix a second talker on top of the target speaker, as in multi-speaker audio."""
    if other.size == 0:
        return x
    snr_db = float(rng.uniform(*snr_range))
    if other.size < x.size:
        reps = int(np.ceil(x.size / other.size))
        other = np.tile(other, reps)
    offset = int(rng.integers(0, max(1, other.size - x.size + 1))) if other.size > x.size else 0
    return mix_at_snr(x, other[offset : offset + x.size], snr_db)


def apply_gain(x: np.ndarray, rng: np.random.Generator, db_range=(-6.0, 3.0)) -> np.ndarray:
    gain_db = float(rng.uniform(*db_range))
    return (x * (10.0 ** (gain_db / 20.0))).astype(np.float32)


def speed_perturb(x: np.ndarray, factor: float) -> np.ndarray:
    """Resample so the same audio plays faster or slower (pitch shifts with it)."""
    if factor == 1.0 or x.size == 0:
        return x
    target_len = max(1, int(round(x.size / factor)))
    positions = np.linspace(0.0, x.size - 1, target_len)
    return np.interp(positions, np.arange(x.size), x).astype(np.float32)


def peak_normalise(x: np.ndarray, target: float = 0.95) -> np.ndarray:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak < 1e-6:
        return x.astype(np.float32)
    return (x * (target / peak)).astype(np.float32)


def train_time_augment(
    x: np.ndarray,
    rng: np.random.Generator,
    other_speaker: np.ndarray | None = None,
    *,
    p_speed: float = 0.2,
    p_noise: float = 0.6,
    p_overlap: float = 0.3,
    p_gain: float = 0.5,
) -> np.ndarray:
    """Apply the augmentation chain used during fine-tuning."""
    out = x
    if rng.random() < p_speed:
        out = speed_perturb(out, float(rng.choice([0.9, 0.95, 1.05, 1.1])))
    if other_speaker is not None and rng.random() < p_overlap:
        out = mix_overlapping_speaker(out, other_speaker, rng)
    if rng.random() < p_noise:
        out = add_background_noise(out, rng)
    if rng.random() < p_gain:
        out = apply_gain(out, rng)
    return peak_normalise(out)
