import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asr import augment  # noqa: E402


def test_mix_at_snr_hits_the_requested_ratio():
    rng = np.random.default_rng(0)
    speech = np.sin(np.linspace(0, 400, 16_000)).astype(np.float32)
    noise = augment.white_noise(16_000, rng)
    mixed = augment.mix_at_snr(speech, noise, 10.0)
    residual = mixed - speech
    observed = 20 * np.log10(augment.rms(speech) / augment.rms(residual))
    assert abs(observed - 10.0) < 0.5


def test_speed_perturb_shortens_audio():
    audio = np.ones(16_000, dtype=np.float32)
    assert augment.speed_perturb(audio, 1.1).size < audio.size
    assert augment.speed_perturb(audio, 0.9).size > audio.size


def test_peak_normalise_bounds_signal():
    audio = np.array([0.0, 4.0, -2.0], dtype=np.float32)
    assert np.max(np.abs(augment.peak_normalise(audio))) <= 1.0


def test_train_time_augment_keeps_shape_reasonable():
    rng = np.random.default_rng(3)
    audio = np.sin(np.linspace(0, 800, 8_000)).astype(np.float32)
    other = np.sin(np.linspace(0, 400, 8_000)).astype(np.float32)
    out = augment.train_time_augment(audio, rng, other)
    assert out.size > 0
    assert np.max(np.abs(out)) <= 1.0
