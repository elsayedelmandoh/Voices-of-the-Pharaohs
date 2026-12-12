"""Transcription and scoring over a manifest, under a named audio condition."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import augment
from .data import Segment, load_audio
from .metrics import score
from .model import features_from_batch, transcribe_batch
from .text import normalize


@dataclass
class Prediction:
    segment_id: str
    program: str
    duration: float
    reference: str
    hypothesis: str


def build_condition(
    segments: list[Segment],
    condition: str,
    seed: int = 2024,
) -> list[tuple[Segment, np.ndarray]]:
    """Materialise the audio for one evaluation condition.

    clean          - the segment as published
    noisy          - pink background noise mixed in at 10 dB SNR
    overlap_noisy  - a second programme's talker at 5 dB SNR, plus noise at 15 dB
    """
    rng = np.random.default_rng(seed)
    out: list[tuple[Segment, np.ndarray]] = []
    programs = sorted({s.program for s in segments})
    for segment in segments:
        audio = load_audio(segment.path)
        if condition == "clean":
            out.append((segment, audio))
            continue
        if condition == "noisy":
            noise = augment.pink_noise(audio.size, rng) * augment.rms(audio)
            out.append((segment, augment.peak_normalise(augment.mix_at_snr(audio, noise, 10.0))))
            continue
        if condition == "overlap_noisy":
            others = [p for p in programs if p != segment.program] or programs
            partner_program = others[int(rng.integers(0, len(others)))]
            candidates = [s for s in segments if s.program == partner_program]
            partner = candidates[int(rng.integers(0, len(candidates)))]
            interference = load_audio(partner.path)
            mixed = augment.mix_overlapping_speaker(audio, interference, rng, snr_range=(5.0, 5.0))
            noise = augment.pink_noise(audio.size, rng) * augment.rms(audio)
            mixed = augment.mix_at_snr(mixed, noise, 15.0)
            out.append((segment, augment.peak_normalise(mixed)))
            continue
        raise ValueError(f"unknown condition: {condition}")
    return out


def transcribe_condition(
    model,
    processor,
    segments: list[Segment],
    condition: str,
    *,
    seed: int = 2024,
    max_new_tokens: int = 200,
    batch_size: int = 4,
    progress_every: int = 20,
) -> list[Prediction]:
    """Transcribe every segment under one condition, decoding in small batches."""
    prepared = build_condition(segments, condition, seed=seed)
    predictions: list[Prediction] = []
    for start in range(0, len(prepared), batch_size):
        chunk = prepared[start : start + batch_size]
        features = features_from_batch(processor, [audio for _, audio in chunk])
        hypotheses = transcribe_batch(model, processor, features, max_new_tokens=max_new_tokens)
        for (segment, _), hypothesis in zip(chunk, hypotheses):
            predictions.append(
                Prediction(
                    segment_id=segment.segment_id,
                    program=segment.program,
                    duration=segment.duration,
                    reference=segment.text,
                    hypothesis=hypothesis,
                )
            )
        done = len(predictions)
        if progress_every and done % progress_every < batch_size:
            print(f"  {condition}: {done}/{len(prepared)} transcribed", flush=True)
    return predictions


def score_predictions(predictions: list[Prediction], *, unify_letters: bool = False) -> dict:
    references = [normalize(p.reference, unify_letters=unify_letters) for p in predictions]
    hypotheses = [normalize(p.hypothesis, unify_letters=unify_letters) for p in predictions]
    return score(references, hypotheses)


def write_predictions(predictions: list[Prediction], path: str | Path) -> None:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["segment_id", "program", "duration", "reference", "hypothesis"],
        )
        writer.writeheader()
        for p in predictions:
            writer.writerow(
                {
                    "segment_id": p.segment_id,
                    "program": p.program,
                    "duration": p.duration,
                    "reference": p.reference,
                    "hypothesis": p.hypothesis,
                }
            )


def save_metrics(metrics: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
