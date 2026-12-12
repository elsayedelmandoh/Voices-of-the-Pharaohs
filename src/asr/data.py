"""Data preparation for the Egyptian dialect ASR pipeline.

The corpus used here is the public MGB-3 mirror on the Hugging Face Hub
(`MightyStudent/Egyptian-ASR-MGB-3`): Egyptian broadcast speech from YouTube
channels, cut into 30-second segments with a manual transcript for each one.
Every segment keeps the name of the programme it came from, which is what the
train/evaluation split is built on.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

SAMPLE_RATE = 16_000
MAX_SECONDS = 30.0

PROGRAM_RE = re.compile(r"^(?P<program>.+?)_first_12min_part_(?P<part>\d+)\.wav$", re.IGNORECASE)


@dataclass
class Segment:
    segment_id: str
    program: str
    path: str
    duration: float
    text: str

    def as_row(self) -> dict:
        return asdict(self)


def program_of(filename: str) -> str:
    """Group segments by the programme they were cut from."""
    name = Path(filename).name
    match = PROGRAM_RE.match(name)
    if match:
        return match.group("program")
    return Path(name).stem


def extract_parquet(parquet_paths: list[str], wav_dir: str | Path, log_every: int = 200) -> list[Segment]:
    """Write every segment to a 16 kHz mono WAV file and return the manifest rows."""
    wav_dir = Path(wav_dir)
    wav_dir.mkdir(parents=True, exist_ok=True)
    segments: list[Segment] = []
    for parquet_path in parquet_paths:
        handle = pq.ParquetFile(parquet_path)
        rows = []
        for group in range(handle.metadata.num_row_groups):
            table = handle.read_row_group(group, columns=["audio", "sentence"])
            rows.extend(zip(table.column("audio").to_pylist(), table.column("sentence").to_pylist()))
            del table
        for audio, text in rows:
            if not text or not str(text).strip():
                continue
            source_name = Path(audio["path"]).name
            segment_id = Path(source_name).stem
            out_path = wav_dir / f"{segment_id}.wav"
            if out_path.exists():
                info = sf.info(out_path)
                duration = info.frames / info.samplerate
            else:
                samples, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
                if sr != SAMPLE_RATE:
                    raise ValueError(f"{source_name}: expected {SAMPLE_RATE} Hz, got {sr}")
                if samples.ndim > 1:
                    samples = samples.mean(axis=1)
                # Whisper reads a fixed 30-second window; a few segments run a
                # fraction of a second past it, so keep the first 30 seconds.
                samples = samples[: int(MAX_SECONDS * sr)]
                sf.write(out_path, samples.astype(np.float32), sr, subtype="PCM_16")
                duration = samples.size / sr
                del samples
            duration = min(float(duration), MAX_SECONDS)
            segments.append(
                Segment(
                    segment_id=segment_id,
                    program=program_of(source_name),
                    path=str(out_path),
                    duration=float(round(duration, 3)),
                    text=" ".join(str(text).split()),
                )
            )
            if log_every and len(segments) % log_every == 0:
                print(f"  prepared {len(segments)} segments", flush=True)
    return segments


def write_manifest(segments: list[Segment], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["segment_id", "program", "path", "duration", "text"])
        writer.writeheader()
        for segment in segments:
            writer.writerow(segment.as_row())


def read_manifest(path: str | Path) -> list[Segment]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [
        Segment(
            segment_id=r["segment_id"],
            program=r["program"],
            path=r["path"],
            duration=float(r["duration"]),
            text=r["text"],
        )
        for r in rows
    ]


def split_by_program(
    segments: list[Segment],
    eval_fraction: float = 0.12,
    dev_fraction: float = 0.09,
    seed: int = 13,
) -> tuple[list[Segment], list[Segment], list[Segment]]:
    """Split by programme into train, dev and test.

    Holding out whole programmes keeps evaluation speech away from the shows the
    model was trained on. The dev programmes feed the learning curve; the test
    programmes are only used for the final numbers.
    """
    programs = sorted({s.program for s in segments})
    rng = np.random.default_rng(seed)
    shuffled = list(programs)
    rng.shuffle(shuffled)
    n_test = max(1, int(round(len(shuffled) * eval_fraction)))
    n_dev = max(1, int(round(len(shuffled) * dev_fraction)))
    test_programs = set(shuffled[:n_test])
    dev_programs = set(shuffled[n_test : n_test + n_dev])
    train = [s for s in segments if s.program not in test_programs | dev_programs]
    dev = [s for s in segments if s.program in dev_programs]
    test = [s for s in segments if s.program in test_programs]
    return train, dev, test


def load_audio(path: str | Path) -> np.ndarray:
    samples, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if sr != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {sr}")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    return samples


def total_hours(segments: list[Segment]) -> float:
    return round(sum(s.duration for s in segments) / 3600.0, 2)
