#!/usr/bin/env python3
"""Transcribe one clip with the pipeline and score it against its reference.

The clip is read straight from the downloaded parquet, so this runs after
`python scripts/01_prepare_data.py` has fetched data/raw. It writes the WAV
through the same extraction code as data preparation, then prints the
reference, the hypothesis and the WER/CER for that clip.

Usage:
    python scripts/05_demo_clip.py --program moviesDrama_68
    python scripts/05_demo_clip.py --index 12
    python scripts/05_demo_clip.py --program science_40 --checkpoint checkpoints/tiny-augmented
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asr.data import extract_parquet, load_audio, program_of  # noqa: E402
from asr.evaluate import Prediction, score_predictions  # noqa: E402
from asr.model import (  # noqa: E402
    features_from_audio,
    load_model,
    load_processor,
    set_single_thread,
    transcribe,
)


def pick_row(parquet_path: Path, index: int, program: str | None):
    """Stream the parquet to the wanted row instead of loading the whole file.

    With --program, the first clip of that programme is used; programmes are
    what the train/dev/test split is built on, so a held-out name picks a clip
    the model never trained on.
    """
    handle = pq.ParquetFile(parquet_path)
    for position, batch in enumerate(handle.iter_batches(batch_size=1, columns=["audio", "sentence"])):
        if program is None and position != index:
            continue
        audio = batch.column("audio").to_pylist()[0]
        if program is not None and program_of(audio["path"]) != program:
            continue
        text = batch.column("sentence").to_pylist()[0]
        return audio, text, handle.schema_arrow.field("audio").type
    raise SystemExit(f"{parquet_path}: no clip for index {index} / programme {program!r}")


def plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default=None, help="parquet file; defaults to the first one in data/raw")
    parser.add_argument("--index", type=int, default=0, help="row to transcribe")
    parser.add_argument("--program", default=None, help="transcribe the first clip of this programme instead")
    parser.add_argument("--model-name", default="openai/whisper-tiny")
    parser.add_argument("--checkpoint", default=None, help="fine-tuned checkpoint directory")
    parser.add_argument("--wav-dir", default="data/wav")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()

    parquet_path = Path(args.parquet) if args.parquet else sorted(Path("data/raw").glob("*.parquet"))[0]
    audio_row, text, audio_type = pick_row(parquet_path, args.index, args.program)
    with tempfile.TemporaryDirectory() as tmp:
        single = Path(tmp) / "clip.parquet"
        table = pa.table(
            {
                "audio": pa.array([audio_row], type=audio_type),
                "sentence": pa.array([text], type=pa.string()),
            }
        )
        pq.write_table(table, single)
        segment = extract_parquet([str(single)], args.wav_dir)[0]

    set_single_thread()
    source = args.checkpoint or args.model_name
    print(f"clip    : {segment.segment_id}   {segment.duration:.1f} s   16 kHz mono", flush=True)
    print(f"model   : {source}   language ar   greedy decode", flush=True)
    processor = load_processor(source)
    model = load_model(source)

    start = time.time()
    features = features_from_audio(processor, load_audio(segment.path))
    hypothesis = transcribe(model, processor, features, max_new_tokens=args.max_new_tokens)
    decode_seconds = time.time() - start

    prediction = Prediction(segment.segment_id, segment.program, segment.duration, segment.text, hypothesis)
    metrics = score_predictions([prediction])
    counts = metrics["wer_counts"]

    print("reference", flush=True)
    print(f"  {segment.text}", flush=True)
    print("hypothesis", flush=True)
    print(f"  {hypothesis}", flush=True)
    print(f"WER {metrics['wer'] * 100:.1f}%   CER {metrics['cer'] * 100:.1f}%", flush=True)
    print(
        f"words   : {plural(counts['substitutions'], 'substitution')}, "
        f"{plural(counts['deletions'], 'deletion')}, "
        f"{plural(counts['insertions'], 'insertion')} over {counts['reference_length']} reference words",
        flush=True,
    )
    print(f"decoded : {decode_seconds:.1f} s on one CPU core", flush=True)


if __name__ == "__main__":
    main()
