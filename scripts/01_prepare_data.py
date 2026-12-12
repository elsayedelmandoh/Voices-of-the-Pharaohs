#!/usr/bin/env python3
"""Download the MGB-3 Egyptian Arabic mirror, write WAV files and split by programme.

Usage:
    python scripts/01_prepare_data.py            # download if needed, then prepare
    python scripts/01_prepare_data.py --skip-download
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asr.data import (  # noqa: E402
    extract_parquet,
    read_manifest,
    split_by_program,
    total_hours,
    write_manifest,
)

DATASET = "MightyStudent/Egyptian-ASR-MGB-3"
FILES = [
    "data/train-00000-of-00002-69f2a5d14e629dff.parquet",
    "data/train-00001-of-00002-860b0ca7a1fb4dc3.parquet",
]
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/main"


def download(raw_dir: Path) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for remote in FILES:
        target = raw_dir / Path(remote).name
        if not target.exists() or target.stat().st_size == 0:
            print(f"downloading {remote} -> {target}", flush=True)
            urllib.request.urlretrieve(f"{BASE_URL}/{remote}", target)
        paths.append(target)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--wav-dir", default="data/wav")
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--train-manifest", default="data/train.csv")
    parser.add_argument("--eval-manifest", default="data/eval.csv")
    parser.add_argument("--dev-manifest", default="data/dev.csv")
    parser.add_argument("--dev-fraction", type=float, default=0.09)
    parser.add_argument("--eval-fraction", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    if args.skip_download:
        parquet_paths = sorted(Path(args.raw_dir).glob("*.parquet"))
        if not parquet_paths:
            raise SystemExit(f"no parquet files in {args.raw_dir}")
        parquet_paths = [str(p) for p in parquet_paths]
    else:
        parquet_paths = [str(p) for p in download(Path(args.raw_dir))]

    print("extracting segments", flush=True)
    segments = extract_parquet(parquet_paths, args.wav_dir)
    write_manifest(segments, args.manifest)

    train, dev, evaluation = split_by_program(
        segments, eval_fraction=args.eval_fraction, dev_fraction=args.dev_fraction, seed=args.seed
    )
    write_manifest(train, args.train_manifest)
    write_manifest(dev, args.dev_manifest)
    write_manifest(evaluation, args.eval_manifest)

    stats = {
        "dataset": DATASET,
        "segments": len(segments),
        "hours": total_hours(segments),
        "programs": len({s.program for s in segments}),
        "train_segments": len(train),
        "train_hours": total_hours(train),
        "train_programs": len({s.program for s in train}),
        "dev_segments": len(dev),
        "dev_hours": total_hours(dev),
        "dev_programs": len({s.program for s in dev}),
        "eval_segments": len(evaluation),
        "eval_hours": total_hours(evaluation),
        "eval_programs": len({s.program for s in evaluation}),
        "mean_duration_s": round(sum(s.duration for s in segments) / max(1, len(segments)), 2),
        "eval_fraction": args.eval_fraction,
        "dev_fraction": args.dev_fraction,
        "split_seed": args.seed,
    }
    out = Path("docs/results/dataset_stats.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
