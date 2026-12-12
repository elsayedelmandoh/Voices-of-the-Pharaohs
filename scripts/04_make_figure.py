#!/usr/bin/env python3
"""Draw docs/images/results.png from the evaluation metrics and training logs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asr.plot import plot  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="docs/results")
    parser.add_argument("--output", default="docs/images/results.png")
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["zero_shot", "finetuned_augmented"],
    )
    parser.add_argument(
        "--curves",
        nargs="*",
        default=["finetuned_augmented=docs/results/train_log.csv"],
    )
    args = parser.parse_args()

    curves = {}
    for item in args.curves:
        tag, _, path = item.partition("=")
        if path and Path(path).exists():
            curves[tag] = Path(path)

    out = plot(Path(args.results_dir), Path(args.output), args.systems, curves)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
