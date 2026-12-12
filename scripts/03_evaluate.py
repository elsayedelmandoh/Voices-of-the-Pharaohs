#!/usr/bin/env python3
"""Transcribe the held-out split under each condition and report WER and CER.

Usage:
    python scripts/03_evaluate.py --model-name openai/whisper-tiny --tag zero_shot
    python scripts/03_evaluate.py --checkpoint checkpoints/tiny-augmented --tag finetuned_augmented
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asr.data import read_manifest  # noqa: E402
from asr.evaluate import (  # noqa: E402
    save_metrics,
    score_predictions,
    transcribe_condition,
    write_predictions,
)
from asr.model import load_model, load_processor, set_single_thread  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-manifest", default="data/eval.csv")
    parser.add_argument("--model-name", default="openai/whisper-tiny")
    parser.add_argument("--checkpoint", default=None, help="fine-tuned checkpoint directory")
    parser.add_argument("--tag", required=True, help="name used in output file names")
    parser.add_argument("--conditions", nargs="+", default=["clean", "noisy", "overlap_noisy"])
    parser.add_argument("--limit", type=int, default=0, help="evaluate an evenly spaced sample of N segments")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--out-dir", default="docs/results")
    args = parser.parse_args()

    set_single_thread()
    segments = read_manifest(args.eval_manifest)
    if args.limit and args.limit < len(segments):
        # Evenly spaced, so the sample covers every held-out programme.
        step = len(segments) / args.limit
        segments = [segments[int(i * step)] for i in range(args.limit)]

    source = args.checkpoint or args.model_name
    processor = load_processor(source)
    model = load_model(source)

    out_dir = Path(args.out_dir)
    results = {"tag": args.tag, "model": source, "segments": len(segments), "conditions": {}}
    for condition in args.conditions:
        print(f"transcribing {condition} ({len(segments)} segments)", flush=True)
        predictions = transcribe_condition(
            model,
            processor,
            segments,
            condition,
            seed=args.seed,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )
        metrics = score_predictions(predictions)
        metrics_unified = score_predictions(predictions, unify_letters=True)
        write_predictions(predictions, out_dir / f"predictions_{args.tag}_{condition}.csv")
        results["conditions"][condition] = {
            "wer": metrics["wer"],
            "cer": metrics["cer"],
            "wer_counts": metrics["wer_counts"],
            "cer_counts": metrics["cer_counts"],
            "wer_unified_letters": metrics_unified["wer"],
            "cer_unified_letters": metrics_unified["cer"],
        }
        print(
            f"{condition}: WER {metrics['wer']:.4f}  CER {metrics['cer']:.4f}",
            flush=True,
        )

    save_metrics(results, out_dir / f"metrics_{args.tag}.json")
    print(json.dumps({k: {"wer": v["wer"], "cer": v["cer"]} for k, v in results["conditions"].items()}, indent=2))


if __name__ == "__main__":
    main()
