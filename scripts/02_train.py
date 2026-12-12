#!/usr/bin/env python3
"""Fine-tune Whisper on the Egyptian dialect training split.

Usage:
    python scripts/02_train.py --output-dir checkpoints/tiny-augmented --steps 1000
    python scripts/02_train.py --output-dir checkpoints/tiny-clean --steps 1000 --no-augment
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asr.data import read_manifest  # noqa: E402
from asr.evaluate import score_predictions, transcribe_condition  # noqa: E402
from asr.model import load_model, load_processor, set_single_thread  # noqa: E402
from asr.train import TrainConfig, train  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", default="data/train.csv")
    parser.add_argument("--dev-manifest", default="data/dev.csv")
    parser.add_argument("--model-name", default="openai/whisper-tiny")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-train-segments", type=int, default=0)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--freeze-encoder-layers", type=int, default=2)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    args = parser.parse_args()

    set_single_thread()
    train_segments = read_manifest(args.train_manifest)
    dev_segments = read_manifest(args.dev_manifest)
    if args.max_train_segments:
        train_segments = train_segments[: args.max_train_segments]

    processor = load_processor(args.model_name)
    model = load_model(args.model_name)

    def eval_fn(current_model, step, segments):
        predictions = transcribe_condition(
            current_model,
            processor,
            segments,
            "clean",
            max_new_tokens=args.max_new_tokens,
            progress_every=0,
        )
        metrics = score_predictions(predictions)
        return {"dev_wer": metrics["wer"], "dev_cer": metrics["cer"]}

    cfg = TrainConfig(
        model_name=args.model_name,
        output_dir=args.output_dir,
        max_steps=args.steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        seed=args.seed,
        use_augmentation=not args.no_augment,
        freeze_encoder_layers=args.freeze_encoder_layers,
        gradient_checkpointing=args.gradient_checkpointing,
        eval_every=args.eval_every,
        eval_samples=args.eval_samples,
        max_new_tokens=args.max_new_tokens,
    )
    log = train(cfg, train_segments, dev_segments, processor, model, eval_fn=eval_fn)

    meta = {
        "model_name": args.model_name,
        "output_dir": args.output_dir,
        "train_segments": len(train_segments),
        "dev_segments": len(dev_segments),
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "augmentation": not args.no_augment,
        "seed": args.seed,
        "final_train_loss": next((r["train_loss"] for r in reversed(log) if "train_loss" in r), None),
        "last_logged_dev_wer": next((r["dev_wer"] for r in reversed(log) if "dev_wer" in r), None),
    }
    Path(args.output_dir, "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
