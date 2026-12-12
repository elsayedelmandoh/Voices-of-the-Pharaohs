"""Fine-tuning loop for Whisper on Egyptian dialect speech.

Deliberately plain: one optimizer, a warmup plus cosine schedule, gradient
clipping, periodic evaluation so the run produces a learning curve, and a
resume file so a long CPU run can be interrupted and continued.
"""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from . import augment
from .data import Segment, load_audio
from .model import features_from_audio, labels_from_text


@dataclass
class TrainConfig:
    model_name: str = "openai/whisper-tiny"
    output_dir: str = "checkpoints/whisper-tiny-egyptian"
    max_steps: int = 1200
    grad_accum: int = 1
    learning_rate: float = 1e-4
    warmup_steps: int = 50
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    seed: int = 7
    use_augmentation: bool = True
    log_every: int = 25
    eval_every: int = 300
    eval_samples: int = 24
    save_every: int = 100
    gradient_checkpointing: bool = False
    freeze_encoder_layers: int = 2
    max_new_tokens: int = 200
    resume: bool = True


class AugmentedASRDataset(Dataset):
    """Random windows over the training segments, with optional augmentation."""

    def __init__(
        self,
        segments: list[Segment],
        processor: WhisperProcessor,
        *,
        augment_training: bool,
        seed: int = 7,
    ) -> None:
        self.segments = segments
        self.processor = processor
        self.augment_training = augment_training
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, index: int):
        segment = self.segments[index]
        audio = load_audio(segment.path)
        if self.augment_training:
            other = None
            if len(self.segments) > 1:
                other_segment = self.segments[int(self.rng.integers(0, len(self.segments)))]
                if other_segment.segment_id != segment.segment_id:
                    other = load_audio(other_segment.path)
            audio = augment.train_time_augment(audio, self.rng, other)
        input_features = features_from_audio(self.processor, audio)[0]
        labels = labels_from_text(self.processor, segment.text)[0]
        return input_features, labels


def _lr_lambda(warmup_steps: int, max_steps: int):
    def schedule(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return schedule


def _rss_mb() -> int:
    try:
        status = Path("/proc/self/status").read_text()
        return int(status.split("VmRSS:")[1].split()[0]) // 1024
    except Exception:
        return 0


def _write_log(log: list[dict], path: Path) -> None:
    fieldnames = sorted({k for row in log for k in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in log:
            writer.writerow(row)


def train(
    cfg: TrainConfig,
    train_segments: list[Segment],
    dev_segments: list[Segment],
    processor: WhisperProcessor,
    model: WhisperForConditionalGeneration,
    eval_fn=None,
) -> list[dict]:
    """Fine-tune and return the per-step log rows."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    dataset = AugmentedASRDataset(
        train_segments, processor, augment_training=cfg.use_augmentation, seed=cfg.seed
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _lr_lambda(cfg.warmup_steps, cfg.max_steps)
    )

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_path = output_dir / "resume.pt"
    log_path = output_dir / "train_log.csv"

    log: list[dict] = []
    step = 0
    running: list[float] = []
    started = time.time()

    if cfg.resume and resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step = state["step"]
        log = state["log"]
        running = state.get("running", [])
        print(f"resumed from {resume_path} at step {step}", flush=True)

    # Keep the activation footprint low enough for a small CPU box: the front
    # encoder layers and the input convolutions stay frozen, the upper encoder
    # blocks, cross-attention and the decoder are trained.
    if cfg.freeze_encoder_layers:
        for layer in model.model.encoder.layers[: cfg.freeze_encoder_layers]:
            for parameter in layer.parameters():
                parameter.requires_grad_(False)
        for module in (model.model.encoder.conv1, model.model.encoder.conv2, model.model.encoder.embed_positions):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    model.train()

    if eval_fn is not None and dev_segments and step == 0:
        row = eval_fn(model, step, dev_segments[: cfg.eval_samples])
        row.update({"step": 0, "wall_clock_s": 0.0})
        log.append(row)
        _write_log(log, log_path)
        print(f"step 0 eval: {row}", flush=True)

    order_rng = np.random.default_rng(cfg.seed + 1 + step)
    while step < cfg.max_steps:
        index = int(order_rng.integers(0, len(dataset)))
        input_features, labels = dataset[index]
        outputs = model(input_features=input_features.unsqueeze(0), labels=labels.unsqueeze(0))
        loss = outputs.loss / cfg.grad_accum
        running.append(float(outputs.loss.item()))
        loss.backward()
        del outputs, loss, input_features, labels

        if (step + 1) % cfg.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        step += 1

        if step % cfg.log_every == 0 or step == cfg.max_steps:
            row = {
                "step": step,
                "train_loss": round(float(np.mean(running[-cfg.log_every :])), 4),
                "lr": round(scheduler.get_last_lr()[0], 8),
                "wall_clock_s": round(time.time() - started, 1),
                "rss_mb": _rss_mb(),
            }
            log.append(row)
            print(row, flush=True)
            _write_log(log, log_path)

        if eval_fn is not None and dev_segments and step % cfg.eval_every == 0 and step < cfg.max_steps:
            row = eval_fn(model, step, dev_segments[: cfg.eval_samples])
            row.update({"step": step, "wall_clock_s": round(time.time() - started, 1)})
            log.append(row)
            _write_log(log, log_path)
            print(f"step {step} eval: {row}", flush=True)
            model.train()

        if step % cfg.save_every == 0:
            torch.save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "log": log,
                    "running": running[-50:],
                },
                resume_path,
            )

    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    _write_log(log, log_path)
    print(f"saved checkpoint to {output_dir} in {time.time() - started:.0f}s", flush=True)
    return log
