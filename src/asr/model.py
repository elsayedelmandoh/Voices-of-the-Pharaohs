"""Whisper loading, feature extraction and greedy decoding."""

from __future__ import annotations

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

LANGUAGE = "ar"
TASK = "transcribe"


def set_single_thread() -> None:
    """Keep CPU runs inside the memory and core budget of a small machine."""
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already started; nothing to change


def load_processor(model_name: str) -> WhisperProcessor:
    return WhisperProcessor.from_pretrained(model_name, language=LANGUAGE, task=TASK)


def load_model(model_name: str, device: str = "cpu") -> WhisperForConditionalGeneration:
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    model.to(device)
    model.eval()
    return model


def features_from_audio(processor: WhisperProcessor, audio: np.ndarray) -> torch.Tensor:
    """Log-mel features for one clip, padded or truncated to the 30-second window."""
    return processor(
        audio.astype(np.float32), sampling_rate=16_000, return_tensors="pt"
    ).input_features


def features_from_batch(processor: WhisperProcessor, audios: list[np.ndarray]) -> torch.Tensor:
    return torch.cat([features_from_audio(processor, a) for a in audios], dim=0)


def labels_from_text(processor: WhisperProcessor, text: str) -> torch.Tensor:
    """Token ids for the reference transcript, with the Arabic prompt tokens."""
    return processor(text=text, return_tensors="pt").input_ids


@torch.no_grad()
def transcribe_batch(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    input_features: torch.Tensor,
    max_new_tokens: int = 200,
) -> list[str]:
    """Greedy decode a batch of clips."""
    generated = model.generate(
        input_features,
        language=LANGUAGE,
        task=TASK,
        max_new_tokens=max_new_tokens,
        num_beams=1,
        do_sample=False,
    )
    return [
        processor.tokenizer.decode(row, skip_special_tokens=True).strip() for row in generated
    ]


@torch.no_grad()
def transcribe(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    input_features: torch.Tensor,
    max_new_tokens: int = 200,
) -> str:
    """Greedy decode one clip to text."""
    return transcribe_batch(model, processor, input_features, max_new_tokens)[0]
