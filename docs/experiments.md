# Experiments

Everything below was run on one CPU core with 2 GB of RAM and no GPU. That budget decides the
size of the model, the number of steps, and how much of the network is trained.

## Systems

| Tag | What it is |
| --- | --- |
| `zero_shot` | `openai/whisper-tiny`, no adaptation, Arabic forced at decode time |
| `finetuned_augmented` | same model, fine-tuned with the noise and overlap augmentation on |

Whisper-tiny is the smallest Whisper checkpoint (37.8 M parameters). It is the largest model
that both fine-tunes and decodes inside this memory budget: `whisper-small` alone needs about
1 GB for its weights, which leaves nothing for gradients on a 2 GB box.

## Fine-tuning recipe

* optimiser AdamW, learning rate 1e-4, 50 warmup steps then cosine decay
* one clip per step, gradient clipping at 1.0
* 500 steps sampled with replacement from 929 training segments
* encoder layers 0 and 1, the two input convolutions and the positional embedding are frozen;
  encoder layers 2 and 3, the cross-attention and the whole decoder are trained
* greedy decoding, `language="ar"`, `task="transcribe"`

Freezing the front of the encoder is a memory decision, not a modelling one. With all 37.8 M
parameters trainable, a single backward pass peaked above the 2 GB the box has and the run was
killed by the OOM reaper; gradient checkpointing fitted but ran three times slower. Freezing
the bottom half of the encoder brings a step down to about 1.8 s at roughly 1.2 GB resident.

## Augmentation

Applied per training clip, at random:

| Augmentation | Probability | Range |
| --- | --- | --- |
| speed perturbation | 0.2 | 0.9, 0.95, 1.05, 1.1 |
| overlapping second talker | 0.3 | 0 to 10 dB SNR, drawn from another training segment |
| pink background noise | 0.6 | 5 to 20 dB SNR |
| random gain | 0.5 | -6 to +3 dB |

Peak normalisation follows the augmentation chain. As a result, any gain applied immediately before normalisation has no independent effect.

## Evaluation

12 evenly spaced clips out of 124 held-out segments, covering all 5 held-out programmes (302.976 s), transcribed under all three conditions with a 160-token output cap. The clean-only fine-tuning control was not run. WER and CER are corpus-level: total substitutions, deletions and insertions over
total reference length, computed after the normalisation in `docs/data.md`.
