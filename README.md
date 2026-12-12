# Egyptian Dialect ASR

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Setup](#setup)
- [Demo](#demo)
- [Results](#results)
- [Contributing](#contributing)
- [Licence](#licence)
- [Author](#author)

## Overview

"Voices of the Pharaohs: New Techniques in Arabic Speech Recognition for the Egyptian Dialect" was proposed for AIC-2, the AI track of the 8th [International Competition of the Military Technical College (ICMTC)](https://aic.conferences.ekb.eg/). The [Military Technical College competition directory](https://www.mtc.edu.eg/mtcwebsite/Competition.aspx) also lists the event.

The [original abstract](notebook.ipynb) described SpeechT5, MMS, PyDub, SpeechRecognition, more than 100 hours of Egyptian Arabic speech, and speaker diarization. The repository previously held the abstract, the [blank team proposal form](paper/ICMTC%202024%20_%20AIC.pdf), and the [competition rules and format](paper/info.pdf), but no audio, implementation, or results.

This implementation is a separate experiment. It adapts [multilingual Whisper tiny](https://huggingface.co/openai/whisper-tiny) on the [MGB-3 Egyptian Arabic mirror](https://huggingface.co/datasets/MightyStudent/Egyptian-ASR-MGB-3). The 2024 rules prohibited fine-tuning an existing speech-to-text model, so this is neither a competition submission nor a reproduction of the original experiment. The [Hugging Face project page](https://huggingface.co/spaces/elsayedelmandoh/egyptian-dialect-asr-paper) is a placeholder, not a running transcription demo.

## Key Features

- Prepares 16 kHz mono WAV files and holds out whole programmes for validation and testing.
- Fine-tunes Whisper with optional pink noise, competing speech and speed perturbation.
- Compares the baseline and adapted checkpoint on the same clips using corpus word error rate (WER) and character error rate (CER). The overlap test scores the target transcript against interfering speech; it does not identify speakers or report diarization error rate (DER).

## Setup

From the repository root with Python 3.10 or newer:

```sh
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
python scripts/01_prepare_data.py
python scripts/02_train.py --output-dir checkpoints/tiny-augmented --steps 500 --eval-every 125 --eval-samples 16 --seed 7
python scripts/03_evaluate.py --tag zero_shot --limit 12 --batch-size 4 --max-new-tokens 160
python scripts/03_evaluate.py --tag finetuned_augmented --checkpoint checkpoints/tiny-augmented --limit 12 --batch-size 4 --max-new-tokens 160
python scripts/04_make_figure.py --curves finetuned_augmented=checkpoints/tiny-augmented/train_log.csv
```

The first run downloads about 920 MB of dataset files plus the model. Audio and checkpoints remain local. See [data preparation](docs/data.md) and the [experiment notes](docs/experiments.md) for split and scoring details.

## Demo

[![The pipeline running in a terminal: one clip transcribed and scored](docs/media/demo-poster.png)](docs/media/demo.mp4)

Sixteen seconds of the pipeline running in a terminal: `scripts/05_demo_clip.py` writes one
23-second clip from a held-out programme to a 16 kHz mono WAV file, transcribes it with
`openai/whisper-tiny` (Arabic forced, greedy decoding) and prints the reference, the
hypothesis and the WER and CER for that clip. No narration or captions; the recording
shows the command and its output as they happen.

## Results

The public mirror yielded **1,159 clips (8.01 hours)**: 929 train (6.42 h), 106 validation (0.72 h), and 124 test (0.87 h). The CPU run took 500 optimizer steps with one clip sampled per step from the training split, with replacement. The final checkpoint and the zero-shot baseline were scored on the same 12 test clips (5.05 minutes across 5 held-out programmes).

| Test condition | Baseline WER | Adapted WER | Baseline CER | Adapted CER |
| --- | ---: | ---: | ---: | ---: |
| As published | 88.45% | 74.42% | 50.83% | 45.52% |
| Synthetic noise, 10 dB SNR | 100.00% | 124.21% | 70.69% | 73.31% |
| Synthetic overlap and noise | 108.25% | 131.09% | 82.00% | 85.81% |

On the clean held-out clips, the adapted model cut word error rate from 88.45% to 74.42% and character error rate from 50.83% to 45.52%, from 500 CPU steps of a tiny model.

The two synthetic rows are the limit of that adaptation, not a second result. A small model, a short adaptation run and no clean-only control mean those two conditions test how far the adapted checkpoint carries to audio it was not adapted on, so they measure domain shift rather than a fair comparison of the two models.

Read them with the sample size in mind: 12 clips, so these are not estimates for the full test set or for real recordings of overlapping speakers. WER can exceed 100% when insertions push the total edits above the number of reference words.

![WER and CER by test condition, and WER during training on a separate validation slice](docs/images/results.png)

[Baseline metrics](docs/results/metrics_zero_shot.json) · [Adapted metrics](docs/results/metrics_finetuned_augmented.json) · [Test sample](docs/results/test_sample.json) · [Training log](docs/results/train_log.csv)

## Contributing

Run `uv run pytest` before submitting changes. Keep audio, model checkpoints and exported transcripts out of Git.

## Licence

MIT, copyright Elsayed Elmandoh 2026. The full text is in [LICENSE](LICENSE).
The Whisper checkpoint and the MGB-3 dataset carry their own terms.

## Author

[Elsayed Elmandoh](https://elsayedelmandoh.github.io/) · NLP/LLM Engineer
