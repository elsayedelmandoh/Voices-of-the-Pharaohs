# Data

## Corpus

The repository shipped with the abstract, blank proposal form, and rules, but no audio. The pipeline runs on a public
Egyptian dialect corpus instead: the **MGB-3** Egyptian Arabic mirror on the Hugging Face Hub,
[`MightyStudent/Egyptian-ASR-MGB-3`](https://huggingface.co/datasets/MightyStudent/Egyptian-ASR-MGB-3).

MGB-3 is the 2017 Multi-Genre Broadcast challenge's Egyptian Arabic track: about 16 hours of
Egyptian broadcast speech collected from YouTube channels, the first 12 minutes of each
programme manually transcribed by four transcribers against a shared transcription guideline.
The mirror keeps the segments whose source videos are still online, at 16 kHz mono, cut into
30-second pieces, each with its transcript. It is real Egyptian dialect in real recording
conditions, which is what the competition was about.

| Split | Programmes | Segments | Hours |
| --- | --- | --- | --- |
| Train | 36 | 929 | 6.42 |
| Dev | 4 | 106 | 0.72 |
| Test | 5 | 124 | 0.87 |
| **Total** | **45** | **1159** | **8.01** |

The split is by **programme**, not by segment: every segment carries the name of the show it
was cut from (`comedy_78_first_12min_part_3.wav`), and whole programmes are assigned to train,
dev or test. Programme IDs do not cross splits; this does not guarantee speaker-level separation.
Programmes were shuffled with a fixed seed (`13`) and the first 5 went to test, the next 4 to
dev, the rest to train, so the split is reproducible from the manifest alone.

Segments run 0.4 to 30 seconds (mean 24.9 s). A handful crossed 30.0 s by a fraction of a
second and are trimmed to the 30-second window Whisper reads; nothing else is trimmed.

## Evaluation conditions

The competition scored the same systems twice: 3 hours of clean recordings, then 3 hours of
noisy recordings, and a multi-speaker round with overlapping speech. The pipeline makes related synthetic stress tests from the held-out programmes, with a fixed seed so every system sees the
same audio:

| Condition | How it is built |
| --- | --- |
| `clean` | the segment as published |
| `noisy` | 1/f ("pink") noise mixed in at 10 dB SNR |
| `overlap_noisy` | a second programme's talker mixed on top at 5 dB SNR, plus 15 dB pink noise |

The noise is synthetic. It models broadband interference and a competing talker, not a
particular street or studio, so the absolute numbers on these conditions are not comparable
to the competition's own test sets. What they can show is how much a system degrades when the
signal gets harder, and whether augmentation narrows that gap.

## Text normalisation

Dialectal Arabic has no fixed orthography, so references and hypotheses disagree on things
that do not affect recognition quality. Before scoring, both sides get the same treatment:

* diacritics (harakat, tanween, shadda, sukun) and tatweel removed
* Arabic and ASCII punctuation replaced with a space
* lowercased, whitespace collapsed

Alef, hamza, ya and ta-marbuta variants are **not** unified in the reported numbers, so the
WER keeps those spelling distinctions. `scripts/03_evaluate.py` also records a second pass
with letter unification on (`wer_unified_letters`, `cer_unified_letters`) so the size of that
effect is visible.
