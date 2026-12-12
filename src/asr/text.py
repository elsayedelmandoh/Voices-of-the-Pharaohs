"""Arabic text normalisation used by both training and scoring.

Dialectal Arabic has no fixed orthography, so reference transcripts and model
output disagree on spelling conventions that carry no meaning for recognition
quality (diacritics, tatweel, punctuation, alef variants). The same normaliser
is applied to references and hypotheses before scoring.
"""

from __future__ import annotations

import re
import unicodedata

# Harakat, tanween, shadda, sukun and the Quranic annotation marks.
DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL_RE = re.compile(r"\u0640")

# Arabic comma/semicolon/question mark, plus the usual ASCII and typographic marks.
PUNCTUATION = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~،؛؟٫٬۔ـ«»“”‘’…")
PUNCTUATION_RE = re.compile("[" + re.escape("".join(sorted(PUNCTUATION))) + "]")

LETTER_MAP = {
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ى": "ي",
    "ئ": "ي",
    "ؤ": "و",
    "ة": "ه",
}


def normalize(
    text: str,
    *,
    strip_diacritics: bool = True,
    drop_punctuation: bool = True,
    unify_letters: bool = False,
    collapse_whitespace: bool = True,
) -> str:
    """Return a comparable form of an Arabic transcript.

    Args:
        text: raw transcript, reference or hypothesis.
        strip_diacritics: remove harakat and tatweel.
        drop_punctuation: remove punctuation, replacing it with a space.
        unify_letters: map alef/hamza/ya/ta-marbuta variants onto one letter.
            Off by default so reported WER keeps spelling distinctions.
        collapse_whitespace: squash runs of whitespace into single spaces.
    """
    if text is None:
        return ""
    out = unicodedata.normalize("NFKC", str(text))
    if strip_diacritics:
        out = DIACRITICS_RE.sub("", out)
        out = TATWEEL_RE.sub("", out)
    if drop_punctuation:
        out = PUNCTUATION_RE.sub(" ", out)
    if unify_letters:
        out = "".join(LETTER_MAP.get(ch, ch) for ch in out)
    out = out.lower()
    if collapse_whitespace:
        out = " ".join(out.split())
    return out.strip()


def words(text: str) -> list[str]:
    """Split normalised text into words."""
    return [w for w in text.split(" ") if w]


def characters(text: str) -> list[str]:
    """Split normalised text into characters, ignoring word boundaries."""
    return [c for c in text if not c.isspace()]
