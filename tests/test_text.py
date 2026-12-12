import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asr.text import normalize, words  # noqa: E402


def test_diacritics_and_tatweel_are_removed():
    assert normalize("مَرْحَبًا") == "مرحبا"
    assert normalize("مـــرحبا") == "مرحبا"


def test_punctuation_becomes_a_separator():
    assert normalize("إيه؟ ده، كلام.") == "إيه ده كلام"


def test_letter_unification_is_optional():
    assert normalize("أحمد") == "أحمد"
    assert normalize("أحمد", unify_letters=True) == "احمد"


def test_whitespace_collapses():
    assert words(normalize("  كلام    كتير  ")) == ["كلام", "كتير"]
