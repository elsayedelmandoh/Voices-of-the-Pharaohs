import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asr.metrics import align_counts, corpus_cer, corpus_wer, score  # noqa: E402


def test_identical_sequences_have_no_errors():
    counts = align_counts(["a", "b", "c"], ["a", "b", "c"])
    assert (counts.substitutions, counts.deletions, counts.insertions) == (0, 0, 0)
    assert counts.correct == 3
    assert counts.rate == 0.0


def test_one_substitution():
    counts = align_counts(["a", "b", "c"], ["a", "x", "c"])
    assert counts.substitutions == 1
    assert counts.rate == 1 / 3


def test_deletion_and_insertion_are_counted_separately():
    deleted = align_counts(["a", "b", "c"], ["a", "c"])
    assert deleted.deletions == 1 and deleted.insertions == 0
    inserted = align_counts(["a", "b"], ["a", "x", "b"])
    assert inserted.insertions == 1 and inserted.deletions == 0


def test_empty_hypothesis_is_all_deletions():
    counts = align_counts(["a", "b"], [])
    assert counts.deletions == 2
    assert counts.rate == 1.0


def test_corpus_rates_aggregate_over_utterances():
    wer = corpus_wer(["a b c d"], ["a b c x"])
    assert wer.reference_length == 4
    assert abs(wer.rate - 0.25) < 1e-9
    cer = corpus_cer(["abc"], ["abd"])
    assert abs(cer.rate - 1 / 3) < 1e-9


def test_score_reports_both_rates():
    result = score(["مرحبا بيك"], ["مرحبا بك"])
    assert set(result) >= {"wer", "cer", "wer_counts", "cer_counts"}
    assert 0.0 < result["wer"] <= 1.0
