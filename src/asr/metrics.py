"""Word and character error rates with the S/D/I breakdown the competition uses.

WER = (S + D + I) / N, where N is the number of words in the reference
(N = S + D + C). The same definition applies at character level for CER.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Sequence

from .text import characters, words


@dataclass
class ErrorCounts:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    correct: int = 0
    reference_length: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        if self.reference_length == 0:
            return 0.0 if self.errors == 0 else 1.0
        return self.errors / self.reference_length

    def as_dict(self) -> dict:
        d = asdict(self)
        d["errors"] = self.errors
        d["rate"] = round(self.rate, 6)
        return d


def align_counts(reference: Sequence[str], hypothesis: Sequence[str]) -> ErrorCounts:
    """Levenshtein alignment between two token sequences, with backtrace.

    Ties resolve towards a match, then a substitution, then a deletion, then an
    insertion, so the counts are deterministic.
    """
    n, m = len(reference), len(hypothesis)
    counts = ErrorCounts(reference_length=n)
    if n == 0:
        counts.insertions = m
        return counts

    # dp[i][j] = edit distance between reference[:i] and hypothesis[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = reference[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hypothesis[j - 1] else 1
            row[j] = min(prev[j - 1] + cost, prev[j] + 1, row[j - 1] + 1)

    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                if cost == 0:
                    counts.correct += 1
                else:
                    counts.substitutions += 1
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            counts.deletions += 1
            i -= 1
            continue
        counts.insertions += 1
        j -= 1
    return counts


def _add(total: ErrorCounts, part: ErrorCounts) -> None:
    total.substitutions += part.substitutions
    total.deletions += part.deletions
    total.insertions += part.insertions
    total.correct += part.correct
    total.reference_length += part.reference_length


def corpus_wer(references: Sequence[str], hypotheses: Sequence[str]) -> ErrorCounts:
    """Corpus-level WER: total word errors divided by total reference words."""
    total = ErrorCounts()
    for ref, hyp in zip(references, hypotheses):
        _add(total, align_counts(words(ref), words(hyp)))
    return total


def corpus_cer(references: Sequence[str], hypotheses: Sequence[str]) -> ErrorCounts:
    """Corpus-level CER: total character errors divided by total reference characters."""
    total = ErrorCounts()
    for ref, hyp in zip(references, hypotheses):
        _add(total, align_counts(characters(ref), characters(hyp)))
    return total


def score(references: Sequence[str], hypotheses: Sequence[str]) -> dict:
    """Return WER and CER with their S/D/I breakdowns."""
    w = corpus_wer(references, hypotheses)
    c = corpus_cer(references, hypotheses)
    return {
        "wer": round(w.rate, 6),
        "cer": round(c.rate, 6),
        "wer_counts": w.as_dict(),
        "cer_counts": c.as_dict(),
        "utterances": len(references),
    }
