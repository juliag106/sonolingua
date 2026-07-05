"""Ranking metrics for audio-text retrieval.

Each function takes a list of ranked candidate ids and the ground-truth
relevant id(s) for every query, and returns a corpus-level average.
"""

from __future__ import annotations

from collections.abc import Sequence


def _as_set(relevant) -> set:
    return {relevant} if isinstance(relevant, (str, int)) else set(relevant)


def recall_at_k(rankings: Sequence[Sequence], relevants: Sequence, k: int) -> float:
    """Fraction of queries whose top-``k`` contains a relevant item."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if not rankings:
        return 0.0
    hits = 0
    for ranked, relevant in zip(rankings, relevants):
        rel = _as_set(relevant)
        # Slicing already clamps k to the ranking length, so k > n is harmless.
        if any(item in rel for item in list(ranked)[:k]):
            hits += 1
    return hits / len(rankings)


def mean_reciprocal_rank(rankings: Sequence[Sequence], relevants: Sequence) -> float:
    """Average of ``1 / rank`` of the first relevant item."""
    if not rankings:
        return 0.0
    total = 0.0
    for ranked, relevant in zip(rankings, relevants):
        rel = _as_set(relevant)
        for pos, item in enumerate(ranked, start=1):
            if item in rel:
                total += 1.0 / pos
                break
    return total / len(rankings)


def mean_average_precision(rankings: Sequence[Sequence], relevants: Sequence) -> float:
    """Mean average precision across queries."""
    if not rankings:
        return 0.0
    total = 0.0
    for ranked, relevant in zip(rankings, relevants):
        rel = _as_set(relevant)
        if not rel:
            continue
        hit, score = 0, 0.0
        for pos, item in enumerate(ranked, start=1):
            if item in rel:
                hit += 1
                score += hit / pos
        total += score / len(rel)
    return total / len(rankings)
