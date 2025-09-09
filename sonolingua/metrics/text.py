"""Low-level n-gram bookkeeping shared by the caption metrics."""

from __future__ import annotations

from collections import Counter

from sonolingua.text.tokenizer import ngrams, tokenize


def ngram_counts(text: str, n: int) -> Counter:
    """Counter of ``n``-grams in ``text``."""
    return Counter(ngrams(tokenize(text), n))


def clipped_overlap(candidate: Counter, reference: Counter) -> int:
    """Sum of per-n-gram counts in ``candidate`` clipped by ``reference``."""
    return sum(min(c, reference.get(gram, 0)) for gram, c in candidate.items())
