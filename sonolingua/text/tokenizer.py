"""A minimal, deterministic word tokenizer.

Nothing fancy — lowercase, split on non-alphanumerics, drop empties. It is good
enough for the bag-of-features text encoder and keeps the core dependency-free.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Split ``text`` into lowercase alphanumeric tokens."""
    return _TOKEN_RE.findall(text.lower())


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    """Return the list of ``n``-grams over ``tokens``."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
