"""Sampling helpers shared by language-model backends."""

from __future__ import annotations

import numpy as np

from sonolingua.utils.array import softmax


def apply_top_k(logits: np.ndarray, k: int) -> np.ndarray:
    """Mask all but the ``k`` highest logits to ``-inf``."""
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    kth = np.partition(logits, -k)[-k]
    return np.where(logits >= kth, logits, -np.inf)


def sample(logits: np.ndarray, rng: np.random.Generator, temperature: float, top_k: int) -> int:
    """Sample a token index from ``logits``."""
    if temperature <= 0:
        return int(np.argmax(logits))
    logits = apply_top_k(logits, top_k)
    probs = softmax(logits, temperature=temperature)
    return int(rng.choice(len(probs), p=probs))
