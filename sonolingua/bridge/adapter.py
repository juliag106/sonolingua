"""Soft-prompt adapter.

Turns a projected acoustic embedding into a short sequence of "audio tokens"
that are prepended to the language model prompt — the prefix-tuning / soft-prompt
recipe. Each virtual token is a slice of the projected vector passed through a
learned (here: seeded) basis so the LM sees ``n_tokens`` distinct vectors rather
than one repeated embedding.
"""

from __future__ import annotations

import numpy as np


class SoftPromptAdapter:
    def __init__(self, embed_dim: int, n_tokens: int = 4, seed: int = 0) -> None:
        if n_tokens < 1:
            raise ValueError("n_tokens must be >= 1")
        rng = np.random.default_rng(seed)
        self.embed_dim = embed_dim
        self.n_tokens = n_tokens
        # One projection basis per virtual token.
        self.basis = rng.standard_normal((n_tokens, embed_dim, embed_dim)) / np.sqrt(embed_dim)

    def expand(self, embedding: np.ndarray) -> np.ndarray:
        """Return ``[n_tokens, embed_dim]`` soft-prompt vectors."""
        embedding = np.asarray(embedding, dtype=np.float64)
        if embedding.shape != (self.embed_dim,):
            raise ValueError(f"expected a [{self.embed_dim}] embedding")
        return np.stack([basis @ embedding for basis in self.basis], axis=0)
