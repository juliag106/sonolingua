"""A hashing bag-of-words text encoder.

Real deployments would swap in a sentence-transformer; this encoder needs no
downloads, is fully deterministic, and lands text in the same ``embed_dim``
space as the acoustic encoder so the two can be compared with cosine similarity.
The feature-hashing trick (signed, à la Weinberger et al. 2009) keeps
collisions unbiased.
"""

from __future__ import annotations

import hashlib

import numpy as np

from sonolingua.text.tokenizer import tokenize
from sonolingua.utils.array import l2_normalize


def _stable_hash(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


class HashingTextEncoder:
    def __init__(self, embed_dim: int = 256) -> None:
        self.embed_dim = embed_dim

    def encode(self, text: str) -> np.ndarray:
        vec = np.zeros(self.embed_dim, dtype=np.float64)
        for token in tokenize(text):
            h = _stable_hash(token)
            index = h % self.embed_dim
            sign = 1.0 if (h >> 63) & 1 else -1.0
            vec[index] += sign
        return l2_normalize(vec)

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embed_dim))
        return np.stack([self.encode(t) for t in texts], axis=0)
