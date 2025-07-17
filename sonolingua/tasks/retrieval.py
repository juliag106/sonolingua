"""Audio-text retrieval over a shared embedding space.

Index a corpus of audio embeddings once, then rank them against a text query
(text→audio) or rank captions against an audio clip (audio→text). Cosine
similarity is used throughout, matching how the encoders normalise their output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sonolingua.utils.array import cosine_similarity, top_k


@dataclass
class RetrievalHit:
    index: int
    score: float
    key: str


class AudioTextRetriever:
    def __init__(self, embeddings: np.ndarray, keys: list[str] | None = None) -> None:
        self.embeddings = np.atleast_2d(np.asarray(embeddings, dtype=np.float64))
        n = self.embeddings.shape[0]
        if keys is None:
            keys = [str(i) for i in range(n)]
        if len(keys) != n:
            raise ValueError("number of keys must match number of embeddings")
        self.keys = keys

    def query(self, embedding: np.ndarray, k: int = 5) -> list[RetrievalHit]:
        """Return the top-``k`` indexed items for a single query embedding."""
        sims = cosine_similarity(embedding, self.embeddings)[0]
        idx, vals = top_k(sims, k)
        return [RetrievalHit(int(i), float(v), self.keys[int(i)]) for i, v in zip(idx, vals)]

    def query_matrix(self, embeddings: np.ndarray, k: int = 5) -> list[list[RetrievalHit]]:
        """Vectorised query for a batch of embeddings."""
        return [self.query(e, k) for e in np.atleast_2d(embeddings)]
