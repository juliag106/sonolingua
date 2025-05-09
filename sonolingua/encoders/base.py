"""Base contract shared by every acoustic encoder."""

from __future__ import annotations

import abc
from collections.abc import Sequence

import numpy as np


class AcousticEncoder(abc.ABC):
    """Maps a ``[n_frames, n_features]`` array to a clip-level embedding."""

    @property
    @abc.abstractmethod
    def embed_dim(self) -> int:
        """Dimensionality of the produced embedding."""

    @abc.abstractmethod
    def encode(self, features: np.ndarray) -> np.ndarray:
        """Return a ``[embed_dim]`` embedding for a single clip."""

    def encode_batch(self, batch: Sequence[np.ndarray]) -> np.ndarray:
        """Encode a list of clips into a ``[n_clips, embed_dim]`` matrix."""
        if len(batch) == 0:
            return np.zeros((0, self.embed_dim))
        return np.stack([self.encode(f) for f in batch], axis=0)

    def __call__(self, features: np.ndarray) -> np.ndarray:
        return self.encode(features)
