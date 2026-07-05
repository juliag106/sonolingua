"""Base contract shared by every acoustic encoder."""

from __future__ import annotations

import abc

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
