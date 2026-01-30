"""A lightweight, dependency-free reference acoustic encoder.

``ConvEncoder`` is deliberately *not* trained: its weights are drawn from a
seeded RNG so the same audio always maps to the same embedding. It plays the
role of a fast, offline stand-in for a heavy pretrained encoder (PANN, BEATs,
HTSAT, ...) while exposing exactly the same :class:`AcousticEncoder` contract.
Swap in a torch backend later without touching the rest of the pipeline.
"""

from __future__ import annotations

import numpy as np

from sonolingua.encoders.base import AcousticEncoder
from sonolingua.encoders.pooling import attentive_pool
from sonolingua.utils.array import l2_normalize


class ConvEncoder(AcousticEncoder):
    def __init__(
        self,
        n_mels: int = 64,
        embed_dim: int = 256,
        hidden_dim: int = 128,
        kernel_size: int = 5,
        seed: int = 0,
    ) -> None:
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        rng = np.random.default_rng(seed)
        self._embed_dim = embed_dim
        self.kernel_size = kernel_size
        self.w_in = rng.standard_normal((n_mels, hidden_dim)) / np.sqrt(n_mels)
        self.b_in = np.zeros(hidden_dim)
        self.kernel = rng.standard_normal((kernel_size, hidden_dim)) / np.sqrt(kernel_size)
        self.w_out = rng.standard_normal((hidden_dim, embed_dim)) / np.sqrt(hidden_dim)
        self.attention = rng.standard_normal(hidden_dim) / np.sqrt(hidden_dim)
        self._pad = kernel_size // 2

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def _temporal_conv(self, hidden: np.ndarray) -> np.ndarray:
        pad = self._pad
        padded = np.pad(hidden, ((pad, pad), (0, 0)), mode="edge")
        out = np.zeros_like(hidden)
        for i in range(self.kernel_size):
            out += padded[i : i + len(hidden)] * self.kernel[i]
        return np.tanh(out)

    def encode(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2:
            raise ValueError("expected a [n_frames, n_mels] feature matrix")
        hidden = np.tanh(features @ self.w_in + self.b_in)
        hidden = self._temporal_conv(hidden)
        pooled = attentive_pool(hidden, self.attention)
        return l2_normalize(pooled @ self.w_out)
