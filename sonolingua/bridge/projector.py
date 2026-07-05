"""Linear modality projector.

This is the classic "adapter" that maps a ``[audio_dim]`` acoustic embedding to
a ``[text_dim]`` vector living in the language model's embedding space — the
same idea used by CLAP's projection head and by LLaVA-style connectors, kept to
a single matrix so it is easy to reason about and to fit in closed form.
"""

from __future__ import annotations

import numpy as np

from sonolingua.exceptions import ConfigError
from sonolingua.utils.array import l2_normalize


class LinearProjector:
    def __init__(self, in_dim: int, out_dim: int, seed: int = 0, bias: bool = True) -> None:
        rng = np.random.default_rng(seed)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = rng.standard_normal((in_dim, out_dim)) / np.sqrt(in_dim)
        self.bias = np.zeros(out_dim) if bias else None

    def project(self, x: np.ndarray, normalize: bool = True) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if x.shape[1] != self.in_dim:
            raise ConfigError(f"expected input dim {self.in_dim}, got {x.shape[1]}")
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        if normalize:
            out = l2_normalize(out)
        return out[0] if out.shape[0] == 1 else out

    def fit_closed_form(self, audio: np.ndarray, text: np.ndarray, ridge: float = 1e-3) -> None:
        """Least-squares fit mapping ``audio`` embeddings onto ``text`` targets.

        Handy for calibrating the projector on a handful of paired examples
        without any gradient descent: ``W = (AᵀA + λI)⁻¹ Aᵀ T``.
        """
        audio = np.atleast_2d(np.asarray(audio, dtype=np.float64))
        text = np.atleast_2d(np.asarray(text, dtype=np.float64))
        if audio.shape[0] != text.shape[0]:
            raise ConfigError("audio and text must have the same number of rows")
        gram = audio.T @ audio + ridge * np.eye(self.in_dim)
        self.weight = np.linalg.solve(gram, audio.T @ text)
        self.bias = np.zeros(self.out_dim)
