"""Array helpers built on NumPy. Fleshed out alongside the encoders."""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def l2_normalize(x: Array, axis: int = -1, eps: float = 1e-8) -> Array:
    """L2-normalise ``x`` along ``axis`` with a small epsilon for stability."""
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)
