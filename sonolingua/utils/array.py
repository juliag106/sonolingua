"""Array helpers built on NumPy."""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def l2_normalize(x: Array, axis: int = -1, eps: float = 1e-8) -> Array:
    """L2-normalise ``x`` along ``axis`` with a small epsilon for stability."""
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


def cosine_similarity(a: Array, b: Array, eps: float = 1e-8) -> Array:
    """Cosine similarity between rows of ``a`` and rows of ``b``.

    Accepts 1-D or 2-D inputs and always returns a 2-D ``[n_a, n_b]`` matrix.
    Zero-norm rows are guarded so they yield 0 similarity instead of ``nan``.
    """
    a = np.atleast_2d(np.asarray(a, dtype=np.float64))
    b = np.atleast_2d(np.asarray(b, dtype=np.float64))
    a_n = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), eps)
    b_n = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), eps)
    return a_n @ b_n.T


def softmax(x: Array, axis: int = -1, temperature: float = 1.0) -> Array:
    """Numerically stable softmax with an optional temperature."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    x = np.asarray(x, dtype=np.float64) / temperature
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def top_k(scores: Array, k: int) -> tuple[Array, Array]:
    """Return ``(indices, values)`` of the ``k`` largest scores, best first."""
    scores = np.asarray(scores)
    k = min(k, scores.shape[-1])
    idx = np.argpartition(-scores, k - 1, axis=-1)[..., :k]
    order = np.argsort(-np.take_along_axis(scores, idx, axis=-1), axis=-1)
    idx = np.take_along_axis(idx, order, axis=-1)
    return idx, np.take_along_axis(scores, idx, axis=-1)
