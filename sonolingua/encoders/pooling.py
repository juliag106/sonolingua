"""Temporal pooling strategies used by acoustic encoders."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from sonolingua.utils.array import softmax


def _reduce(frames: np.ndarray, fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Apply a reduction ``fn`` over the time axis of a ``[T, D]`` array."""
    return fn(np.asarray(frames, dtype=np.float64))


def mean_pool(frames: np.ndarray) -> np.ndarray:
    """Average over the time axis: ``[T, D] -> [D]``."""
    return _reduce(frames, lambda f: f.mean(axis=0))


def max_pool(frames: np.ndarray) -> np.ndarray:
    """Max over the time axis: ``[T, D] -> [D]``."""
    return _reduce(frames, lambda f: f.max(axis=0))


def attentive_pool(frames: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Softmax-weighted pooling with a learned/query vector.

    ``query`` is dotted with every frame to produce attention weights which are
    then used to take a weighted average.
    """
    frames = np.asarray(frames, dtype=np.float64)
    scores = frames @ np.asarray(query, dtype=np.float64)
    weights = softmax(scores)
    return (weights[:, None] * frames).sum(axis=0)


def stats_pool(frames: np.ndarray) -> np.ndarray:
    """Concatenate the temporal mean and standard deviation."""
    frames = np.asarray(frames, dtype=np.float64)
    return np.concatenate([frames.mean(axis=0), frames.std(axis=0)])
