"""Analysis windows used by the STFT front-end.

Periodic (DFT-even) windows are the default because that is what you want for
spectral analysis; pass ``periodic=False`` for the symmetric variant.
"""

from __future__ import annotations

import numpy as np


def _cosine_window(length: int, a0: float, a1: float, periodic: bool) -> np.ndarray:
    if length < 1:
        raise ValueError("window length must be >= 1")
    if length == 1:
        return np.ones(1)
    denom = length if periodic else length - 1
    n = np.arange(length)
    return a0 - a1 * np.cos(2.0 * np.pi * n / denom)


def hann(length: int, periodic: bool = True) -> np.ndarray:
    """Hann window."""
    return _cosine_window(length, 0.5, 0.5, periodic)


def hamming(length: int, periodic: bool = True) -> np.ndarray:
    """Hamming window."""
    return _cosine_window(length, 0.54, 0.46, periodic)


def rectangular(length: int) -> np.ndarray:
    """Boxcar / rectangular window."""
    if length < 1:
        raise ValueError("window length must be >= 1")
    return np.ones(length)


_WINDOWS = {
    "hann": lambda n, periodic: hann(n, periodic),
    "hamming": lambda n, periodic: hamming(n, periodic),
}


def get_window(name: str, length: int, periodic: bool = True) -> np.ndarray:
    """Look up a window by name."""
    key = name.lower()
    if key in {"rect", "rectangular", "boxcar", "none"}:
        return rectangular(length)
    try:
        factory = _WINDOWS[key]
    except KeyError as exc:
        raise ValueError(f"unknown window: {name!r}") from exc
    return factory(length, periodic)
