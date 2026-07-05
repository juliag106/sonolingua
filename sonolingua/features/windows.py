"""Analysis windows.

Only Hann is wired up for now; more windows follow once the STFT lands.
"""

from __future__ import annotations

import numpy as np


def hann(length: int) -> np.ndarray:
    if length < 1:
        raise ValueError("window length must be >= 1")
    n = np.arange(length)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / length)
