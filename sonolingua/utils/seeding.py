"""Reproducible seeding across ``random``, NumPy and (optionally) torch."""

from __future__ import annotations

import random

import numpy as np


def seed_everything(seed: int = 0) -> int:
    """Seed the standard RNGs and return the seed.

    ``torch`` is seeded too when it happens to be importable, but it is never a
    hard dependency — the pure-NumPy core stays reproducible on its own.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:  # pragma: no cover - exercised only when torch is installed
        import torch

        torch.manual_seed(seed)
    except ModuleNotFoundError:
        pass
    return seed
