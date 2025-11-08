"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from sonolingua import SonoLingua
from sonolingua.config import SonoLinguaConfig


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture()
def sine_wave() -> np.ndarray:
    sr = 16000
    t = np.arange(sr) / sr
    return 0.3 * np.sin(2 * np.pi * 440 * t)


@pytest.fixture()
def model() -> SonoLingua:
    return SonoLingua(SonoLinguaConfig(seed=0))
