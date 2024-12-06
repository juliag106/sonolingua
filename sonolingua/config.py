"""Configuration dataclasses for SonoLingua components.

The config objects are intentionally plain dataclasses so they can be built in
code, serialised to dicts, or (later) loaded from YAML without pulling in a
heavy config framework.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FeatureConfig:
    """Parameters for the log-mel front-end."""

    sample_rate: int = 16000
    n_fft: int = 400
    hop_length: int = 160
    win_length: int = 400
    n_mels: int = 64
    f_min: float = 0.0
    f_max: float | None = None
    window: str = "hann"


@dataclass
class EncoderConfig:
    """Which acoustic encoder to build and its embedding width."""

    name: str = "conv"
    embed_dim: int = 256
    # TODO: expose per-encoder kwargs once more backends land.


@dataclass
class SonoLinguaConfig:
    """Top-level configuration bundle."""

    features: FeatureConfig = field(default_factory=FeatureConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    seed: int = 0
