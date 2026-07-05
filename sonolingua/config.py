"""Configuration dataclasses for SonoLingua components.

The config objects are intentionally plain dataclasses so they can be built in
code, serialised to dicts, or loaded from YAML without pulling in a heavy config
framework. Named presets cover the common sample-rate / resolution trade-offs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Union

from sonolingua.exceptions import BackendNotAvailable, ConfigError

PathLike = Union[str, Path]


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SonoLinguaConfig:
        unknown = set(raw) - {"features", "encoder", "seed"}
        if unknown:
            raise ConfigError(f"unknown config keys: {sorted(unknown)}")
        return cls(
            features=FeatureConfig(**raw.get("features", {})),
            encoder=EncoderConfig(**raw.get("encoder", {})),
            seed=int(raw.get("seed", 0)),
        )

    @classmethod
    def from_yaml(cls, path: PathLike) -> SonoLinguaConfig:
        try:
            import yaml
        except ModuleNotFoundError as exc:  # pragma: no cover - depends on extra
            raise BackendNotAvailable(
                "PyYAML is required for from_yaml; install sonolingua[yaml]"
            ) from exc
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})

    @classmethod
    def preset(cls, name: str) -> SonoLinguaConfig:
        """Return a named configuration preset."""
        if name not in _PRESETS:
            known = ", ".join(sorted(_PRESETS))
            raise ConfigError(f"unknown preset {name!r}; available: {known}")
        return _PRESETS[name]()


def _preset_speech() -> SonoLinguaConfig:
    return SonoLinguaConfig(features=FeatureConfig(sample_rate=16000, n_mels=64))


def _preset_hifi() -> SonoLinguaConfig:
    return SonoLinguaConfig(
        features=FeatureConfig(sample_rate=32000, n_fft=1024, hop_length=320, n_mels=128),
        encoder=EncoderConfig(embed_dim=512),
    )


_PRESETS = {
    "speech": _preset_speech,
    "hifi": _preset_hifi,
}
