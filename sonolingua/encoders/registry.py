"""A tiny name -> factory registry for acoustic encoders."""

from __future__ import annotations

from collections.abc import Callable

from sonolingua.encoders.base import AcousticEncoder
from sonolingua.exceptions import RegistryError

_REGISTRY: dict[str, Callable[..., AcousticEncoder]] = {}


def register(name: str, factory: Callable[..., AcousticEncoder]) -> None:
    """Register an encoder factory under ``name``."""
    _REGISTRY[name] = factory


def build(name: str, **kwargs) -> AcousticEncoder:
    """Instantiate a registered encoder."""
    if name not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY)) or "<none>"
        raise RegistryError(f"unknown encoder {name!r}; registered: {known}")
    return _REGISTRY[name](**kwargs)


def available() -> list[str]:
    """Names of all registered encoders."""
    return sorted(_REGISTRY)
