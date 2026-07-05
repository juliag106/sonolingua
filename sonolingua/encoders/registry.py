"""A tiny name -> factory registry for acoustic encoders."""

from __future__ import annotations

from sonolingua.exceptions import RegistryError

_REGISTRY: dict = {}


def register(name: str, factory) -> None:
    _REGISTRY[name] = factory


def build(name: str, **kwargs):
    if name not in _REGISTRY:
        raise RegistryError(f"unknown encoder: {name!r}")
    return _REGISTRY[name](**kwargs)
