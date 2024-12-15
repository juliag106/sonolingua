"""Exception hierarchy for SonoLingua."""

from __future__ import annotations


class SonoLinguaError(Exception):
    """Base class for every error raised by the library."""


class ConfigError(SonoLinguaError):
    """A configuration value is missing or invalid."""


class AudioIOError(SonoLinguaError):
    """Audio could not be read or decoded."""


class RegistryError(SonoLinguaError):
    """A component name was requested but never registered."""


class BackendNotAvailable(SonoLinguaError):
    """An optional backend (torch / transformers) is required but not installed."""
