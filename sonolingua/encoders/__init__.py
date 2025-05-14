"""Acoustic encoders: turn feature frames into a fixed-size clip embedding."""

from sonolingua.encoders.base import AcousticEncoder
from sonolingua.encoders.conv import ConvEncoder
from sonolingua.encoders.registry import available, build, register

# Register the built-in reference encoder.
register("conv", ConvEncoder)

__all__ = [
    "AcousticEncoder",
    "ConvEncoder",
    "build",
    "register",
    "available",
]
