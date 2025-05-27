import numpy as np
import pytest

from sonolingua.encoders import available, build
from sonolingua.encoders.base import AcousticEncoder
from sonolingua.exceptions import RegistryError


def test_conv_registered():
    assert "conv" in available()


def test_build_returns_encoder():
    enc = build("conv", embed_dim=64)
    assert isinstance(enc, AcousticEncoder)
    assert enc.embed_dim == 64
    feats = np.random.default_rng(0).standard_normal((12, 64))
    assert enc.encode(feats).shape == (64,)


def test_unknown_encoder_raises():
    with pytest.raises(RegistryError):
        build("does-not-exist")
