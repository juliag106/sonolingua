import numpy as np
import pytest

from sonolingua.bridge.adapter import SoftPromptAdapter


def test_expand_shape():
    adapter = SoftPromptAdapter(embed_dim=16, n_tokens=4)
    out = adapter.expand(np.ones(16))
    assert out.shape == (4, 16)


def test_deterministic():
    a = SoftPromptAdapter(embed_dim=8, seed=3)
    b = SoftPromptAdapter(embed_dim=8, seed=3)
    x = np.arange(8, dtype=float)
    assert np.allclose(a.expand(x), b.expand(x))


def test_rejects_wrong_dim():
    adapter = SoftPromptAdapter(embed_dim=8)
    with pytest.raises(ValueError):
        adapter.expand(np.ones(7))


def test_zero_tokens_rejected():
    with pytest.raises(ValueError):
        SoftPromptAdapter(embed_dim=8, n_tokens=0)
