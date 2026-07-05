import numpy as np

from sonolingua.text.hashing_encoder import HashingTextEncoder


def test_shape_and_norm():
    enc = HashingTextEncoder(embed_dim=128)
    v = enc.encode("a dog barking in the distance")
    assert v.shape == (128,)
    assert np.isclose(np.linalg.norm(v), 1.0)


def test_deterministic():
    enc = HashingTextEncoder(embed_dim=64)
    assert np.allclose(enc.encode("rain on a tin roof"), enc.encode("rain on a tin roof"))


def test_different_texts_differ():
    enc = HashingTextEncoder(embed_dim=256)
    a = enc.encode("a cat meowing")
    b = enc.encode("an engine revving loudly")
    assert not np.allclose(a, b)


def test_empty_batch():
    enc = HashingTextEncoder(embed_dim=32)
    assert enc.encode_batch([]).shape == (0, 32)
