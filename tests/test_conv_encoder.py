import numpy as np

from sonolingua.encoders.conv import ConvEncoder


def test_embedding_shape():
    enc = ConvEncoder(n_mels=64, embed_dim=128)
    feats = np.random.default_rng(0).standard_normal((50, 64))
    emb = enc.encode(feats)
    assert emb.shape == (128,)


def test_embedding_is_unit_norm():
    enc = ConvEncoder(embed_dim=32)
    feats = np.random.default_rng(1).standard_normal((20, 64))
    emb = enc.encode(feats)
    assert np.isclose(np.linalg.norm(emb), 1.0)


def test_deterministic():
    feats = np.random.default_rng(2).standard_normal((30, 64))
    a = ConvEncoder(seed=7).encode(feats)
    b = ConvEncoder(seed=7).encode(feats)
    assert np.allclose(a, b)


def test_batch_encoding():
    enc = ConvEncoder(embed_dim=16)
    clips = [np.random.default_rng(i).standard_normal((10, 64)) for i in range(3)]
    out = enc.encode_batch(clips)
    assert out.shape == (3, 16)


def test_rejects_1d_input():
    enc = ConvEncoder()
    try:
        enc.encode(np.zeros(64))
    except ValueError:
        return
    raise AssertionError("expected ValueError for 1-D input")
