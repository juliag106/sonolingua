import numpy as np

from sonolingua.encoders.pooling import attentive_pool, max_pool, mean_pool, stats_pool


def test_mean_pool():
    frames = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert np.allclose(mean_pool(frames), [2.0, 3.0])


def test_max_pool():
    frames = np.array([[1.0, 5.0], [3.0, 4.0]])
    assert np.allclose(max_pool(frames), [3.0, 5.0])


def test_stats_pool_doubles_dim():
    frames = np.random.default_rng(0).standard_normal((10, 8))
    assert stats_pool(frames).shape == (16,)


def test_attentive_pool_shape():
    frames = np.random.default_rng(0).standard_normal((5, 4))
    out = attentive_pool(frames, query=np.ones(4))
    assert out.shape == (4,)
