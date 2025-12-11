import numpy as np

from sonolingua.utils.seeding import seed_everything


def test_returns_seed():
    assert seed_everything(42) == 42


def test_numpy_reproducible():
    seed_everything(7)
    a = np.random.rand(5)
    seed_everything(7)
    b = np.random.rand(5)
    assert np.allclose(a, b)


def test_different_seeds_differ():
    seed_everything(1)
    a = np.random.rand(5)
    seed_everything(2)
    b = np.random.rand(5)
    assert not np.allclose(a, b)
