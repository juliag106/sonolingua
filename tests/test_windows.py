import numpy as np

from sonolingua.features.windows import get_window, hamming, hann, rectangular


def test_hann_endpoints_periodic():
    w = hann(16)
    assert w.shape == (16,)
    assert w[0] == 0.0
    assert np.all(w >= 0)


def test_hamming_range():
    w = hamming(32)
    assert w.min() >= 0.0
    assert w.max() <= 1.0


def test_rectangular_is_ones():
    assert np.all(rectangular(8) == 1.0)


def test_get_window_dispatch():
    assert np.allclose(get_window("hann", 10), hann(10))
    assert np.allclose(get_window("rect", 10), rectangular(10))


def test_length_one():
    assert hann(1).shape == (1,)


def test_unknown_window_raises():
    try:
        get_window("triangle", 8)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
