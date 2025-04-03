import numpy as np

from sonolingua.config import FeatureConfig
from sonolingua.features import log_mel_spectrogram
from sonolingua.utils.array import cosine_similarity, l2_normalize, softmax, top_k


def test_logmel_shape_and_finiteness():
    cfg = FeatureConfig(n_mels=40)
    sig = np.random.default_rng(1).standard_normal(16000)
    mel = log_mel_spectrogram(sig, cfg)
    assert mel.shape[1] == 40
    assert np.all(np.isfinite(mel))


def test_l2_normalize_unit_norm():
    x = np.array([[3.0, 4.0]])
    assert np.allclose(np.linalg.norm(l2_normalize(x), axis=1), 1.0)


def test_cosine_identity():
    x = np.eye(3)
    sim = cosine_similarity(x, x)
    assert np.allclose(np.diag(sim), 1.0)


def test_softmax_sums_to_one():
    s = softmax(np.array([1.0, 2.0, 3.0]))
    assert np.isclose(s.sum(), 1.0)


def test_top_k_order():
    idx, vals = top_k(np.array([0.1, 0.9, 0.5, 0.3]), k=2)
    assert list(idx) == [1, 2]
    assert vals[0] >= vals[1]
