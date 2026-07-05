import numpy as np

from sonolingua.llm.decoding import apply_top_k, sample


def test_top_k_noop_when_large():
    logits = np.array([1.0, 2.0, 3.0])
    assert np.allclose(apply_top_k(logits, 5), logits)


def test_top_k_keeps_highest():
    logits = np.array([0.0, 1.0, 2.0, 3.0])
    masked = apply_top_k(logits, 1)
    assert masked[3] == 3.0
    assert np.isneginf(masked[:3]).all()


def test_sample_within_top_k():
    logits = np.array([10.0, 10.0, -10.0, -10.0])
    rng = np.random.default_rng(0)
    picks = {sample(logits, rng, temperature=1.0, top_k=2) for _ in range(50)}
    assert picks <= {0, 1}


def test_greedy_is_deterministic():
    logits = np.array([0.1, 0.2, 5.0])
    rng = np.random.default_rng(0)
    assert sample(logits, rng, temperature=0.0, top_k=0) == 2
