import numpy as np

from sonolingua.tasks.scene import ZeroShotSceneTagger
from sonolingua.text.hashing_encoder import HashingTextEncoder


def test_tag_probabilities_sum_to_one():
    tagger = ZeroShotSceneTagger(HashingTextEncoder(embed_dim=128))
    scores = tagger.tag(np.random.default_rng(0).standard_normal(128))
    total = sum(s.probability for s in scores)
    assert abs(total - 1.0) < 1e-6


def test_top_n_limit():
    tagger = ZeroShotSceneTagger(HashingTextEncoder(embed_dim=64))
    scores = tagger.tag(np.random.default_rng(1).standard_normal(64), top_n=2)
    assert len(scores) == 2


def test_custom_labels():
    tagger = ZeroShotSceneTagger(
        HashingTextEncoder(embed_dim=64), labels=["rain", "traffic", "birdsong"]
    )
    scores = tagger.tag(np.random.default_rng(2).standard_normal(64))
    assert {s.label for s in scores} == {"rain", "traffic", "birdsong"}
