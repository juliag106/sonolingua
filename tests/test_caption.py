import numpy as np

from sonolingua.bridge.adapter import SoftPromptAdapter
from sonolingua.bridge.projector import LinearProjector
from sonolingua.llm.mock import MockLanguageModel
from sonolingua.tasks.caption import CaptionGenerator


def _generator(dim=64):
    return CaptionGenerator(
        LinearProjector(dim, dim),
        MockLanguageModel(),
        SoftPromptAdapter(dim),
    )


def test_describe_returns_text():
    gen = _generator()
    caption = gen.describe(np.random.default_rng(0).standard_normal(64))
    assert isinstance(caption, str) and len(caption) > 0


def test_describe_is_deterministic():
    gen = _generator()
    emb = np.random.default_rng(1).standard_normal(64)
    assert gen.describe(emb) == gen.describe(emb)


def test_describe_batch():
    gen = _generator()
    embs = np.random.default_rng(2).standard_normal((3, 64))
    caps = gen.describe_batch(embs)
    assert len(caps) == 3
