import numpy as np

from sonolingua.llm import GenerationConfig, LanguageModel, MockLanguageModel
from sonolingua.llm.decoding import apply_top_k, sample
from sonolingua.llm.template import caption_prompt, classification_prompt


def test_mock_satisfies_protocol():
    assert isinstance(MockLanguageModel(), LanguageModel)


def test_mock_is_deterministic_per_prefix():
    lm = MockLanguageModel()
    prefix = np.ones(8)
    a = lm.generate("x", prefix=prefix)
    b = lm.generate("x", prefix=prefix)
    assert a == b


def test_mock_varies_with_prefix():
    lm = MockLanguageModel()
    a = lm.generate("x", prefix=np.ones(8))
    b = lm.generate("x", prefix=np.full(8, 5.0))
    assert a != b


def test_caption_prompt_context():
    assert caption_prompt("hi").endswith("one sentence:")


def test_classification_prompt_lists_labels():
    p = classification_prompt(["rain", "traffic"])
    assert "rain" in p and "traffic" in p


def test_top_k_masks():
    logits = np.array([1.0, 2.0, 3.0, 4.0])
    masked = apply_top_k(logits, 2)
    assert np.isneginf(masked[0]) and np.isneginf(masked[1])


def test_greedy_sample_picks_argmax():
    logits = np.array([0.1, 5.0, 0.2])
    idx = sample(logits, np.random.default_rng(0), temperature=0.0, top_k=0)
    assert idx == 1


def test_generation_config_defaults():
    cfg = GenerationConfig()
    assert cfg.max_tokens > 0
