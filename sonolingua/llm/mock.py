"""A deterministic, offline mock language model.

It does not learn anything — it stitches together a caption from a small
vocabulary, seeded by the acoustic ``prefix`` so that different audio yields
different (but reproducible) descriptions. That is enough to exercise the whole
encoder → bridge → LLM → caption path in tests and examples without downloading
a multi-gigabyte checkpoint.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from sonolingua.llm.base import GenerationConfig

_SUBJECTS = ["a dog", "an engine", "rain", "a crowd", "birds", "water", "a machine", "music"]
_ACTIONS = ["barking", "humming", "falling", "murmuring", "chirping", "flowing", "rattling", "playing"]
_PLACES = ["nearby", "in the distance", "indoors", "outside", "on a street", "in a room"]


class MockLanguageModel:
    def __init__(self, vocab_bias: int = 0) -> None:
        self.vocab_bias = vocab_bias

    def _seed_from_prefix(self, prefix: Optional[np.ndarray], config: GenerationConfig) -> int:
        if prefix is None:
            return config.seed
        # Fold the prefix into a stable integer seed.
        digest = int(abs(np.sum(prefix) * 1e6)) + self.vocab_bias
        return (digest + config.seed) % (2**32)

    def generate(
        self,
        prompt: str,
        prefix: Optional[np.ndarray] = None,
        config: Optional[GenerationConfig] = None,
    ) -> str:
        config = config or GenerationConfig()
        rng = np.random.default_rng(self._seed_from_prefix(prefix, config))
        subject = _SUBJECTS[rng.integers(len(_SUBJECTS))]
        action = _ACTIONS[rng.integers(len(_ACTIONS))]
        place = _PLACES[rng.integers(len(_PLACES))]
        return f"{subject} {action} {place}"
