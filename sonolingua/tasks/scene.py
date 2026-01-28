"""Zero-shot acoustic scene tagging via prompt ensembling.

Each candidate label is expanded into several natural-language prompts, encoded
with the text encoder, and averaged into a prototype. The audio embedding is
then scored against every prototype and turned into a probability with softmax.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sonolingua.data.labels import DEFAULT_SCENES, label_prompts
from sonolingua.text.hashing_encoder import HashingTextEncoder
from sonolingua.utils.array import cosine_similarity, l2_normalize, softmax


@dataclass
class SceneScore:
    label: str
    probability: float


class ZeroShotSceneTagger:
    def __init__(
        self,
        text_encoder: HashingTextEncoder,
        labels: list[str] | None = None,
        temperature: float = 0.5,
    ) -> None:
        self.text_encoder = text_encoder
        self.labels = labels or list(DEFAULT_SCENES)
        self.temperature = temperature
        self._prototypes = self._build_prototypes()

    def _build_prototypes(self) -> np.ndarray:
        protos = []
        for label in self.labels:
            prompt_embs = self.text_encoder.encode_batch(label_prompts(label))
            protos.append(l2_normalize(prompt_embs.mean(axis=0)))
        return np.stack(protos, axis=0)

    def tag(self, audio_embedding: np.ndarray, top_n: int | None = None) -> list[SceneScore]:
        sims = cosine_similarity(audio_embedding, self._prototypes)[0]
        probs = softmax(sims, temperature=self.temperature)
        order = np.argsort(-probs)
        if top_n is not None:
            order = order[:top_n]
        return [SceneScore(self.labels[i], float(probs[i])) for i in order]
