"""Caption generation: acoustic embedding → bridge → language model.

This is the end-to-end path the framework is built around. The acoustic encoder
produces a clip embedding, the projector moves it into the language model's
space, the soft-prompt adapter expands it into a prefix, and the language model
turns that prefix into a natural-language description.
"""

from __future__ import annotations

import numpy as np

from sonolingua.bridge.adapter import SoftPromptAdapter
from sonolingua.bridge.projector import LinearProjector
from sonolingua.llm.base import GenerationConfig, LanguageModel
from sonolingua.llm.template import caption_prompt


class CaptionGenerator:
    def __init__(
        self,
        projector: LinearProjector,
        language_model: LanguageModel,
        adapter: SoftPromptAdapter | None = None,
    ) -> None:
        self.projector = projector
        self.language_model = language_model
        self.adapter = adapter

    def describe(
        self,
        audio_embedding: np.ndarray,
        context: str | None = None,
        config: GenerationConfig | None = None,
    ) -> str:
        projected = self.projector.project(audio_embedding)
        prefix = self.adapter.expand(projected) if self.adapter is not None else projected
        return self.language_model.generate(caption_prompt(context), prefix=prefix, config=config)

    def describe_batch(self, audio_embeddings: np.ndarray, **kwargs) -> list[str]:
        return [self.describe(e, **kwargs) for e in np.atleast_2d(audio_embeddings)]
