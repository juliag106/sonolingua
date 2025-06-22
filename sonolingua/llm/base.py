"""The language-model contract the caption task programs against.

Any backend — the offline mock here, or a ``transformers`` model behind the
optional ``llm`` extra — only has to implement :meth:`LanguageModel.generate`.
The acoustic conditioning is passed as ``prefix`` soft-prompt vectors so a real
backend can splice them into its input embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

import numpy as np


@dataclass
class GenerationConfig:
    max_tokens: int = 20
    temperature: float = 1.0
    top_k: int = 0
    seed: int = 0


@runtime_checkable
class LanguageModel(Protocol):
    def generate(
        self,
        prompt: str,
        prefix: Optional[np.ndarray] = None,
        config: Optional[GenerationConfig] = None,
    ) -> str:
        """Generate a continuation of ``prompt`` conditioned on ``prefix``."""
        ...
