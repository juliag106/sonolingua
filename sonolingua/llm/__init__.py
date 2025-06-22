"""Language-model side: a small protocol plus an offline mock backend."""

from sonolingua.llm.base import GenerationConfig, LanguageModel
from sonolingua.llm.mock import MockLanguageModel

__all__ = ["LanguageModel", "GenerationConfig", "MockLanguageModel"]
