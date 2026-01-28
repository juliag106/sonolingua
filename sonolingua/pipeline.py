"""The high-level façade most users interact with.

``SonoLingua`` wires the feature front-end, acoustic encoder, text encoder,
bridge and language model into one object exposing the three headline
capabilities: audio-text retrieval, zero-shot scene tagging and caption
generation. Everything defaults to the offline reference backends so a fresh
install works with nothing but NumPy.
"""

from __future__ import annotations

import numpy as np

from sonolingua.bridge.adapter import SoftPromptAdapter
from sonolingua.bridge.projector import LinearProjector
from sonolingua.config import SonoLinguaConfig
from sonolingua.encoders import build as build_encoder
from sonolingua.features import log_mel_spectrogram
from sonolingua.llm.base import LanguageModel
from sonolingua.llm.mock import MockLanguageModel
from sonolingua.tasks.caption import CaptionGenerator
from sonolingua.tasks.retrieval import AudioTextRetriever, RetrievalHit
from sonolingua.tasks.scene import SceneScore, ZeroShotSceneTagger
from sonolingua.text.hashing_encoder import HashingTextEncoder


class SonoLingua:
    def __init__(
        self,
        config: SonoLinguaConfig | None = None,
        language_model: LanguageModel | None = None,
    ) -> None:
        self.config = config or SonoLinguaConfig()
        embed_dim = self.config.encoder.embed_dim
        self.encoder = build_encoder(
            self.config.encoder.name,
            n_mels=self.config.features.n_mels,
            embed_dim=embed_dim,
        )
        self.text_encoder = HashingTextEncoder(embed_dim=embed_dim)
        self.projector = LinearProjector(embed_dim, embed_dim, seed=self.config.seed)
        self.adapter = SoftPromptAdapter(embed_dim, seed=self.config.seed)
        self.language_model = language_model or MockLanguageModel()
        self._scene_tagger = ZeroShotSceneTagger(self.text_encoder)
        self._captioner = CaptionGenerator(self.projector, self.language_model, self.adapter)

    # -- embedding -------------------------------------------------------
    def embed_audio(self, signal: np.ndarray) -> np.ndarray:
        """Waveform → clip embedding."""
        features = log_mel_spectrogram(signal, self.config.features)
        return self.encoder.encode(features)

    def embed_text(self, text: str) -> np.ndarray:
        return self.text_encoder.encode(text)

    # -- tasks -----------------------------------------------------------
    def caption(self, signal: np.ndarray, context: str | None = None) -> str:
        return self._captioner.describe(self.embed_audio(signal), context=context)

    def tag_scene(self, signal: np.ndarray, top_n: int | None = 3) -> list[SceneScore]:
        return self._scene_tagger.tag(self.embed_audio(signal), top_n=top_n)

    def build_retriever(
        self, signals: list[np.ndarray], keys: list[str] | None = None
    ) -> AudioTextRetriever:
        embs = np.stack([self.embed_audio(s) for s in signals], axis=0)
        return AudioTextRetriever(embs, keys)

    def retrieve_by_text(
        self, query: str, retriever: AudioTextRetriever, k: int = 5
    ) -> list[RetrievalHit]:
        return retriever.query(self.embed_text(query), k=k)
