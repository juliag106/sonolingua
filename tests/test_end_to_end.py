"""End-to-end: waveform in, caption + scene tags out, all reproducible."""

import numpy as np

from sonolingua import SonoLingua


def test_full_pipeline_reproducible():
    sig = np.random.default_rng(5).standard_normal(16000)
    a = SonoLingua().caption(sig)
    b = SonoLingua().caption(sig)
    assert a == b


def test_scene_and_caption_together(model, sine_wave):
    caption = model.caption(sine_wave)
    tags = model.tag_scene(sine_wave, top_n=1)
    assert caption
    assert len(tags) == 1
    assert 0.0 <= tags[0].probability <= 1.0


def test_retrieval_finds_self(model):
    signals = [np.random.default_rng(i).standard_normal(8000) for i in range(6)]
    retr = model.build_retriever(signals)
    # querying with an indexed audio embedding should rank itself first
    query_emb = model.embed_audio(signals[2])
    hits = retr.query(query_emb, k=1)
    assert hits[0].index == 2
