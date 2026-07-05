import numpy as np

from sonolingua import SonoLingua, SonoLinguaConfig


def test_pipeline_caption_smoke():
    model = SonoLingua()
    sig = np.random.default_rng(0).standard_normal(16000)
    caption = model.caption(sig)
    assert isinstance(caption, str) and caption


def test_pipeline_scene_smoke():
    model = SonoLingua()
    sig = np.random.default_rng(1).standard_normal(16000)
    tags = model.tag_scene(sig, top_n=3)
    assert len(tags) == 3


def test_pipeline_retrieval_smoke():
    model = SonoLingua(SonoLinguaConfig())
    signals = [np.random.default_rng(i).standard_normal(8000) for i in range(4)]
    retr = model.build_retriever(signals, keys=["a", "b", "c", "d"])
    hits = model.retrieve_by_text("a dog barking", retr, k=2)
    assert len(hits) == 2


def test_embed_dims_align():
    model = SonoLingua()
    sig = np.random.default_rng(2).standard_normal(8000)
    audio = model.embed_audio(sig)
    text = model.embed_text("hello")
    assert audio.shape == text.shape
