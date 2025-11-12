from sonolingua.config import EncoderConfig, FeatureConfig, SonoLinguaConfig


def test_defaults():
    cfg = SonoLinguaConfig()
    assert cfg.features.sample_rate == 16000
    assert cfg.encoder.name == "conv"
    assert cfg.seed == 0


def test_override_feature_config():
    cfg = SonoLinguaConfig(features=FeatureConfig(n_mels=128))
    assert cfg.features.n_mels == 128


def test_encoder_config_independent():
    a = EncoderConfig()
    b = EncoderConfig(embed_dim=512)
    assert a.embed_dim != b.embed_dim


def test_nested_defaults_are_not_shared():
    a = SonoLinguaConfig()
    b = SonoLinguaConfig()
    a.features.n_mels = 999
    assert b.features.n_mels != 999
