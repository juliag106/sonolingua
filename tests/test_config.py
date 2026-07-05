from sonolingua.config import EncoderConfig, FeatureConfig, SonoLinguaConfig
from sonolingua.exceptions import ConfigError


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


def test_roundtrip_dict():
    cfg = SonoLinguaConfig(features=FeatureConfig(n_mels=80), seed=3)
    restored = SonoLinguaConfig.from_dict(cfg.to_dict())
    assert restored == cfg


def test_from_dict_rejects_unknown_keys():
    import pytest

    with pytest.raises(ConfigError):
        SonoLinguaConfig.from_dict({"features": {}, "bogus": 1})


def test_presets():
    assert SonoLinguaConfig.preset("speech").features.sample_rate == 16000
    assert SonoLinguaConfig.preset("hifi").encoder.embed_dim == 512


def test_unknown_preset():
    import pytest

    with pytest.raises(ConfigError):
        SonoLinguaConfig.preset("does-not-exist")
