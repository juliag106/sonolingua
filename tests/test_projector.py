import numpy as np

from sonolingua.bridge.projector import LinearProjector
from sonolingua.exceptions import ConfigError


def test_projection_shape():
    proj = LinearProjector(in_dim=128, out_dim=64)
    out = proj.project(np.random.default_rng(0).standard_normal(128))
    assert out.shape == (64,)
    assert np.isclose(np.linalg.norm(out), 1.0)


def test_batch_projection():
    proj = LinearProjector(in_dim=32, out_dim=16)
    out = proj.project(np.random.default_rng(0).standard_normal((5, 32)))
    assert out.shape == (5, 16)


def test_dim_mismatch_raises():
    proj = LinearProjector(in_dim=10, out_dim=4)
    try:
        proj.project(np.zeros(9))
    except ConfigError:
        return
    raise AssertionError("expected ConfigError")


def test_closed_form_fit_reduces_error():
    rng = np.random.default_rng(3)
    audio = rng.standard_normal((40, 16))
    true_w = rng.standard_normal((16, 8))
    text = audio @ true_w
    proj = LinearProjector(in_dim=16, out_dim=8)
    before = np.linalg.norm(proj.project(audio, normalize=False) - text)
    proj.fit_closed_form(audio, text)
    after = np.linalg.norm(proj.project(audio, normalize=False) - text)
    assert after < before
