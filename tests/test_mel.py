import numpy as np

from sonolingua.features.mel import hz_to_mel, mel_filterbank, mel_to_hz


def test_mel_hz_roundtrip():
    hz = np.array([100.0, 440.0, 1000.0, 8000.0])
    assert np.allclose(mel_to_hz(hz_to_mel(hz)), hz)


def test_filterbank_shape():
    fb = mel_filterbank(sample_rate=16000, n_fft=512, n_mels=40)
    assert fb.shape == (40, 512 // 2 + 1)


def test_filters_are_nonnegative():
    fb = mel_filterbank(16000, 400, 64)
    assert np.all(fb >= 0.0)


def test_filters_have_mass():
    fb = mel_filterbank(16000, 400, 64)
    # every filter should touch at least one frequency bin
    assert np.all(fb.sum(axis=1) > 0)
