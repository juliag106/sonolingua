import numpy as np

from sonolingua.data.audio_io import read_wav, write_wav


def test_wav_roundtrip(tmp_path):
    sr = 16000
    sig = 0.5 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)
    path = tmp_path / "tone.wav"
    write_wav(path, sig, sr)
    loaded, loaded_sr = read_wav(path)
    assert loaded_sr == sr
    assert loaded.shape == sig.shape
    assert np.max(np.abs(loaded - sig)) < 1e-3


def test_clipping(tmp_path):
    path = tmp_path / "loud.wav"
    write_wav(path, np.array([2.0, -2.0, 0.0]), 8000)
    loaded, _ = read_wav(path)
    assert loaded.max() <= 1.0
    assert loaded.min() >= -1.0
