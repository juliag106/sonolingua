import numpy as np

from sonolingua.features.stft import frame_signal, power_spectrogram, stft


def test_frame_shape():
    sig = np.arange(1000, dtype=float)
    frames = frame_signal(sig, frame_length=100, hop_length=50, center=False)
    assert frames.shape[1] == 100
    assert frames.shape[0] == 1 + (1000 - 100) // 50


def test_stft_bins():
    sig = np.random.default_rng(0).standard_normal(2048)
    spec = stft(sig, n_fft=256, hop_length=128)
    assert spec.shape[1] == 256 // 2 + 1
    assert np.iscomplexobj(spec)


def test_stft_detects_tone():
    sr, n_fft = 16000, 512
    t = np.arange(sr) / sr
    freq = 1000.0
    sig = np.sin(2 * np.pi * freq * t)
    power = power_spectrogram(sig, n_fft=n_fft, hop_length=256)
    avg = power.mean(axis=0)
    peak_bin = int(np.argmax(avg))
    peak_freq = peak_bin * sr / n_fft
    assert abs(peak_freq - freq) < sr / n_fft * 2


def test_short_signal_is_padded():
    spec = stft(np.ones(10), n_fft=64, hop_length=32)
    assert spec.shape[0] >= 1
