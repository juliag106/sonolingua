"""The log-mel spectrogram entry point used by the encoders."""

from __future__ import annotations

import numpy as np

from sonolingua.config import FeatureConfig
from sonolingua.features.mel import mel_filterbank
from sonolingua.features.stft import power_spectrogram


def log_mel_spectrogram(
    signal: np.ndarray,
    config: FeatureConfig | None = None,
) -> np.ndarray:
    """Compute a ``[n_frames, n_mels]`` log-mel spectrogram.

    A small floor is added before the log so silent frames stay finite.
    """
    config = config or FeatureConfig()
    spec = power_spectrogram(
        signal,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        window=config.window,
    )
    fb = mel_filterbank(
        config.sample_rate,
        config.n_fft,
        config.n_mels,
        config.f_min,
        config.f_max,
    )
    # Project all frames at once: [T, n_freqs] @ [n_freqs, n_mels] -> [T, n_mels].
    mel = spec @ fb.T
    return np.log(mel + 1e-6)
