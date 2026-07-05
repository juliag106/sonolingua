"""Short-time Fourier transform on mono 1-D signals.

Everything is plain NumPy so the front-end stays dependency-light and runs the
same on any machine.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from sonolingua.features.windows import get_window

PadMode = Literal["reflect", "constant", "edge", "wrap"]


def frame_signal(
    signal: np.ndarray,
    frame_length: int,
    hop_length: int,
    *,
    center: bool = True,
    pad_mode: PadMode = "reflect",
) -> np.ndarray:
    """Slice ``signal`` into overlapping frames ``[n_frames, frame_length]``."""
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError("expected a mono 1-D signal")
    if center:
        pad = frame_length // 2
        signal = np.pad(signal, pad, mode=pad_mode)
    if len(signal) < frame_length:
        signal = np.pad(signal, (0, frame_length - len(signal)))
    # Zero-pad a trailing partial frame so the final samples are not dropped.
    remainder = (len(signal) - frame_length) % hop_length
    if remainder:
        signal = np.pad(signal, (0, hop_length - remainder))
    n_frames = 1 + (len(signal) - frame_length) // hop_length
    indices = np.arange(frame_length)[None, :] + hop_length * np.arange(n_frames)[:, None]
    return signal[indices]


def stft(
    signal: np.ndarray,
    n_fft: int,
    hop_length: int,
    win_length: int | None = None,
    window: str = "hann",
    center: bool = True,
) -> np.ndarray:
    """Return the complex STFT ``[n_frames, n_fft // 2 + 1]``."""
    win_length = win_length or n_fft
    if win_length > n_fft:
        raise ValueError("win_length must be <= n_fft")
    frames = frame_signal(signal, win_length, hop_length, center=center)
    frames = frames * get_window(window, win_length)
    if win_length < n_fft:
        pad = n_fft - win_length
        left = pad // 2
        frames = np.pad(frames, ((0, 0), (left, pad - left)))
    return np.fft.rfft(frames, n=n_fft, axis=1)


def magnitude_spectrogram(signal: np.ndarray, n_fft: int, hop_length: int, **kwargs) -> np.ndarray:
    return np.abs(stft(signal, n_fft, hop_length, **kwargs))


def power_spectrogram(signal: np.ndarray, n_fft: int, hop_length: int, **kwargs) -> np.ndarray:
    return np.abs(stft(signal, n_fft, hop_length, **kwargs)) ** 2
