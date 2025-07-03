"""Minimal PCM WAV reader/writer built on the stdlib ``wave`` module.

Only 16-bit PCM is supported, which covers the vast majority of speech/audio
corpora and keeps us free of a ``soundfile`` / ``libsndfile`` dependency for the
offline core. Signals are returned as float64 in ``[-1, 1]`` and mixed to mono.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Union

import numpy as np

from sonolingua.exceptions import AudioIOError

PathLike = Union[str, Path]
_INT16_MAX = 32767.0


def read_wav(path: PathLike) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file. Returns ``(signal, sample_rate)``."""
    try:
        with wave.open(str(path), "rb") as wf:
            if wf.getsampwidth() != 2:
                raise AudioIOError("only 16-bit PCM WAV is supported")
            n_channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    except wave.Error as exc:  # pragma: no cover - defensive
        raise AudioIOError(f"could not read {path}: {exc}") from exc

    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / _INT16_MAX
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, sample_rate


def write_wav(path: PathLike, signal: np.ndarray, sample_rate: int) -> None:
    """Write a mono 16-bit PCM WAV file, clipping to ``[-1, 1]`` first."""
    signal = np.clip(np.asarray(signal, dtype=np.float64), -1.0, 1.0)
    pcm = (signal * _INT16_MAX).astype("<i2")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
