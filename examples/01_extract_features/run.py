"""提取一段音频的对数梅尔特征并打印形状。

运行：
    python examples/01_extract_features/run.py
"""

import numpy as np

from sonolingua.config import FeatureConfig
from sonolingua.features import log_mel_spectrogram


def main() -> None:
    sr = 16000
    t = np.arange(sr) / sr
    # 440 Hz 正弦叠加一点噪声，模拟一段一秒的音频
    signal = 0.3 * np.sin(2 * np.pi * 440 * t) + 0.02 * np.random.default_rng(0).standard_normal(sr)

    cfg = FeatureConfig(sample_rate=sr, n_mels=64)
    mel = log_mel_spectrogram(signal, cfg)

    print(f"输入波形: {signal.shape[0]} 采样点 @ {sr} Hz")
    print(f"对数梅尔谱: {mel.shape}  (帧数 × 梅尔通道)")
    print(f"数值范围: [{mel.min():.2f}, {mel.max():.2f}]")


if __name__ == "__main__":
    main()
