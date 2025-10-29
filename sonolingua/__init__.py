"""SonoLingua —— 统一声学编码器接入大语言模型的声学理解框架。

三大能力：音频-文本检索、零样本声学场景理解、音频描述生成。
默认全部使用离线参考后端，只依赖 NumPy 即可运行。
"""

from sonolingua._version import __version__
from sonolingua.config import EncoderConfig, FeatureConfig, SonoLinguaConfig
from sonolingua.pipeline import SonoLingua

__all__ = [
    "__version__",
    "SonoLingua",
    "SonoLinguaConfig",
    "FeatureConfig",
    "EncoderConfig",
]
