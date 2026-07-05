"""为一段音频生成描述，并用内置指标评测。

运行：
    python examples/04_caption/run.py
"""

import numpy as np

from sonolingua import SonoLingua
from sonolingua.metrics.aggregate import evaluate_captions


def main() -> None:
    model = SonoLingua()
    signal = np.random.default_rng(3).standard_normal(16000)

    caption = model.caption(signal)
    print(f"生成描述: {caption}")

    # 假设有一条参考描述，演示评测流程
    references = [["a dog barking nearby"]]
    scores = evaluate_captions([caption], references, metrics=["bleu", "rouge_l", "cider"])
    print("对照参考的评分:")
    for name, value in scores.items():
        print(f"  {name:<8} {value:.3f}")


if __name__ == "__main__":
    main()
