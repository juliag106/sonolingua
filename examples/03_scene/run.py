"""对一段音频做零样本声学场景标注。

运行：
    python examples/03_scene/run.py
"""

import numpy as np

from sonolingua import SonoLingua


def main() -> None:
    model = SonoLingua()
    signal = np.random.default_rng(7).standard_normal(16000)

    print("Top-3 场景:")
    for score in model.tag_scene(signal, top_n=3):
        bar = "█" * int(score.probability * 40)
        print(f"  {score.label:<20} {score.probability:.3f} {bar}")


if __name__ == "__main__":
    main()
