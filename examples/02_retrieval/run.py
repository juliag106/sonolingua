"""用文本查询检索最相近的音频片段。

运行：
    python examples/02_retrieval/run.py
"""

import numpy as np

from sonolingua import SonoLingua


def main() -> None:
    model = SonoLingua()
    rng = np.random.default_rng(0)

    # 造 5 段不同的“音频”，实际使用时替换为 read_wav 读到的波形
    clips = [rng.standard_normal(16000) for _ in range(5)]
    keys = [f"clip_{i}" for i in range(5)]
    retriever = model.build_retriever(clips, keys=keys)

    query = "a dog barking in a park"
    hits = model.retrieve_by_text(query, retriever, k=3)

    print(f"查询: {query!r}")
    for rank, hit in enumerate(hits, start=1):
        print(f"  {rank}. {hit.key}  (score={hit.score:.3f})")


if __name__ == "__main__":
    main()
