"""音频-文本检索的小型基准。

在合成语料上测量：
  1. 平均每段音频的编码耗时；
  2. 一批文本查询的检索指标（自检索场景下应接近满分）。

运行：
    python benchmarks/retrieval_benchmark.py --n-clips 200
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from sonolingua import SonoLingua
from sonolingua.metrics import mean_reciprocal_rank, recall_at_k


def run(n_clips: int, sr: int, seed: int) -> None:
    model = SonoLingua()
    rng = np.random.default_rng(seed)
    clips = [rng.standard_normal(sr) for _ in range(n_clips)]
    keys = [f"clip_{i}" for i in range(n_clips)]

    t0 = time.perf_counter()
    embeddings = np.stack([model.embed_audio(c) for c in clips], axis=0)
    encode_ms = (time.perf_counter() - t0) / n_clips * 1000

    from sonolingua.tasks.retrieval import AudioTextRetriever

    retriever = AudioTextRetriever(embeddings, keys)

    # 自检索：用每段音频自己的嵌入去查询，理想情况下命中自身。
    rankings = [[hit.key for hit in retriever.query(emb, k=10)] for emb in embeddings]
    r1 = recall_at_k(rankings, keys, k=1)
    r5 = recall_at_k(rankings, keys, k=5)
    mrr = mean_reciprocal_rank(rankings, keys)

    print(f"clips           : {n_clips}")
    print(f"encode / clip   : {encode_ms:.2f} ms")
    print(f"self-retrieval  : R@1={r1:.3f}  R@5={r5:.3f}  mRR={mrr:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="retrieval benchmark")
    parser.add_argument("--n-clips", type=int, default=100)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.n_clips, args.sample_rate, args.seed)


if __name__ == "__main__":
    main()
