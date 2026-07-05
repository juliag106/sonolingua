"""Caption-quality metrics: BLEU, ROUGE-L and a CIDEr-style score.

These are compact, self-contained reimplementations aimed at giving a quick,
dependency-free signal during development. They are not a drop-in replacement
for the official coco-caption / aac-metrics scorers, but track them closely on
the cases that matter for audio captioning.
"""

from __future__ import annotations

import math
from collections import Counter

from sonolingua.metrics.text import clipped_overlap, ngram_counts
from sonolingua.text.tokenizer import ngrams, tokenize


def _modified_precision(candidate: str, references: list[str], n: int) -> tuple[int, int]:
    cand = ngram_counts(candidate, n)
    total = sum(cand.values())
    if total == 0:
        return 0, 0
    max_ref: Counter = Counter()
    for ref in references:
        ref_counts = ngram_counts(ref, n)
        for gram, count in ref_counts.items():
            max_ref[gram] = max(max_ref[gram], count)
    return clipped_overlap(cand, max_ref), total


def bleu(candidate: str, references: list[str], max_n: int = 4) -> float:
    """Sentence-level BLEU with a brevity penalty."""
    weights = [1.0 / max_n] * max_n
    log_sum = 0.0
    for n, w in enumerate(weights, start=1):
        overlap, total = _modified_precision(candidate, references, n)
        if overlap == 0:
            return 0.0
        log_sum += w * math.log(overlap / total)
    cand_len = len(tokenize(candidate))
    ref_len = min((len(tokenize(r)) for r in references), key=lambda rl: (abs(rl - cand_len), rl))
    bp = 1.0 if cand_len > ref_len else math.exp(1 - ref_len / max(cand_len, 1))
    return bp * math.exp(log_sum)


def _lcs(a: list[str], b: list[str]) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = (
                dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
            )
    return dp[-1][-1]


def rouge_l(candidate: str, references: list[str], beta: float = 1.2) -> float:
    """ROUGE-L F-measure, taking the best reference."""
    cand = tokenize(candidate)
    best = 0.0
    for ref in references:
        ref_tokens = tokenize(ref)
        lcs = _lcs(cand, ref_tokens)
        if lcs == 0:
            continue
        prec = lcs / len(cand)
        rec = lcs / len(ref_tokens)
        denom = rec + beta**2 * prec
        if denom > 0:
            best = max(best, (1 + beta**2) * prec * rec / denom)
    return best


def cider(candidate: str, references: list[str], max_n: int = 4) -> float:
    """A lightweight CIDEr-style n-gram consensus score in ``[0, 1]``.

    Full CIDEr weights n-grams by corpus TF-IDF; without a corpus we fall back
    to per-reference cosine over n-gram count vectors, averaged over n and refs.
    """
    scores = []
    for n in range(1, max_n + 1):
        cand_vec = Counter(ngrams(tokenize(candidate), n))
        if not cand_vec:
            continue
        per_ref = []
        for ref in references:
            ref_vec = Counter(ngrams(tokenize(ref), n))
            if not ref_vec:
                per_ref.append(0.0)
                continue
            dot = sum(cand_vec[g] * ref_vec.get(g, 0) for g in cand_vec)
            norm = math.sqrt(sum(v * v for v in cand_vec.values())) * math.sqrt(
                sum(v * v for v in ref_vec.values())
            )
            per_ref.append(dot / norm if norm else 0.0)
        scores.append(sum(per_ref) / len(per_ref))
    return sum(scores) / len(scores) if scores else 0.0
