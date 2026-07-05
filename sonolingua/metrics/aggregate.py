"""Aggregate caption metrics over a corpus of predictions."""

from __future__ import annotations

from collections.abc import Sequence

from sonolingua.metrics.caption import bleu, cider, rouge_l

_METRIC_FNS = {
    "bleu": bleu,
    "rouge_l": rouge_l,
    "cider": cider,
}


def evaluate_captions(
    candidates: Sequence[str],
    references: Sequence[Sequence[str]],
    metrics: Sequence[str] | None = None,
) -> dict[str, float]:
    """Return corpus-average scores for the requested metrics."""
    if len(candidates) != len(references):
        raise ValueError("candidates and references must be the same length")
    names = list(metrics) if metrics is not None else list(_METRIC_FNS)
    unknown = set(names) - set(_METRIC_FNS)
    if unknown:
        raise ValueError(f"unknown metrics: {sorted(unknown)}")
    if not candidates:
        return dict.fromkeys(names, 0.0)

    totals = dict.fromkeys(names, 0.0)
    for cand, refs in zip(candidates, references):
        for name in names:
            totals[name] += _METRIC_FNS[name](cand, list(refs))
    return {name: totals[name] / len(candidates) for name in names}
