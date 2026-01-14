import pytest

from sonolingua.metrics.aggregate import evaluate_captions


def test_aggregate_all_metrics():
    cands = ["a dog barking", "rain on the roof"]
    refs = [["a dog is barking"], ["rain on the roof"]]
    scores = evaluate_captions(cands, refs)
    assert set(scores) == {"bleu", "rouge_l", "cider"}
    assert all(0.0 <= v <= 1.0 for v in scores.values())


def test_subset_of_metrics():
    scores = evaluate_captions(["x y z"], [["x y z"]], metrics=["rouge_l"])
    assert set(scores) == {"rouge_l"}


def test_length_mismatch():
    with pytest.raises(ValueError):
        evaluate_captions(["a"], [["a"], ["b"]])


def test_unknown_metric():
    with pytest.raises(ValueError):
        evaluate_captions(["a"], [["a"]], metrics=["nonsense"])


def test_empty_corpus():
    assert evaluate_captions([], [], metrics=["bleu"]) == {"bleu": 0.0}
