from sonolingua.metrics.retrieval import (
    mean_average_precision,
    mean_reciprocal_rank,
    recall_at_k,
)


def test_recall_at_k():
    rankings = [["a", "b", "c"], ["x", "y", "z"]]
    relevants = ["b", "z"]
    assert recall_at_k(rankings, relevants, k=2) == 0.5
    assert recall_at_k(rankings, relevants, k=3) == 1.0


def test_mrr():
    rankings = [["a", "b"], ["c", "d"]]
    relevants = ["b", "c"]
    # 1/2 + 1/1 over 2 queries = 0.75
    assert abs(mean_reciprocal_rank(rankings, relevants) - 0.75) < 1e-9


def test_map_perfect():
    rankings = [["a", "b"]]
    relevants = [["a", "b"]]
    assert abs(mean_average_precision(rankings, relevants) - 1.0) < 1e-9


def test_empty():
    assert recall_at_k([], [], k=5) == 0.0
