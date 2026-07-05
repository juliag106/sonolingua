import numpy as np

from sonolingua.tasks.retrieval import AudioTextRetriever


def test_query_returns_sorted_hits():
    embs = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
    retr = AudioTextRetriever(embs, keys=["a", "b", "c"])
    hits = retr.query(np.array([1.0, 0.0]), k=3)
    assert hits[0].key == "a"
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_key_count_validation():
    try:
        AudioTextRetriever(np.zeros((3, 4)), keys=["only-one"])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_query_matrix():
    embs = np.eye(4)
    retr = AudioTextRetriever(embs)
    results = retr.query_matrix(np.eye(4), k=1)
    assert len(results) == 4
    assert [r[0].index for r in results] == [0, 1, 2, 3]
