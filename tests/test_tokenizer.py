import pytest

from sonolingua.text.tokenizer import ngrams, tokenize


def test_tokenize_lowercase_and_split():
    assert tokenize("Hello, World! 123") == ["hello", "world", "123"]


def test_tokenize_empty():
    assert tokenize("   ...  ") == []


def test_bigrams():
    assert ngrams(["a", "b", "c"], 2) == [("a", "b"), ("b", "c")]


def test_ngram_too_short():
    assert ngrams(["a"], 2) == []


def test_ngram_invalid_n():
    with pytest.raises(ValueError):
        ngrams(["a", "b"], 0)
