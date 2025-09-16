from sonolingua.metrics.caption import bleu, cider, rouge_l


def test_bleu_perfect_match():
    assert bleu("a dog is barking", ["a dog is barking"], max_n=2) > 0.9


def test_bleu_no_overlap():
    assert bleu("completely different words here", ["a dog is barking"]) == 0.0


def test_rouge_l_range():
    score = rouge_l("a dog barking loudly", ["a dog is barking"])
    assert 0.0 < score <= 1.0


def test_rouge_l_identical():
    assert abs(rouge_l("rain on the roof", ["rain on the roof"]) - 1.0) < 1e-9


def test_cider_identical_high():
    assert cider("birds chirping softly", ["birds chirping softly"]) > 0.9


def test_cider_disjoint_zero():
    assert cider("aaa bbb ccc", ["xxx yyy zzz"]) == 0.0
