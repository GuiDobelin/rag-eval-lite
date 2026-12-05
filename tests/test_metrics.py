import math

import pytest

from rag_eval_lite.metrics import (
    average_precision,
    hit_rate,
    ndcg,
    precision,
    recall,
    reciprocal_rank,
)

REL = {"a": 1.0, "b": 1.0}


def test_hit_rate():
    assert hit_rate(["x", "a"], REL, 1) == 0.0
    assert hit_rate(["x", "a"], REL, 2) == 1.0
    assert hit_rate([], REL, 5) == 0.0


def test_recall():
    assert recall(["a", "x", "b"], REL, 1) == 0.5
    assert recall(["a", "x", "b"], REL, 3) == 1.0
    assert recall(["x"], REL, 10) == 0.0


def test_precision_counts_empty_slots_as_misses():
    assert precision(["a", "b"], REL, 2) == 1.0
    assert precision(["a", "b"], REL, 4) == 0.5


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "y", "b"], REL, 3) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y", "b"], REL, 2) == 0.0


def test_average_precision():
    # Relevant at ranks 1 and 3: (1/1 + 2/3) / 2.
    assert average_precision(["a", "x", "b"], REL, 3) == pytest.approx((1 + 2 / 3) / 2)
    # Normalised by min(#relevant, k): one hit at rank 1 with k=1 is perfect.
    assert average_precision(["a", "x", "b"], REL, 1) == 1.0


def test_ndcg_binary():
    assert ndcg(["a", "b"], REL, 2) == pytest.approx(1.0)
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg(["x", "a"], REL, 2) == pytest.approx(expected)


def test_ndcg_graded_prefers_higher_gain_first():
    graded = {"a": 3.0, "b": 1.0}
    assert ndcg(["a", "b"], graded, 2) == pytest.approx(1.0)
    assert ndcg(["b", "a"], graded, 2) < 1.0


def test_ndcg_ideal_is_cut_at_k():
    # Three relevant ids but k=1: putting any of the top-gain ones first is perfect.
    assert ndcg(["a"], {"a": 1.0, "b": 1.0, "c": 1.0}, 1) == 1.0


def test_duplicates_only_count_once():
    assert recall(["a", "a"], REL, 2) == 0.5
    assert precision(["a", "a", "b"], REL, 2) == 1.0
    assert ndcg(["a", "a"], {"a": 1.0}, 2) == pytest.approx(1.0)


def test_zero_gain_is_not_relevant():
    rel = {"a": 0.0, "b": 1.0}
    assert hit_rate(["a"], rel, 1) == 0.0
    assert recall(["a", "b"], rel, 2) == 1.0
    assert reciprocal_rank(["a", "b"], rel, 2) == 0.5


@pytest.mark.parametrize("fn", [recall, average_precision, ndcg])
def test_undefined_without_relevant(fn):
    with pytest.raises(ValueError, match="undefined"):
        fn(["a"], {"a": 0.0}, 1)


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_k(k):
    with pytest.raises(ValueError, match="k must be"):
        hit_rate(["a"], REL, k)
