import json

import pytest

from rag_eval_lite.dataset import DatasetError, Record, parse_record
from rag_eval_lite.retrieval import evaluate_retrieval


def rec(id, retrieved, relevant):
    return parse_record({"id": id, "question": "?", "retrieved": retrieved, "relevant": relevant})


def test_means_over_queries():
    report = evaluate_retrieval(
        [rec("q1", ["a", "x"], ["a"]), rec("q2", ["x", "b"], ["b"])], ks=[1, 2]
    )
    assert report.ks == (1, 2)
    assert report.get("hit", 1) == 0.5
    assert report.get("hit", 2) == 1.0
    assert report.get("mrr", 2) == pytest.approx(0.75)
    assert report.n_scored == 2
    assert report.skipped == []


def test_queries_without_relevant_ids_are_skipped():
    report = evaluate_retrieval(
        [rec("q1", ["a"], ["a"]), rec("q2", ["a"], []), rec("q3", ["a"], {"a": 0})], ks=[1]
    )
    assert report.skipped == ["q2", "q3"]
    assert report.get("recall", 1) == 1.0


def test_nothing_to_score():
    with pytest.raises(ValueError, match="nothing to score"):
        evaluate_retrieval([rec("q", ["a"], [])])


def test_missing_fields_name_the_record():
    record = parse_record({"id": "q9", "question": "?", "relevant": ["a"]}, line=4)
    with pytest.raises(DatasetError, match=r"line 4 \(id 'q9'\): missing field 'retrieved'"):
        evaluate_retrieval([record])


def test_metric_selection_and_validation():
    report = evaluate_retrieval([rec("q", ["a"], ["a"])], ks=[3, 1, 3], metrics=["recall"])
    assert report.ks == (1, 3)
    assert list(report.mean) == ["recall"]
    with pytest.raises(ValueError, match="unknown metrics"):
        evaluate_retrieval([rec("q", ["a"], ["a"])], metrics=["f1"])
    with pytest.raises(ValueError, match="at least one k"):
        evaluate_retrieval([rec("q", ["a"], ["a"])], ks=[])
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_retrieval([rec("q", ["a"], ["a"])], ks=[0])
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_retrieval([rec("q", ["a"], ["a"])], ks=["5", 1])
    with pytest.raises(ValueError, match="at least one metric"):
        evaluate_retrieval([rec("q", ["a"], ["a"])], metrics=[])


def test_single_metric_name_as_string():
    report = evaluate_retrieval([rec("q", ["a"], ["a"])], ks=[1], metrics="recall")
    assert report.metrics == ("recall",)


def test_to_dict_is_json_serialisable():
    report = evaluate_retrieval([rec("q", ["a"], ["a"])], ks=[1], metrics=["hit"])
    data = json.loads(json.dumps(report.to_dict()))
    assert data["mean"] == {"hit": {"1": 1.0}}
    assert data["queries"] == [{"id": "q", "scores": {"hit": {"1": 1.0}}}]
    assert data["scored"] == 1


def test_accepts_any_iterable_of_records():
    gen = (r for r in [Record(id="q", question="?", retrieved=("a",), relevant={"a": 1.0})])
    assert evaluate_retrieval(gen, ks=[1]).get("hit", 1) == 1.0
