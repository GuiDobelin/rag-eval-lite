import json
import re

import pytest

from rag_eval_lite.dataset import (
    DatasetError,
    load_jsonl,
    parse_lines,
    parse_record,
    require_fields,
)


def test_parse_full_record():
    rec = parse_record(
        {
            "id": "q1",
            "question": "Q?",
            "retrieved": ["a", "b"],
            "relevant": ["a"],
            "answer": "A.",
            "contexts": ["ctx"],
            "extra": {"ignored": True},
        }
    )
    assert rec.id == "q1"
    assert rec.retrieved == ("a", "b")
    assert dict(rec.relevant) == {"a": 1.0}
    assert rec.answer == "A."
    assert rec.contexts == ("ctx",)


def test_graded_relevance():
    rec = parse_record({"id": "q", "question": "?", "relevant": {"a": 2, "b": 0.5}})
    assert dict(rec.relevant) == {"a": 2.0, "b": 0.5}


def test_relevant_is_read_only():
    rec = parse_record({"id": "q", "question": "?", "relevant": ["a"]})
    with pytest.raises(TypeError):
        rec.relevant["b"] = 1.0  # type: ignore[index]


def test_id_defaults_to_line_and_int_ids_become_strings():
    assert parse_record({"question": "?"}, line=7).id == "7"
    assert parse_record({"id": 3, "question": "?"}).id == "3"
    # An explicit null behaves like a missing id, as for every other optional field.
    assert parse_record({"id": None, "question": "?"}, line=2).id == "2"


def test_integer_doc_ids_match_graded_keys():
    rec = parse_record({"id": "q", "question": "?", "retrieved": [12, 7], "relevant": {"7": 2}})
    assert rec.retrieved == ("12", "7")
    rec = parse_record({"id": "q", "question": "?", "relevant": [7]})
    assert dict(rec.relevant) == {"7": 1.0}


def test_huge_integer_gain_is_a_dataset_error():
    with pytest.raises(DatasetError, match="finite"):
        parse_lines(['{"id": "q", "question": "?", "relevant": {"a": 1%s}}' % ("0" * 400)])


@pytest.mark.parametrize(
    ("obj", "message"),
    [
        ([], "JSON object"),
        ({"id": "q"}, "question"),
        ({"question": "?"}, "'id'"),
        ({"id": "", "question": "?"}, "'id' must not be empty"),
        ({"id": True, "question": "?"}, "'id' must be a string"),
        ({"id": "q", "question": 1}, "'question' must be a string"),
        ({"id": "q", "question": "?", "retrieved": "a"}, "list of ids"),
        ({"id": "q", "question": "?", "retrieved": ["a", 2.5]}, "'retrieved[1]' must be a string"),
        ({"id": "q", "question": "?", "retrieved": ["a", False]}, "'retrieved[1]' must be"),
        ({"id": "q", "question": "?", "retrieved": [""]}, "'retrieved[0]' must not be empty"),
        ({"id": "q", "question": "?", "relevant": [""]}, "'relevant[0]' must not be empty"),
        ({"id": "q", "question": "?", "relevant": "a"}, "list of ids or an object"),
        ({"id": "q", "question": "?", "relevant": {"a": True}}, "must be a number"),
        ({"id": "q", "question": "?", "relevant": {"a": -1}}, ">= 0"),
        ({"id": "q", "question": "?", "relevant": {"": 1}}, "empty id"),
        ({"id": "q", "question": "?", "contexts": [1]}, "contexts[0]"),
    ],
)
def test_invalid_records(obj, message):
    with pytest.raises(DatasetError, match=re.escape(message)):
        parse_record(obj)


def test_nan_gain_rejected():
    with pytest.raises(DatasetError, match="finite"):
        parse_lines(['{"id": "q", "question": "?", "relevant": {"a": NaN}}'])


def test_parse_lines_reports_line_numbers_and_skips_blank_lines():
    lines = ['{"id": "a", "question": "?"}', "", "   ", "{not json"]
    with pytest.raises(DatasetError, match=r"<input>:4: invalid JSON"):
        parse_lines(lines)


def test_duplicate_ids():
    lines = ['{"id": "a", "question": "?"}', '{"id": "a", "question": "?"}']
    with pytest.raises(DatasetError, match="duplicate id 'a' \\(first on line 1\\)"):
        parse_lines(lines)


def test_deep_nesting_is_a_dataset_error():
    with pytest.raises(DatasetError, match="line|nested"):
        parse_lines(["[" * 100_000 + "]" * 100_000])


def test_load_jsonl_keeps_line_separators_inside_strings(tmp_path):
    path = tmp_path / "run.jsonl"
    rows = [
        {"id": "q1", "question": "a\u2028b\u0085c", "relevant": ["x"]},
        {"id": "q2", "question": "?", "relevant": ["y"]},
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    records = load_jsonl(path)
    assert [r.id for r in records] == ["q1", "q2"]
    assert records[0].question == "a\u2028b\u0085c"
    assert records[1].line == 2


def test_load_jsonl_rejects_non_utf8(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_bytes('{"id": "q1", "question": "caf\u00e9"}\n'.encode("latin-1"))
    with pytest.raises(DatasetError, match="not valid UTF-8"):
        load_jsonl(path)


def test_load_jsonl_accepts_bom_and_crlf(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_bytes(
        b'\xef\xbb\xbf{"id": "q1", "question": "?"}\r\n{"id": "q2", "question": "?"}\r\n'
    )
    assert [r.id for r in load_jsonl(path)] == ["q1", "q2"]


def test_require_fields():
    good = parse_record({"id": "a", "question": "?", "answer": "x"})
    bad = parse_record({"id": "b", "question": "?"}, line=3)
    assert require_fields(iter([good]), "answer") == [good]
    with pytest.raises(DatasetError, match=r"line 3 \(id 'b'\): missing field 'answer'"):
        require_fields([good, bad], "answer")
