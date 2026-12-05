import json

import pytest

from rag_eval_lite import __version__
from rag_eval_lite.cli import main
from rag_eval_lite.faithfulness import Claim, JudgeConfigError, JudgeError


def write(tmp_path, rows, name="run.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return str(path)


ROWS = [
    {
        "id": "q1",
        "question": "?",
        "retrieved": ["a", "x"],
        "relevant": ["a"],
        "answer": "ok",
        "contexts": ["c"],
    },
    {
        "id": "q2",
        "question": "?",
        "retrieved": ["x", "b"],
        "relevant": ["b"],
        "answer": "half",
        "contexts": ["c"],
    },
]


class FakeJudge:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        FakeJudge.instances.append(self)

    def judge(self, question, answer, contexts):
        return {
            "ok": [Claim("a", True)],
            "half": [Claim("a", True), Claim("b is c", False)],
            "none": [],
        }[answer]


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_command_is_required(capsys):
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_retrieval_table(tmp_path, capsys):
    assert main(["retrieval", write(tmp_path, ROWS), "-k", "1,2", "--metrics", "hit,mrr"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].split() == ["@1", "@2"]
    assert out.splitlines()[1].split() == ["hit", "0.500", "1.000"]
    assert out.splitlines()[2].split() == ["mrr", "0.500", "0.750"]
    assert "2 queries scored" in out


def test_retrieval_json_and_skipped(tmp_path, capsys):
    rows = ROWS + [{"id": "q3", "question": "?", "retrieved": ["a"], "relevant": []}]
    assert main(["retrieval", write(tmp_path, rows), "-k", "1", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["skipped"] == ["q3"]
    assert data["mean"]["hit"] == {"1": 0.5}


def test_retrieval_min_threshold(tmp_path, capsys):
    path = write(tmp_path, ROWS)
    assert main(["retrieval", path, "-k", "1", "--min", "hit@2=1"]) == 0
    assert "@2" in capsys.readouterr().out  # the threshold's k is added to the table
    assert main(["retrieval", path, "--min", "recall@1=0.9"]) == 1
    assert "FAIL recall@1 = 0.500 < 0.9" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        ["-k", "0"],
        ["-k", "a"],
        ["--metrics", "f1"],
        ["--min", "recall=0.5"],
        ["--min", "recall@5=2"],
        ["--min", "f1@5=0.5"],
    ],
)
def test_retrieval_bad_options(tmp_path, args):
    with pytest.raises(SystemExit) as exc:
        main(["retrieval", write(tmp_path, ROWS), *args])
    assert exc.value.code == 2


def test_min_metric_not_selected(tmp_path, capsys):
    path = write(tmp_path, ROWS)
    assert main(["retrieval", path, "--metrics", "hit", "--min", "mrr@1=0.1"]) == 2
    assert "which --metrics leaves out" in capsys.readouterr().err


def test_input_errors_are_one_line(tmp_path, capsys):
    assert main(["retrieval", str(tmp_path / "missing.jsonl")]) == 2
    assert "cannot read" in capsys.readouterr().err
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "q1"}\n')
    assert main(["retrieval", str(bad)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("rag-eval-lite: error:") and "bad.jsonl:1" in err
    nothing = write(tmp_path, [{"id": "q", "question": "?", "retrieved": [], "relevant": []}])
    assert main(["retrieval", nothing]) == 2
    assert "nothing to score" in capsys.readouterr().err


def test_reads_stdin(tmp_path, capsys, monkeypatch):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("\n".join(json.dumps(r) for r in ROWS)))
    assert main(["retrieval", "-", "-k", "1", "--metrics", "hit"]) == 0
    assert "hit" in capsys.readouterr().out


def test_faithfulness_text(tmp_path, capsys):
    FakeJudge.instances.clear()
    path = write(tmp_path, ROWS)
    code = main(["faithfulness", path, "--model", "m", "--effort", "low"], judge_factory=FakeJudge)
    assert code == 0
    assert FakeJudge.instances[0].kwargs == {"model": "m", "effort": "low"}
    out = capsys.readouterr().out
    assert "q1: 1.000 (1/1 claims)" in out
    assert "q2: 0.500 (1/2 claims)" in out
    assert "  unsupported: b is c" in out
    assert "faithfulness 0.750 over 2 answers" in out


def test_faithfulness_json_limit_and_min(tmp_path, capsys):
    path = write(tmp_path, ROWS)
    assert main(["faithfulness", path, "--json", "--limit", "1"], judge_factory=FakeJudge) == 0
    assert json.loads(capsys.readouterr().out)["mean"] == 1.0
    assert main(["faithfulness", path, "--min", "0.8"], judge_factory=FakeJudge) == 1
    assert "FAIL faithfulness below 0.8" in capsys.readouterr().err


def test_faithfulness_no_claims_fails_min(tmp_path, capsys):
    rows = [{"id": "q", "question": "?", "answer": "none", "contexts": []}]
    assert (
        main(["faithfulness", write(tmp_path, rows), "--min", "0.1"], judge_factory=FakeJudge) == 1
    )
    assert "faithfulness n/a over 0 answers (1 without claims)" in capsys.readouterr().out


def test_faithfulness_judge_errors_exit_2(tmp_path, capsys):
    class Failing(FakeJudge):
        def judge(self, question, answer, contexts):
            raise JudgeError("refused")

    assert main(["faithfulness", write(tmp_path, ROWS)], judge_factory=Failing) == 2
    captured = capsys.readouterr()
    assert "q1: error: JudgeError: refused" in captured.out
    assert "2 answers could not be graded" in captured.err


def test_faithfulness_validates_before_building_the_judge(tmp_path, capsys):
    def factory(**kwargs):
        raise AssertionError("judge must not be built")

    rows = [{"id": "q", "question": "?", "answer": "A."}]
    assert main(["faithfulness", write(tmp_path, rows)], judge_factory=factory) == 2
    assert "missing field 'contexts'" in capsys.readouterr().err


def test_faithfulness_judge_setup_error(tmp_path, capsys):
    def factory(**kwargs):
        raise ImportError('pip install "rag-eval-lite[anthropic]"')

    assert main(["faithfulness", write(tmp_path, ROWS)], judge_factory=factory) == 2
    assert "rag-eval-lite[anthropic]" in capsys.readouterr().err


def test_faithfulness_config_error_stops_with_one_line(tmp_path, capsys):
    class BadKey(FakeJudge):
        def judge(self, question, answer, contexts):
            raise JudgeConfigError("AuthenticationError: invalid x-api-key")

    assert main(["faithfulness", write(tmp_path, ROWS)], judge_factory=BadKey) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "rag-eval-lite: error: judge failed, stopping: AuthenticationError: invalid x-api-key\n"
    )


def test_faithfulness_escapes_control_characters(tmp_path, capsys):
    class Noisy(FakeJudge):
        def judge(self, question, answer, contexts):
            return [Claim("\x1b[2Jcleared\nsecond line", False)]

    rows = [{"id": "q\x1b", "question": "?", "answer": "a", "contexts": []}]
    assert main(["faithfulness", write(tmp_path, rows)], judge_factory=Noisy) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "q\\x1b: 0.000 (0/1 claims)" in out
    assert "  unsupported: \\x1b[2Jcleared\\nsecond line" in out
