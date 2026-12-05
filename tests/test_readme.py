"""The README shows real output: keep it in sync with the CLI."""

import re
import shlex
from pathlib import Path

import pytest

from rag_eval_lite.cli import main

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
BLOCKS = re.findall(r"```text\n\$ (rag-eval-lite retrieval [^\n]+)\n(.*?)```", README, re.S)


def test_readme_has_retrieval_examples():
    assert len(BLOCKS) == 2


@pytest.mark.parametrize(("command", "expected"), BLOCKS)
def test_readme_output_matches(command, expected, capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    main(shlex.split(command)[1:])
    captured = capsys.readouterr()
    assert captured.out + captured.err == expected
