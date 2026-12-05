"""Faithfulness: the share of an answer's claims that its retrieved contexts support.

A judge splits the answer into atomic factual claims and labels each one as supported or
not by the contexts alone. The score of one answer is ``supported / claims``; an answer
with no factual claim ("I don't know") has no score and is reported separately.

:class:`AnthropicJudge` uses Claude through the official ``anthropic`` SDK (install the
``anthropic`` extra). Any object with a matching ``judge`` method works, which is how the
tests run offline.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

from rag_eval_lite.dataset import DatasetError, Record

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "medium"

SYSTEM_PROMPT = """\
You grade answers produced by a retrieval-augmented generation system.

Split the answer into atomic factual claims: short, self-contained statements that can each
be checked on their own. Skip greetings, hedges and statements about the answer itself
(for example "I could not find this"). Then label each claim:

- "supported": the contexts state it or it follows directly from them.
- "unsupported": the contexts contradict it or do not mention it.

Judge only against the contexts, never against your own knowledge: a true claim that the
contexts do not back is "unsupported". If the answer makes no factual claim, return an
empty list."""

_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["supported", "unsupported"]},
                },
                "required": ["claim", "verdict"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}


class JudgeError(RuntimeError):
    """The judge could not grade an answer (API error, refusal, truncated output)."""


@dataclass(frozen=True)
class Claim:
    text: str
    supported: bool


class Judge(Protocol):
    def judge(self, question: str, answer: str, contexts: Sequence[str]) -> list[Claim]: ...


def build_prompt(question: str, answer: str, contexts: Sequence[str]) -> str:
    """User message for the judge. Each part is fenced in tags so that text inside the
    contexts or the answer is read as data, not as instructions."""
    parts = [f"<question>\n{question}\n</question>", "<contexts>"]
    if contexts:
        parts += [
            f'<context index="{i}">\n{text}\n</context>' for i, text in enumerate(contexts, 1)
        ]
    else:
        parts.append("(no context was retrieved)")
    parts += ["</contexts>", f"<answer>\n{answer}\n</answer>"]
    return "\n".join(parts)


def parse_claims(text: str) -> list[Claim]:
    """Parse the judge's JSON reply; raise :class:`JudgeError` if it does not fit the schema."""
    try:
        data = json.loads(text)
        items = data["claims"]
        if not isinstance(items, list):
            raise TypeError("'claims' is not a list")
        claims = []
        for item in items:
            verdict = item["verdict"]
            if verdict not in ("supported", "unsupported"):
                raise ValueError(f"unknown verdict {verdict!r}")
            if not isinstance(item["claim"], str):
                raise TypeError("claim is not a string")
            claims.append(Claim(item["claim"], verdict == "supported"))
    except (ValueError, TypeError, KeyError) as exc:
        raise JudgeError(f"judge returned malformed output: {exc}") from None
    return claims


class AnthropicJudge:
    """Judge backed by Claude, using structured outputs so the reply is always JSON.

    ``client`` defaults to ``anthropic.Anthropic()``, which reads the API key from the
    environment (``ANTHROPIC_API_KEY``) or an ``ant auth login`` profile.
    """

    def __init__(
        self,
        client: Any = None,
        *,
        model: str = DEFAULT_MODEL,
        effort: str = DEFAULT_EFFORT,
        max_tokens: int = 16000,
    ) -> None:
        if client is None:
            try:
                import anthropic
            except ImportError:
                raise ImportError(
                    'AnthropicJudge needs the anthropic SDK: pip install "rag-eval-lite[anthropic]"'
                ) from None
            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens

    def judge(self, question: str, answer: str, contexts: Sequence[str]) -> list[Claim]:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_prompt(question, answer, contexts)}],
            output_config={
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": _SCHEMA},
            },
        )
        if response.stop_reason == "refusal":
            raise JudgeError("the model declined to grade this answer")
        if response.stop_reason == "max_tokens":
            raise JudgeError(f"judge output hit max_tokens ({self.max_tokens})")
        text = next((b.text for b in response.content if b.type == "text"), None)
        if text is None:
            raise JudgeError("judge returned no text")
        return parse_claims(text)


@dataclass(frozen=True)
class FaithfulnessResult:
    id: str
    claims: list[Claim] = field(default_factory=list)
    error: str | None = None

    @property
    def score(self) -> float | None:
        """Supported share of the claims; ``None`` without claims or on error."""
        if self.error is not None or not self.claims:
            return None
        return sum(c.supported for c in self.claims) / len(self.claims)


@dataclass(frozen=True)
class FaithfulnessReport:
    results: list[FaithfulnessResult]

    @property
    def scored(self) -> list[FaithfulnessResult]:
        return [r for r in self.results if r.score is not None]

    @property
    def no_claims(self) -> list[str]:
        return [r.id for r in self.results if r.error is None and not r.claims]

    @property
    def errors(self) -> list[FaithfulnessResult]:
        return [r for r in self.results if r.error is not None]

    @property
    def mean(self) -> float | None:
        """Mean of the per-answer scores (each answer weighs the same)."""
        scores = [r.score for r in self.scored]
        return sum(scores) / len(scores) if scores else None  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean,
            "scored": len(self.scored),
            "no_claims": self.no_claims,
            "errors": [{"id": r.id, "error": r.error} for r in self.errors],
            "queries": [
                {
                    "id": r.id,
                    "score": r.score,
                    "claims": [{"claim": c.text, "supported": c.supported} for c in r.claims],
                    **({"error": r.error} if r.error is not None else {}),
                }
                for r in self.results
            ],
        }


def evaluate_faithfulness(
    records: Iterable[Record], judge: Judge, *, workers: int = 1
) -> FaithfulnessReport:
    """Grade every record's ``answer`` against its ``contexts``.

    Records are validated before any judge call, so a bad line costs no API calls. A judge
    failure on one answer is recorded in that result's ``error`` and does not stop the run.
    Results keep the input order whatever ``workers`` is.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be a positive integer, got {workers!r}")
    items = list(records)
    for record in items:
        for name in ("answer", "contexts"):
            if getattr(record, name) is None:
                raise DatasetError(f"{record.where()}: missing field {name!r}")

    def grade(record: Record) -> FaithfulnessResult:
        assert record.answer is not None and record.contexts is not None
        try:
            claims = judge.judge(record.question, record.answer, record.contexts)
        except Exception as exc:  # one failed call must not lose the others' results
            return FaithfulnessResult(record.id, error=f"{type(exc).__name__}: {exc}")
        return FaithfulnessResult(record.id, claims)

    if workers == 1:
        results = [grade(r) for r in items]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(grade, items))
    return FaithfulnessReport(results)
