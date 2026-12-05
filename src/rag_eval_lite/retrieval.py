"""Aggregate rank metrics over a dataset."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from rag_eval_lite.dataset import DatasetError, Record
from rag_eval_lite.metrics import METRICS, check_k

DEFAULT_KS = (1, 3, 5, 10)


@dataclass(frozen=True)
class QueryScores:
    id: str
    scores: dict[str, dict[int, float]]
    """metric -> k -> score"""


@dataclass(frozen=True)
class RetrievalReport:
    ks: tuple[int, ...]
    metrics: tuple[str, ...]
    mean: dict[str, dict[int, float]]
    """metric -> k -> mean over the scored queries"""
    queries: list[QueryScores] = field(repr=False)
    skipped: list[str] = field(default_factory=list)
    """Ids of queries without any relevant id (metrics are undefined for them)."""

    @property
    def n_scored(self) -> int:
        return len(self.queries)

    def get(self, metric: str, k: int) -> float:
        return self.mean[metric][k]

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form; ``k`` keys become strings because JSON keys must be."""
        return {
            "ks": list(self.ks),
            "scored": self.n_scored,
            "skipped": list(self.skipped),
            "mean": {m: {str(k): v for k, v in by_k.items()} for m, by_k in self.mean.items()},
            "queries": [
                {
                    "id": q.id,
                    "scores": {
                        m: {str(k): v for k, v in by_k.items()} for m, by_k in q.scores.items()
                    },
                }
                for q in self.queries
            ],
        }


def _normalise_ks(ks: Iterable[int]) -> tuple[int, ...]:
    values = list(ks)
    for k in values:
        check_k(k)
    if not values:
        raise ValueError("at least one k is required")
    return tuple(sorted(set(values)))


def evaluate_retrieval(
    records: Iterable[Record],
    ks: Iterable[int] = DEFAULT_KS,
    metrics: Sequence[str] | None = None,
) -> RetrievalReport:
    """Score every record and average per metric and k.

    Records need ``retrieved`` and ``relevant``; a record whose ``relevant`` has no id with a
    positive gain is listed in ``skipped`` instead of scored. Raises :class:`DatasetError`
    for missing fields and :class:`ValueError` if nothing can be scored.
    """
    k_values = _normalise_ks(ks)
    if isinstance(metrics, str):
        metrics = [metrics]
    names = tuple(dict.fromkeys(metrics)) if metrics is not None else tuple(METRICS)
    if not names:
        raise ValueError("at least one metric is required")
    unknown = [name for name in names if name not in METRICS]
    if unknown:
        raise ValueError(f"unknown metrics {unknown}; choose from {', '.join(METRICS)}")

    queries: list[QueryScores] = []
    skipped: list[str] = []
    for record in records:
        for name in ("retrieved", "relevant"):
            if getattr(record, name) is None:
                raise DatasetError(f"{record.where()}: missing field {name!r}")
        assert record.retrieved is not None and record.relevant is not None
        if not any(gain > 0 for gain in record.relevant.values()):
            skipped.append(record.id)
            continue
        scores = {
            name: {k: METRICS[name](record.retrieved, record.relevant, k) for k in k_values}
            for name in names
        }
        queries.append(QueryScores(record.id, scores))

    if not queries:
        raise ValueError("no query has a relevant id; nothing to score")
    mean = {
        name: {k: sum(q.scores[name][k] for q in queries) / len(queries) for k in k_values}
        for name in names
    }
    return RetrievalReport(k_values, names, mean, queries, skipped)
