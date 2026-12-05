"""Rank metrics for one query.

Every function takes the ranked ``retrieved`` ids, the ``relevant`` ids with their gains
(an id with gain 0 counts as not relevant) and a cut-off ``k``. Repeated ids in
``retrieved`` only count at their first position, so a pipeline that returns the same
chunk twice cannot score it twice. Callers must skip queries without any relevant id:
recall and nDCG are undefined there.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

__all__ = [
    "METRICS",
    "average_precision",
    "hit_rate",
    "ndcg",
    "precision",
    "recall",
    "reciprocal_rank",
]


def check_k(k: int) -> None:
    """Raise ValueError unless ``k`` is a positive integer (bool excluded)."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")


def _top_k(retrieved: Sequence[str], k: int) -> list[str]:
    check_k(k)
    seen: set[str] = set()
    top: list[str] = []
    for doc_id in retrieved:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        top.append(doc_id)
        if len(top) == k:
            break
    return top


def _positive(relevant: Mapping[str, float]) -> set[str]:
    return {doc_id for doc_id, gain in relevant.items() if gain > 0}


def hit_rate(retrieved: Sequence[str], relevant: Mapping[str, float], k: int) -> float:
    """1.0 if any relevant id is in the top ``k``, else 0.0."""
    rel = _positive(relevant)
    return float(any(doc_id in rel for doc_id in _top_k(retrieved, k)))


def recall(retrieved: Sequence[str], relevant: Mapping[str, float], k: int) -> float:
    """Share of the relevant ids found in the top ``k``."""
    rel = _positive(relevant)
    if not rel:
        raise ValueError("recall is undefined without relevant ids")
    return sum(doc_id in rel for doc_id in _top_k(retrieved, k)) / len(rel)


def precision(retrieved: Sequence[str], relevant: Mapping[str, float], k: int) -> float:
    """Share of the top ``k`` slots holding a relevant id (empty slots count as misses)."""
    rel = _positive(relevant)
    return sum(doc_id in rel for doc_id in _top_k(retrieved, k)) / k


def reciprocal_rank(retrieved: Sequence[str], relevant: Mapping[str, float], k: int) -> float:
    """1 / rank of the first relevant id in the top ``k``, or 0.0. Averaged, this is MRR@k."""
    rel = _positive(relevant)
    for rank, doc_id in enumerate(_top_k(retrieved, k), start=1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def average_precision(retrieved: Sequence[str], relevant: Mapping[str, float], k: int) -> float:
    """AP@k: mean of precision@i at each relevant rank i, over min(#relevant, k).

    Averaged over queries, this is MAP@k.
    """
    rel = _positive(relevant)
    if not rel:
        raise ValueError("average precision is undefined without relevant ids")
    hits = 0
    total = 0.0
    for rank, doc_id in enumerate(_top_k(retrieved, k), start=1):
        if doc_id in rel:
            hits += 1
            total += hits / rank
    return total / min(len(rel), k)


def ndcg(retrieved: Sequence[str], relevant: Mapping[str, float], k: int) -> float:
    """nDCG@k with linear gains: sum(gain / log2(rank + 1)), normalised by the ideal order."""
    gains = sorted((g for g in relevant.values() if g > 0), reverse=True)
    if not gains:
        raise ValueError("nDCG is undefined without relevant ids")
    dcg = sum(
        relevant.get(doc_id, 0.0) / math.log2(rank + 1)
        for rank, doc_id in enumerate(_top_k(retrieved, k), start=1)
    )
    ideal = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains[:k], start=1))
    return dcg / ideal


METRICS = {
    "hit": hit_rate,
    "recall": recall,
    "precision": precision,
    "mrr": reciprocal_rank,
    "map": average_precision,
    "ndcg": ndcg,
}
"""Metric name (as used in reports and on the command line) -> per-query function."""
