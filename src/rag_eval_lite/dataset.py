"""Load evaluation records from JSON Lines.

One line per question. Every field except ``question`` is optional at load time; each
evaluation checks that the fields it needs are present::

    {"id": "q1", "question": "How long is the warranty?",
     "retrieved": ["warranty.md#2", "faq.md#7"],
     "relevant": ["warranty.md#2"],
     "answer": "Two years.", "contexts": ["The warranty lasts two years..."]}

``relevant`` is either a list of ids (binary relevance) or an object mapping ids to
non-negative gains (graded relevance, used by nDCG). Unknown fields are ignored so a
pipeline can dump its own metadata next to the ones read here.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any


class DatasetError(ValueError):
    """Invalid input; the message names the line and the field when known."""


@dataclass(frozen=True)
class Record:
    """One evaluated question."""

    id: str
    question: str
    retrieved: tuple[str, ...] | None = None
    relevant: Mapping[str, float] | None = None
    answer: str | None = None
    contexts: tuple[str, ...] | None = None
    line: int | None = field(default=None, compare=False)

    def where(self) -> str:
        return f"line {self.line} (id {self.id!r})" if self.line else f"id {self.id!r}"


def _str(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise DatasetError(f"{name!r} must be a string, got {type(value).__name__}")
    return value


def _str_list(value: Any, name: str, *, allow_empty_items: bool = True) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise DatasetError(f"{name!r} must be a list of strings, got {type(value).__name__}")
    items = tuple(_str(item, f"{name}[{i}]") for i, item in enumerate(value))
    if not allow_empty_items and any(not item for item in items):
        raise DatasetError(f"{name!r} contains an empty id")
    return items


def _relevant(value: Any) -> Mapping[str, float]:
    if isinstance(value, list):
        ids = _str_list(value, "relevant", allow_empty_items=False)
        return MappingProxyType(dict.fromkeys(ids, 1.0))
    if isinstance(value, dict):
        gains: dict[str, float] = {}
        for key, gain in value.items():
            if not key:
                raise DatasetError("'relevant' contains an empty id")
            # bool is an int subclass; true/false here is almost certainly a mistake.
            if isinstance(gain, bool) or not isinstance(gain, int | float):
                raise DatasetError(f"gain for {key!r} in 'relevant' must be a number")
            if not math.isfinite(gain) or gain < 0:
                raise DatasetError(f"gain for {key!r} in 'relevant' must be finite and >= 0")
            gains[key] = float(gain)
        return MappingProxyType(gains)
    raise DatasetError(
        f"'relevant' must be a list of ids or an object of id -> gain, got {type(value).__name__}"
    )


def parse_record(obj: Any, *, line: int | None = None) -> Record:
    """Validate one decoded JSON object. ``id`` defaults to the line number."""
    if not isinstance(obj, dict):
        raise DatasetError(f"expected a JSON object, got {type(obj).__name__}")
    if "question" not in obj:
        raise DatasetError("missing required field 'question'")
    raw_id = obj.get("id", str(line) if line is not None else None)
    if raw_id is None:
        raise DatasetError("missing field 'id'")
    # Integer ids are common in exported datasets; keep them, but as strings.
    if isinstance(raw_id, int) and not isinstance(raw_id, bool):
        raw_id = str(raw_id)
    record_id = _str(raw_id, "id")
    if not record_id:
        raise DatasetError("'id' must not be empty")
    return Record(
        id=record_id,
        question=_str(obj["question"], "question"),
        retrieved=(
            _str_list(obj["retrieved"], "retrieved", allow_empty_items=False)
            if obj.get("retrieved") is not None
            else None
        ),
        relevant=_relevant(obj["relevant"]) if obj.get("relevant") is not None else None,
        answer=_str(obj["answer"], "answer") if obj.get("answer") is not None else None,
        contexts=(
            _str_list(obj["contexts"], "contexts") if obj.get("contexts") is not None else None
        ),
        line=line,
    )


def parse_lines(lines: Iterable[str], *, source: str = "<input>") -> list[Record]:
    """Parse JSONL text. Blank lines are skipped; ids must be unique."""
    records: list[Record] = []
    seen: dict[str, int] = {}
    for number, text in enumerate(lines, start=1):
        if not text.strip():
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{source}:{number}: invalid JSON: {exc.msg}") from None
        except RecursionError:
            raise DatasetError(f"{source}:{number}: JSON nested too deeply") from None
        try:
            record = parse_record(obj, line=number)
        except DatasetError as exc:
            raise DatasetError(f"{source}:{number}: {exc}") from None
        if record.id in seen:
            raise DatasetError(
                f"{source}:{number}: duplicate id {record.id!r} (first on line {seen[record.id]})"
            )
        seen[record.id] = number
        records.append(record)
    return records


def load_jsonl(path: str | Path) -> list[Record]:
    """Read a JSONL file. Only ``\\n`` separates records (JSON strings may hold U+2028)."""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        # Iterating a text file splits on newlines only, unlike str.splitlines().
        return parse_lines(handle, source=str(path))
