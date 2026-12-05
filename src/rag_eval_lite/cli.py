"""Command line interface: ``rag-eval-lite retrieval`` and ``faithfulness``.

Exit codes: 0 = done (and every ``--min`` threshold met), 1 = a threshold was missed,
2 = usage or input error, or (faithfulness) some answers could not be graded.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from typing import Any

from rag_eval_lite import __version__
from rag_eval_lite.dataset import DatasetError, Record, load_jsonl, parse_lines, require_fields
from rag_eval_lite.faithfulness import (
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    AnthropicJudge,
    FaithfulnessReport,
    Judge,
    JudgeConfigError,
    evaluate_faithfulness,
)
from rag_eval_lite.metrics import METRICS
from rag_eval_lite.retrieval import DEFAULT_KS, RetrievalReport, evaluate_retrieval

EFFORTS = ("low", "medium", "high", "xhigh", "max")


class CliError(Exception):
    """A user error reported as one line on stderr with exit code 2."""


def _int_list(value: str) -> list[int]:
    try:
        out = [int(part) for part in value.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected comma separated integers, got {value!r}"
        ) from None
    if not out or any(k < 1 for k in out):
        raise argparse.ArgumentTypeError(f"expected positive integers, got {value!r}")
    return out


def _metric_list(value: str) -> list[str]:
    out = [part.strip() for part in value.split(",") if part.strip()]
    unknown = [m for m in out if m not in METRICS]
    if unknown or not out:
        raise argparse.ArgumentTypeError(
            f"unknown metric {', '.join(unknown) or value!r}; choose from {', '.join(METRICS)}"
        )
    return out


def _threshold(value: str) -> tuple[str, int, float]:
    """``recall@5=0.8`` -> ("recall", 5, 0.8)."""
    try:
        name_k, raw = value.split("=", 1)
        name, raw_k = name_k.split("@", 1)
        k, minimum = int(raw_k), float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected METRIC@K=VALUE, got {value!r}") from None
    if name not in METRICS:
        raise argparse.ArgumentTypeError(f"unknown metric {name!r}")
    if k < 1 or not 0 <= minimum <= 1:
        raise argparse.ArgumentTypeError(f"expected k >= 1 and 0 <= VALUE <= 1, got {value!r}")
    return name, k, minimum


def _unit(value: str) -> float:
    try:
        out = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from None
    if not 0 <= out <= 1:
        raise argparse.ArgumentTypeError(f"expected a value between 0 and 1, got {value!r}")
    return out


def _positive(value: str) -> int:
    try:
        out = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from None
    if out < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-eval-lite",
        description="Score RAG pipelines: recall@k, MRR, nDCG and LLM-judged faithfulness.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("file", metavar="RUN.jsonl", help="Evaluation records; '-' reads stdin.")
    common.add_argument("--json", action="store_true", help="Print the full report as JSON.")

    ret = sub.add_parser(
        "retrieval",
        parents=[common],
        help="Rank metrics from 'retrieved' and 'relevant'.",
        description="Rank metrics from each record's 'retrieved' ids and 'relevant' ids.",
    )
    ret.add_argument(
        "-k",
        type=_int_list,
        default=list(DEFAULT_KS),
        metavar="K[,K...]",
        help=f"Cut-offs (default {','.join(map(str, DEFAULT_KS))}).",
    )
    ret.add_argument(
        "--metrics",
        type=_metric_list,
        default=list(METRICS),
        metavar="NAMES",
        help=f"Comma separated, from {', '.join(METRICS)} (default: all).",
    )
    ret.add_argument(
        "--min",
        type=_threshold,
        action="append",
        default=[],
        metavar="METRIC@K=VALUE",
        help="Exit 1 if the mean is below VALUE, e.g. recall@5=0.8. Repeatable.",
    )

    faith = sub.add_parser(
        "faithfulness",
        parents=[common],
        help="Share of answer claims supported by the contexts (LLM judge).",
        description="Ask Claude to split each 'answer' into claims and check them against "
        "the record's 'contexts'. Needs the anthropic extra and an API key "
        "(ANTHROPIC_API_KEY). Every record costs one API call.",
    )
    faith.add_argument("--model", default=DEFAULT_MODEL, help=f"Default {DEFAULT_MODEL}.")
    faith.add_argument(
        "--effort", choices=EFFORTS, default=DEFAULT_EFFORT, help=f"Default {DEFAULT_EFFORT}."
    )
    faith.add_argument(
        "--workers", type=_positive, default=4, help="Parallel judge calls (default 4)."
    )
    faith.add_argument(
        "--limit", type=_positive, metavar="N", help="Only grade the first N records."
    )
    faith.add_argument("--min", type=_unit, metavar="VALUE", help="Exit 1 if the mean is below.")
    return parser


def _load(path: str) -> list[Record]:
    try:
        if path == "-":
            return parse_lines(sys.stdin, source="<stdin>")
        return load_jsonl(path)
    except OSError as exc:
        raise CliError(f"cannot read {path}: {exc.strerror or exc}") from None


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _print_retrieval(report: RetrievalReport) -> None:
    width = max(len(m) for m in report.metrics)
    print(f"{'':<{width}}  " + "  ".join(f"{'@' + str(k):>6}" for k in report.ks))
    for name in report.metrics:
        row = "  ".join(f"{report.get(name, k):>6.3f}" for k in report.ks)
        print(f"{name:<{width}}  {row}")
    line = f"\n{report.n_scored} queries scored"
    if report.skipped:
        line += f", {len(report.skipped)} skipped without relevant ids"
    print(line)


def run_retrieval(args: argparse.Namespace) -> int:
    records = _load(args.file)
    missing = [m for m, _, _ in args.min if m not in args.metrics]
    if missing:
        raise CliError(f"--min uses {missing[0]}, which --metrics leaves out")
    ks = sorted(set(args.k) | {k for _, k, _ in args.min})
    try:
        report = evaluate_retrieval(records, ks=ks, metrics=args.metrics)
    except DatasetError:  # a ValueError subclass, reported as is by main()
        raise
    except ValueError as exc:  # e.g. no query has a relevant id
        raise CliError(str(exc)) from None
    if args.json:
        _print_json(report.to_dict())
    else:
        _print_retrieval(report)
    failed = False
    for name, k, minimum in args.min:
        value = report.get(name, k)
        if value < minimum:
            print(f"FAIL {name}@{k} = {value:.3f} < {minimum}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


def _safe(text: str) -> str:
    """Escape control characters (ANSI sequences, newlines) in model or input text, so it
    cannot drive the terminal and each item stays on one line."""
    return "".join(
        ch if ch.isprintable() or ch == " " else ch.encode("unicode_escape").decode("ascii")
        for ch in text
    )


def _print_faithfulness(report: FaithfulnessReport) -> None:
    for result in report.results:
        rid = _safe(result.id)
        if result.error is not None:
            print(f"{rid}: error: {_safe(result.error)}")
        elif result.score is None:
            print(f"{rid}: no factual claims")
        else:
            supported = sum(c.supported for c in result.claims)
            print(f"{rid}: {result.score:.3f} ({supported}/{len(result.claims)} claims)")
            for claim in result.claims:
                if not claim.supported:
                    print(f"  unsupported: {_safe(claim.text)}")
    mean = "n/a" if report.mean is None else f"{report.mean:.3f}"
    extras = []
    if report.no_claims:
        extras.append(f"{len(report.no_claims)} without claims")
    if report.errors:
        extras.append(f"{len(report.errors)} failed")
    suffix = f" ({', '.join(extras)})" if extras else ""
    print(f"\nfaithfulness {mean} over {len(report.scored)} answers{suffix}")


def run_faithfulness(args: argparse.Namespace, judge_factory: Callable[..., Judge]) -> int:
    records = _load(args.file)
    if args.limit is not None:
        records = records[: args.limit]
    if not records:
        raise CliError("no records to grade")
    # Validate the input before building the client, so a bad file needs no API key.
    require_fields(records, "answer", "contexts")
    try:
        judge = judge_factory(model=args.model, effort=args.effort)
    except Exception as exc:  # missing SDK or credentials
        raise CliError(str(exc)) from None
    try:
        report = evaluate_faithfulness(records, judge, workers=args.workers)
    except JudgeConfigError as exc:
        raise CliError(f"judge failed, stopping: {exc}") from None
    if args.json:
        _print_json(report.to_dict())
    else:
        _print_faithfulness(report)
    if report.errors:
        print(f"error: {len(report.errors)} answers could not be graded", file=sys.stderr)
        return 2
    if args.min is not None and (report.mean is None or report.mean < args.min):
        print(f"FAIL faithfulness below {args.min}", file=sys.stderr)
        return 1
    return 0


def main(
    argv: list[str] | None = None, *, judge_factory: Callable[..., Judge] | None = None
) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "retrieval":
            return run_retrieval(args)
        return run_faithfulness(args, judge_factory or AnthropicJudge)
    except (CliError, DatasetError) as exc:
        print(f"rag-eval-lite: error: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        # Output piped into `head` and closed early: not an error worth a traceback.
        sys.stderr.close()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
