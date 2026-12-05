# rag-eval-lite

**Score RAG pipelines from the command line: recall@k, MRR, nDCG and LLM-judged faithfulness**

[![CI](https://github.com/GuiDobelin/rag-eval-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/GuiDobelin/rag-eval-lite/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

You changed the chunk size, the embedding model or the reranker. Did retrieval get better?
Did the answers start saying things the documents don't? `rag-eval-lite` answers both from a
plain JSON Lines file that any pipeline can write: no framework to adopt, no vector store to
plug in, and no dependencies for the retrieval metrics. Use `--min` to fail a CI job when a
change makes retrieval or grounding worse.

- **Retrieval:** hit rate, recall, precision, MRR, MAP and nDCG (binary or graded relevance)
  at any set of cut-offs.
- **Faithfulness:** Claude splits each answer into atomic claims and checks every claim
  against the retrieved contexts only; the score is the share of supported claims.

## Install

```bash
pip install "git+https://github.com/GuiDobelin/rag-eval-lite"
# with the LLM judge for faithfulness:
pip install "rag-eval-lite[anthropic] @ git+https://github.com/GuiDobelin/rag-eval-lite"
```

## Input format

One JSON object per line. Have your pipeline dump what it retrieved and answered next to
the labelled relevant chunks ([`examples/run.jsonl`](examples/run.jsonl)):

```json
{"id": "battery", "question": "Is the battery covered?",
 "retrieved": ["warranty.md#3", "battery.md#1", "warranty.md#1"],
 "relevant": {"battery.md#1": 2, "warranty.md#3": 1},
 "answer": "Yes, the battery is covered for one year.",
 "contexts": ["Wear parts are excluded unless stated otherwise.", "..."]}
```

| Field | Used by | Meaning |
|---|---|---|
| `id` | all | Unique id (string or integer); defaults to the line number |
| `question` | all | Required |
| `retrieved` | `retrieval` | Ranked chunk/document ids. Repeats only count at their first rank |
| `relevant` | `retrieval` | List of ids, or `{id: gain}` for graded relevance (nDCG uses the gains; gain 0 = not relevant). Records with no relevant id are skipped and reported |
| `answer` | `faithfulness` | The generated answer |
| `contexts` | `faithfulness` | Texts the generator saw |

Other fields are ignored, so you can keep your own metadata in the same file. Errors point to
the exact line: `run.jsonl:7: 'retrieved[2]' must be a string or an integer, got float`.

## Usage

### Retrieval metrics

```text
$ rag-eval-lite retrieval examples/run.jsonl
               @1      @3      @5     @10
hit         0.667   1.000   1.000   1.000
recall      0.500   1.000   1.000   1.000
precision   0.667   0.444   0.267   0.133
mrr         0.667   0.778   0.778   0.778
map         0.667   0.778   0.778   0.778
ndcg        0.500   0.787   0.787   0.787

3 queries scored, 1 skipped without relevant ids
```

Pick cut-offs and metrics, and gate a CI job on them (exit code 1 when a threshold is missed):

```text
$ rag-eval-lite retrieval examples/run.jsonl -k 1,3 --metrics recall,mrr --min recall@1=0.8
            @1      @3
recall   0.500   1.000
mrr      0.667   0.778

3 queries scored, 1 skipped without relevant ids
FAIL recall@1 = 0.500 < 0.8
```

`--json` prints the means and every query's scores. `-` reads the records from stdin.

| Metric | Per query, at k |
|---|---|
| `hit` | 1 if any relevant id is in the top k |
| `recall` | relevant ids found in the top k / all relevant ids |
| `precision` | relevant ids in the top k / k (missing slots count as misses) |
| `mrr` | 1 / rank of the first relevant id (0 if none in the top k) |
| `map` | average precision over min(#relevant, k) |
| `ndcg` | DCG with linear gains / ideal DCG |

### Faithfulness

```bash
export ANTHROPIC_API_KEY=...
rag-eval-lite faithfulness examples/run.jsonl --min 0.9
```

Every record costs one call to `claude-opus-5-5` (change it with `--model`, and the thinking
depth with `--effort`); `--workers` (default 4) runs calls in parallel and `--limit N` grades
only the first N records while you try it out. The output lists each answer's score and the
claims the contexts do not support. For the example file it looks like this (verdicts come from the model, so treat the numbers as illustrative):

```text
returns: 0.500 (1/2 claims)
  unsupported: Return shipping is free.
...
faithfulness 0.833 over 3 answers (1 without claims)
```

Answers without any factual claim ("I could not find this") are not scored. If the judge
fails on an answer (API error, refusal), the others are still graded, the failure is listed,
and the exit code is 2 so a CI job can't pass on partial results. An invalid API key or an
unknown `--model` stops the run at the first call instead of failing once per record.

The judge sees the question, the contexts and the answer inside separate tags and is told to
judge against the contexts only, so a claim that is true but not in the documents counts as
unsupported: that is exactly the hallucination this metric is meant to catch.

### Python

```python
from rag_eval_lite import AnthropicJudge, evaluate_faithfulness, evaluate_retrieval, load_jsonl

records = load_jsonl("examples/run.jsonl")

report = evaluate_retrieval(records, ks=[1, 5], metrics=["recall", "ndcg"])
print(report.get("recall", 5), report.skipped)  # 1.0 ['ceo']

faith = evaluate_faithfulness(records, AnthropicJudge(effort="low"), workers=8)
print(faith.mean, [r.id for r in faith.errors])
```

Any object with a `judge(question, answer, contexts) -> list[Claim]` method can replace
`AnthropicJudge`, which also accepts a preconfigured `anthropic.Anthropic` client. The
per-query functions (`recall`, `ndcg`, ...) are exported too.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

Tests run offline: the judge is replaced by a fake client.

## Ecosystem

Part of a set of small tools around [citerag](https://github.com/GuiDobelin/citerag), a self-hostable
RAG API that answers questions about your documents with verifiable citations. citerag has
its own `citerag eval` command; `rag-eval-lite` is the framework-free version for any pipeline,
plus answer faithfulness.

## License

[MIT](LICENSE)
