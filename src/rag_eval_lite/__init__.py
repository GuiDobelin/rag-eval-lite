"""Score RAG pipelines: recall@k, MRR, nDCG and LLM-judged faithfulness."""

from rag_eval_lite.dataset import DatasetError, Record, load_jsonl, parse_lines, parse_record
from rag_eval_lite.faithfulness import (
    AnthropicJudge,
    Claim,
    FaithfulnessReport,
    FaithfulnessResult,
    Judge,
    JudgeConfigError,
    JudgeError,
    evaluate_faithfulness,
)
from rag_eval_lite.metrics import (
    METRICS,
    average_precision,
    hit_rate,
    ndcg,
    precision,
    recall,
    reciprocal_rank,
)
from rag_eval_lite.retrieval import QueryScores, RetrievalReport, evaluate_retrieval

__version__ = "0.1.0"

__all__ = [
    "METRICS",
    "AnthropicJudge",
    "Claim",
    "DatasetError",
    "FaithfulnessReport",
    "FaithfulnessResult",
    "Judge",
    "JudgeConfigError",
    "JudgeError",
    "QueryScores",
    "Record",
    "RetrievalReport",
    "average_precision",
    "evaluate_faithfulness",
    "evaluate_retrieval",
    "hit_rate",
    "load_jsonl",
    "ndcg",
    "parse_lines",
    "parse_record",
    "precision",
    "recall",
    "reciprocal_rank",
]
