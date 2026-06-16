"""Turn evaluation results into pandas DataFrames and CSV files.

The DataFrame builders here are shared by both the CSV export and the Streamlit
dashboard, so the table the user sees on screen is exactly what gets exported.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from .. import config
from ..schemas import EvaluationResult

logger = config.get_logger(__name__)

# Column order for the per-question results table.
RESULT_COLUMNS = [
    "run_id",
    "question_id",
    "category",
    "model_name",
    "response",
    "expected_answer",
    "latency",
    "faithfulness_score",
    "relevancy_score",
    "context_precision_score",
    "length_score",
    "consistency_score",
    "instruction_following_score",
    "cost_efficiency_score",
    "overall_score",
    "judge_reason",
    "error",
]

SUMMARY_COLUMNS = [
    "overall_rank",
    "model_name",
    "avg_overall_score",
    "avg_faithfulness",
    "avg_relevancy",
    "avg_context_precision",
    "avg_instruction_following",
    "avg_length",
    "avg_consistency",
    "avg_latency",
    "avg_cost_efficiency",
    "num_questions",
    "num_errors",
]


def results_to_dataframe(result: EvaluationResult) -> pd.DataFrame:
    """One row per (question, model) scored result."""
    rows = []
    for qr in result.question_results:
        rows.append(
            {
                "run_id": qr.run_id,
                "question_id": qr.question_id,
                "question": qr.question,
                "category": qr.category,
                "model_name": qr.model_name,
                "response": qr.response,
                "expected_answer": qr.expected_answer,
                "latency": qr.latency,
                "faithfulness_score": qr.faithfulness_score,
                "relevancy_score": qr.relevancy_score,
                "context_precision_score": qr.context_precision_score,
                "length_score": qr.length_score,
                "consistency_score": qr.consistency_score,
                "instruction_following_score": qr.instruction_following_score,
                "cost_efficiency_score": qr.cost_efficiency_score,
                "overall_score": qr.overall_score,
                "judge_reason": qr.judge_reason,
                "error": qr.error,
            }
        )
    df = pd.DataFrame(rows)
    # Keep a stable, friendly column order (plus 'question' up front if present).
    ordered = [c for c in RESULT_COLUMNS if c in df.columns]
    if "question" in df.columns:
        ordered.insert(2, "question")
    return df[ordered] if not df.empty else df


def summaries_to_dataframe(result: EvaluationResult) -> pd.DataFrame:
    """One row per model with aggregated metrics, sorted by rank."""
    rows = []
    for s in result.model_summaries:
        rows.append(
            {
                "overall_rank": s.overall_rank,
                "model_name": s.model_name,
                "avg_overall_score": s.avg_overall_score,
                "avg_faithfulness": s.avg_faithfulness,
                "avg_relevancy": s.avg_relevancy,
                "avg_context_precision": s.avg_context_precision,
                "avg_instruction_following": s.avg_instruction_following,
                "avg_length": s.avg_length,
                "avg_consistency": s.avg_consistency,
                "avg_latency": s.avg_latency,
                "avg_cost_efficiency": s.avg_cost_efficiency,
                "num_questions": s.num_questions,
                "num_errors": s.num_errors,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[[c for c in SUMMARY_COLUMNS if c in df.columns]]
    return df.sort_values("overall_rank", na_position="last").reset_index(drop=True)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Encode a DataFrame as UTF-8 CSV bytes (for Streamlit download buttons)."""
    return df.to_csv(index=False).encode("utf-8-sig")


def _timestamped(name: str, run_id: Optional[int], suffix: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_part = f"run{run_id}_" if run_id is not None else ""
    return config.RESULTS_DIR / f"{run_part}{name}_{stamp}.{suffix}"


def export_results_csv(
    result: EvaluationResult, path: Optional[Path] = None
) -> Path:
    """Write the per-question results to a CSV file and return its path."""
    path = path or _timestamped("results", result.run.id, "csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    results_to_dataframe(result).to_csv(path, index=False, encoding="utf-8-sig")
    logger.info("Wrote results CSV: %s", path)
    return path


def export_summary_csv(
    result: EvaluationResult, path: Optional[Path] = None
) -> Path:
    """Write the per-model summary to a CSV file and return its path."""
    path = path or _timestamped("summary", result.run.id, "csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    summaries_to_dataframe(result).to_csv(path, index=False, encoding="utf-8-sig")
    logger.info("Wrote summary CSV: %s", path)
    return path
