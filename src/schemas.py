"""Typed data structures shared across the pipeline.

Plain dataclasses are used (instead of Pydantic) to keep the dependency
surface small; they are easy to serialise with ``dataclasses.asdict`` and map
cleanly onto the SQLAlchemy tables in ``src.storage.database``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional


@dataclass
class QuestionItem:
    """A single question/answer item from a dataset."""

    id: str
    question: str
    context: str = ""
    expected_answer: str = ""
    category: str = "general"
    difficulty: str = "medium"

    @classmethod
    def from_dict(cls, raw: dict) -> "QuestionItem":
        """Build a QuestionItem from a raw JSON dict, tolerating missing keys."""
        return cls(
            id=str(raw.get("id", "")),
            question=str(raw.get("question", "")).strip(),
            context=str(raw.get("context", "")).strip(),
            expected_answer=str(raw.get("expected_answer", "")).strip(),
            category=str(raw.get("category", "general")).strip() or "general",
            difficulty=str(raw.get("difficulty", "medium")).strip() or "medium",
        )


@dataclass
class ModelResponse:
    """The raw output of a single model for a single question."""

    model_name: str
    response: str
    latency: float
    success: bool = True
    error: Optional[str] = None
    # Extra generations used by the consistency metric (excludes the primary one).
    extra_responses: List[str] = field(default_factory=list)


@dataclass
class QuestionResult:
    """A fully scored result: one model answering one question."""

    question_id: str
    model_name: str
    response: str
    latency: float
    question: str = ""
    category: str = "general"
    expected_answer: str = ""
    run_id: Optional[int] = None

    # Metric scores (None means "not computed / failed").
    faithfulness_score: Optional[float] = None
    relevancy_score: Optional[float] = None
    context_precision_score: Optional[float] = None
    length_score: Optional[float] = None
    consistency_score: Optional[float] = None
    instruction_following_score: Optional[float] = None
    cost_efficiency_score: Optional[float] = None
    overall_score: Optional[float] = None

    judge_reason: Optional[str] = None
    error: Optional[str] = None


@dataclass
class ModelSummary:
    """Aggregated metrics for one model across a whole evaluation run."""

    model_name: str
    num_questions: int = 0
    run_id: Optional[int] = None

    avg_faithfulness: Optional[float] = None
    avg_relevancy: Optional[float] = None
    avg_context_precision: Optional[float] = None
    avg_length: Optional[float] = None
    avg_consistency: Optional[float] = None
    avg_instruction_following: Optional[float] = None
    avg_latency: Optional[float] = None
    avg_cost_efficiency: Optional[float] = None
    avg_overall_score: Optional[float] = None
    overall_rank: Optional[int] = None
    num_errors: int = 0


@dataclass
class EvaluationRun:
    """Metadata describing one execution of the pipeline."""

    dataset_name: str
    num_questions: int
    models_evaluated: List[str]
    status: str = "running"
    consistency_enabled: bool = False
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    id: Optional[int] = None


@dataclass
class EvaluationResult:
    """Top-level container returned by the pipeline and stored in the DB."""

    run: EvaluationRun
    question_results: List[QuestionResult] = field(default_factory=list)
    model_summaries: List[ModelSummary] = field(default_factory=list)
