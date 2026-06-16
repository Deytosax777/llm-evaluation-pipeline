"""SQLite persistence with SQLAlchemy.

Three tables mirror the dataclasses in ``src.schemas``:

* ``evaluation_runs``   - one row per pipeline execution
* ``question_results``  - one row per (question, model) scored result
* ``model_summaries``   - one aggregated row per model per run

The :class:`Database` class exposes high-level save/load/list helpers that take
and return the project dataclasses, so the rest of the code never touches ORM
objects directly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from sqlalchemy import (
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    delete,
    select,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

from .. import config
from ..schemas import EvaluationResult, EvaluationRun, ModelSummary, QuestionResult

logger = config.get_logger(__name__)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class RunRow(Base):
    __tablename__ = "evaluation_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[str] = mapped_column(String(32))
    dataset_name: Mapped[str] = mapped_column(String(128))
    num_questions: Mapped[int] = mapped_column(Integer)
    models_evaluated: Mapped[str] = mapped_column(Text)  # JSON-encoded list
    status: Mapped[str] = mapped_column(String(32), default="completed")
    consistency_enabled: Mapped[int] = mapped_column(Integer, default=0)

    questions: Mapped[List["QuestionRow"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    summaries: Mapped[List["SummaryRow"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class QuestionRow(Base):
    __tablename__ = "question_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("evaluation_runs.id"))
    question_id: Mapped[str] = mapped_column(String(64))
    question: Mapped[str] = mapped_column(Text, default="")
    category: Mapped[str] = mapped_column(String(64), default="general")
    expected_answer: Mapped[str] = mapped_column(Text, default="")
    model_name: Mapped[str] = mapped_column(String(64))
    response: Mapped[str] = mapped_column(Text, default="")
    latency: Mapped[float] = mapped_column(Float, default=0.0)

    faithfulness_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    relevancy_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    context_precision_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    length_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    consistency_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    instruction_following_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    cost_efficiency_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    overall_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    judge_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    run: Mapped["RunRow"] = relationship(back_populates="questions")


class SummaryRow(Base):
    __tablename__ = "model_summaries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("evaluation_runs.id"))
    model_name: Mapped[str] = mapped_column(String(64))
    num_questions: Mapped[int] = mapped_column(Integer, default=0)
    num_errors: Mapped[int] = mapped_column(Integer, default=0)

    avg_faithfulness: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_relevancy: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_context_precision: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_length: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_consistency: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_instruction_following: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_latency: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_cost_efficiency: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_overall_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    overall_rank: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    run: Mapped["RunRow"] = relationship(back_populates="summaries")


class Database:
    """High-level access to the SQLite results database."""

    def __init__(self, db_path: Path | str = config.DB_PATH) -> None:
        self.db_path = Path(db_path)
        url = f"sqlite:///{self.db_path.as_posix()}"
        self.engine = create_engine(
            url, future=True, connect_args={"check_same_thread": False}
        )
        self._Session = sessionmaker(bind=self.engine, future=True)
        Base.metadata.create_all(self.engine)
        logger.info("Database ready at %s", self.db_path)

    # -- write --------------------------------------------------------------
    def save_evaluation(self, result: EvaluationResult) -> int:
        """Persist a full EvaluationResult; returns the new run id."""
        with self._Session.begin() as session:
            run_row = RunRow(
                timestamp=result.run.timestamp,
                dataset_name=result.run.dataset_name,
                num_questions=result.run.num_questions,
                models_evaluated=json.dumps(result.run.models_evaluated),
                status=result.run.status,
                consistency_enabled=int(result.run.consistency_enabled),
            )
            session.add(run_row)
            session.flush()  # assigns run_row.id

            for qr in result.question_results:
                session.add(self._question_to_row(run_row.id, qr))
            for summary in result.model_summaries:
                session.add(self._summary_to_row(run_row.id, summary))

            run_id = run_row.id

        # Reflect the assigned id back onto the in-memory dataclasses.
        result.run.id = run_id
        for qr in result.question_results:
            qr.run_id = run_id
        for summary in result.model_summaries:
            summary.run_id = run_id
        logger.info("Saved evaluation run #%s", run_id)
        return run_id

    # -- read ---------------------------------------------------------------
    def list_runs(self) -> List[dict]:
        """Return lightweight metadata for every run (newest first)."""
        with self._Session() as session:
            runs = session.scalars(
                select(RunRow).order_by(RunRow.id.desc())
            ).all()
            out: List[dict] = []
            for run in runs:
                best = session.scalars(
                    select(SummaryRow).where(
                        SummaryRow.run_id == run.id, SummaryRow.overall_rank == 1
                    )
                ).first()
                out.append(
                    {
                        "id": run.id,
                        "timestamp": run.timestamp,
                        "dataset_name": run.dataset_name,
                        "num_questions": run.num_questions,
                        "models": json.loads(run.models_evaluated),
                        "status": run.status,
                        "consistency": bool(run.consistency_enabled),
                        "best_model": best.model_name if best else None,
                        "best_score": best.avg_overall_score if best else None,
                    }
                )
            return out

    def get_run(self, run_id: int) -> Optional[EvaluationResult]:
        """Reconstruct a full EvaluationResult from the database."""
        with self._Session() as session:
            run = session.get(RunRow, run_id)
            if run is None:
                return None
            evaluation_run = EvaluationRun(
                id=run.id,
                timestamp=run.timestamp,
                dataset_name=run.dataset_name,
                num_questions=run.num_questions,
                models_evaluated=json.loads(run.models_evaluated),
                status=run.status,
                consistency_enabled=bool(run.consistency_enabled),
            )
            questions = [self._row_to_question(r) for r in run.questions]
            summaries = [self._row_to_summary(r) for r in run.summaries]
            summaries.sort(key=lambda s: (s.overall_rank or 1_000))
            return EvaluationResult(
                run=evaluation_run,
                question_results=questions,
                model_summaries=summaries,
            )

    def delete_run(self, run_id: int) -> bool:
        """Delete a run and its children. Returns True if a row was removed."""
        with self._Session.begin() as session:
            run = session.get(RunRow, run_id)
            if run is None:
                return False
            session.delete(run)
            return True

    def clear_all(self) -> None:
        """Delete every stored run (used by tests / a reset button)."""
        with self._Session.begin() as session:
            session.execute(delete(QuestionRow))
            session.execute(delete(SummaryRow))
            session.execute(delete(RunRow))

    # -- mappers ------------------------------------------------------------
    @staticmethod
    def _question_to_row(run_id: int, qr: QuestionResult) -> QuestionRow:
        return QuestionRow(
            run_id=run_id,
            question_id=qr.question_id,
            question=qr.question,
            category=qr.category,
            expected_answer=qr.expected_answer,
            model_name=qr.model_name,
            response=qr.response,
            latency=qr.latency,
            faithfulness_score=qr.faithfulness_score,
            relevancy_score=qr.relevancy_score,
            context_precision_score=qr.context_precision_score,
            length_score=qr.length_score,
            consistency_score=qr.consistency_score,
            instruction_following_score=qr.instruction_following_score,
            cost_efficiency_score=qr.cost_efficiency_score,
            overall_score=qr.overall_score,
            judge_reason=qr.judge_reason,
            error=qr.error,
        )

    @staticmethod
    def _row_to_question(row: QuestionRow) -> QuestionResult:
        return QuestionResult(
            run_id=row.run_id,
            question_id=row.question_id,
            question=row.question,
            category=row.category,
            expected_answer=row.expected_answer,
            model_name=row.model_name,
            response=row.response,
            latency=row.latency,
            faithfulness_score=row.faithfulness_score,
            relevancy_score=row.relevancy_score,
            context_precision_score=row.context_precision_score,
            length_score=row.length_score,
            consistency_score=row.consistency_score,
            instruction_following_score=row.instruction_following_score,
            cost_efficiency_score=row.cost_efficiency_score,
            overall_score=row.overall_score,
            judge_reason=row.judge_reason,
            error=row.error,
        )

    @staticmethod
    def _summary_to_row(run_id: int, s: ModelSummary) -> SummaryRow:
        return SummaryRow(
            run_id=run_id,
            model_name=s.model_name,
            num_questions=s.num_questions,
            num_errors=s.num_errors,
            avg_faithfulness=s.avg_faithfulness,
            avg_relevancy=s.avg_relevancy,
            avg_context_precision=s.avg_context_precision,
            avg_length=s.avg_length,
            avg_consistency=s.avg_consistency,
            avg_instruction_following=s.avg_instruction_following,
            avg_latency=s.avg_latency,
            avg_cost_efficiency=s.avg_cost_efficiency,
            avg_overall_score=s.avg_overall_score,
            overall_rank=s.overall_rank,
        )

    @staticmethod
    def _row_to_summary(row: SummaryRow) -> ModelSummary:
        return ModelSummary(
            run_id=row.run_id,
            model_name=row.model_name,
            num_questions=row.num_questions,
            num_errors=row.num_errors,
            avg_faithfulness=row.avg_faithfulness,
            avg_relevancy=row.avg_relevancy,
            avg_context_precision=row.avg_context_precision,
            avg_length=row.avg_length,
            avg_consistency=row.avg_consistency,
            avg_instruction_following=row.avg_instruction_following,
            avg_latency=row.avg_latency,
            avg_cost_efficiency=row.avg_cost_efficiency,
            avg_overall_score=row.avg_overall_score,
            overall_rank=row.overall_rank,
        )
