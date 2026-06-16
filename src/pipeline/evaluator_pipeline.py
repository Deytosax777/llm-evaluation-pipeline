"""End-to-end evaluation pipeline.

For every question the pipeline:

1. runs all selected models in parallel (``ModelRunner``);
2. scores each answer with the custom metrics, the LLM-as-judge and RAGAS;
3. aggregates per-model summaries and ranks the models;
4. persists the run to SQLite.

It exposes optional ``on_progress``/``on_log`` callbacks so a UI (Streamlit) or
the CLI can show live progress, and a ``run_sync`` helper for non-async callers.
"""

from __future__ import annotations

import asyncio
from typing import Callable, List, Optional

from .. import config
from ..evaluators import CustomEvaluator, LLMJudge, RagasEvaluator
from ..models.model_runner import CONSISTENCY_RUNS, ModelRunner
from ..schemas import (
    EvaluationResult,
    EvaluationRun,
    ModelResponse,
    ModelSummary,
    QuestionItem,
    QuestionResult,
)
from ..storage import Database
from ..utils import AsyncRateLimiter, safe_mean
from .batch_processor import BatchProcessor

logger = config.get_logger(__name__)

ProgressCallback = Callable[[float, str], None]
LogCallback = Callable[[str], None]


class EvaluationPipeline:
    """Coordinate model execution, scoring, aggregation and persistence.

    A pipeline instance owns event-loop-bound rate limiters and is intended to
    run a single evaluation; create a fresh instance per run (the Streamlit UI
    does this on every "Run Evaluation" click).
    """

    def __init__(
        self,
        model_names: Optional[List[str]] = None,
        *,
        use_consistency: bool = False,
        use_ragas: bool = True,
        temperature: float = 0.7,
        batch_size: int = config.EVALUATION_BATCH_SIZE,
        db: Optional[Database] = None,
    ) -> None:
        self.model_names = model_names
        self.use_consistency = use_consistency
        self.use_ragas = use_ragas

        # One rate limiter per provider, shared by the runner, judge and RAGAS
        # so the per-provider RPM budget is global within this run/event loop.
        providers = set()
        for name in model_names or list(config.MODELS_CONFIG.keys()):
            cfg = config.MODELS_CONFIG.get(name)
            if cfg:
                providers.add(cfg["provider"])
        if config.GROQ_API_KEY:
            providers.add("groq")  # judge + RAGAS run on Groq
        self._limiters = {
            provider: AsyncRateLimiter(config.PROVIDER_RPM.get(provider, 30))
            for provider in providers
        }

        self.runner = ModelRunner(
            model_names, temperature=temperature, rate_limiters=self._limiters
        )
        self.custom = CustomEvaluator()
        self.judge = LLMJudge(rate_limiter=self._limiters.get("groq"))
        self.ragas: Optional[RagasEvaluator] = (
            RagasEvaluator(rate_limiter=self._limiters.get("groq"))
            if use_ragas
            else None
        )
        self.batch = BatchProcessor(batch_size=batch_size)
        self.db = db if db is not None else Database()

    # -- main entry points --------------------------------------------------
    async def run(
        self,
        questions: List[QuestionItem],
        dataset_name: str,
        *,
        on_progress: Optional[ProgressCallback] = None,
        on_log: Optional[LogCallback] = None,
        save: bool = True,
    ) -> EvaluationResult:
        """Evaluate *questions* and return a populated EvaluationResult."""
        total = len(questions)
        if total == 0:
            raise ValueError("No questions to evaluate.")

        def log(message: str) -> None:
            logger.info(message)
            if on_log is not None:
                on_log(message)

        def progress(fraction: float, message: str) -> None:
            if on_progress is not None:
                on_progress(max(0.0, min(1.0, fraction)), message)

        active = self.runner.active_model_names
        if not active:
            log("WARNING: no models available - check your API keys in .env.")
        else:
            log(f"Evaluating {total} question(s) | models: {', '.join(active)}")
        if self.use_ragas and self.ragas is not None:
            log(
                "RAGAS metrics: "
                + ("enabled" if self.ragas.available else "unavailable (skipped)")
            )
        if self.use_consistency:
            log(
                f"Consistency test ON: {CONSISTENCY_RUNS} generations per model "
                "per question (this is slower)."
            )
        progress(0.0, "Starting evaluation...")

        async def handle(question: QuestionItem, index: int) -> List[QuestionResult]:
            progress(index / total, f"Question {index + 1}/{total}: {question.id}")
            log(f"[{question.id}] {question.question[:70]}")
            responses = await self.runner.run_all_models(
                question, with_consistency=self.use_consistency
            )
            scored = [await self._score_response(question, r, log) for r in responses]
            progress((index + 1) / total, f"Finished {index + 1}/{total}")
            return scored

        nested = await self.batch.process(questions, handle)
        question_results: List[QuestionResult] = [qr for batch in nested for qr in batch]

        model_names = sorted({qr.model_name for qr in question_results})
        summaries = self._aggregate(question_results, model_names)

        run_meta = EvaluationRun(
            dataset_name=dataset_name,
            num_questions=total,
            models_evaluated=model_names,
            status="completed",
            consistency_enabled=self.use_consistency,
        )
        result = EvaluationResult(
            run=run_meta,
            question_results=question_results,
            model_summaries=summaries,
        )

        if save and self.db is not None:
            try:
                self.db.save_evaluation(result)
                log(f"Saved run #{result.run.id} to database.")
            except Exception as exc:  # noqa: BLE001
                log(f"WARNING: could not save run to database: {exc}")

        progress(1.0, "Evaluation complete.")
        return result

    def run_sync(self, *args, **kwargs) -> EvaluationResult:
        """Synchronous wrapper around :meth:`run` for CLI / Streamlit callers."""
        return asyncio.run(self.run(*args, **kwargs))

    # -- scoring ------------------------------------------------------------
    async def _score_response(
        self, question: QuestionItem, resp: ModelResponse, log: LogCallback
    ) -> QuestionResult:
        """Apply every metric to a single model response."""
        qr = QuestionResult(
            question_id=question.id,
            model_name=resp.model_name,
            response=resp.response,
            latency=resp.latency,
            question=question.question,
            category=question.category,
            expected_answer=question.expected_answer,
        )

        if not resp.success:
            qr.error = resp.error
            log(f"  - {resp.model_name}: ERROR ({resp.error})")
            return qr

        # Custom: length & (optional) consistency.
        qr.length_score = self.custom.length_score(resp.response)
        if self.use_consistency:
            qr.consistency_score = self.custom.consistency_score(
                [resp.response, *resp.extra_responses]
            )

        # Instruction following via regex + LLM judge.
        try:
            following, reason = await self.judge.evaluate(resp.response)
            qr.instruction_following_score = following
            qr.judge_reason = reason
        except Exception as exc:  # noqa: BLE001
            log(f"  - judge failed for {resp.model_name}: {exc}")

        # RAGAS faithfulness / relevancy / context precision.
        if self.use_ragas and self.ragas is not None:
            try:
                ragas_scores = await self.ragas.evaluate(
                    question.question,
                    resp.response,
                    question.context,
                    question.expected_answer,
                )
                qr.faithfulness_score = ragas_scores.get("faithfulness")
                qr.relevancy_score = ragas_scores.get("answer_relevancy")
                qr.context_precision_score = ragas_scores.get("context_precision")
            except Exception as exc:  # noqa: BLE001
                log(f"  - RAGAS failed for {resp.model_name}: {exc}")

        # Composite scores.
        qr.overall_score = self.custom.overall_score(
            {
                "faithfulness_score": qr.faithfulness_score,
                "relevancy_score": qr.relevancy_score,
                "instruction_following_score": qr.instruction_following_score,
                "length_score": qr.length_score,
                "consistency_score": qr.consistency_score,
            }
        )
        qr.cost_efficiency_score = self.custom.cost_efficiency_score(
            qr.overall_score, resp.latency
        )

        overall_txt = (
            f"{qr.overall_score:.3f}" if qr.overall_score is not None else "n/a"
        )
        log(f"  - {resp.model_name}: overall={overall_txt} latency={resp.latency}s")
        return qr

    # -- aggregation --------------------------------------------------------
    @staticmethod
    def _aggregate(
        question_results: List[QuestionResult], model_names: List[str]
    ) -> List[ModelSummary]:
        """Build per-model summaries and assign an overall rank."""
        summaries: List[ModelSummary] = []
        for name in model_names:
            rows = [qr for qr in question_results if qr.model_name == name]
            errors = [qr for qr in rows if qr.error]
            summaries.append(
                ModelSummary(
                    model_name=name,
                    num_questions=len(rows),
                    num_errors=len(errors),
                    avg_faithfulness=safe_mean([r.faithfulness_score for r in rows]),
                    avg_relevancy=safe_mean([r.relevancy_score for r in rows]),
                    avg_context_precision=safe_mean(
                        [r.context_precision_score for r in rows]
                    ),
                    avg_length=safe_mean([r.length_score for r in rows]),
                    avg_consistency=safe_mean([r.consistency_score for r in rows]),
                    avg_instruction_following=safe_mean(
                        [r.instruction_following_score for r in rows]
                    ),
                    avg_latency=safe_mean([r.latency for r in rows if not r.error]),
                    avg_cost_efficiency=safe_mean(
                        [r.cost_efficiency_score for r in rows]
                    ),
                    avg_overall_score=safe_mean([r.overall_score for r in rows]),
                )
            )

        # Rank by overall score (models without a score sort last).
        ranked = sorted(
            summaries,
            key=lambda s: (s.avg_overall_score is None, -(s.avg_overall_score or 0.0)),
        )
        for rank, summary in enumerate(ranked, start=1):
            summary.overall_rank = rank
        return summaries
