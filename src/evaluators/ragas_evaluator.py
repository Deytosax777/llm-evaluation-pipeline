"""RAGAS-based metrics: faithfulness, answer relevancy, context precision.

RAGAS defaults to OpenAI, but here it is wired to a **Groq** LLM and **Google**
embeddings so the whole project runs on free tiers. The RAGAS public API has
shifted across minor releases, so imports use fallbacks and every metric call is
isolated in its own ``try/except`` — a failure (or a missing key) degrades that
metric to ``None`` instead of breaking the run.

Note: RAGAS issues several LLM calls per metric internally, which our rate
limiter cannot throttle directly. Keep question counts modest on free tiers
(use the demo mode), or expect occasional rate-limit fallbacks to ``None``.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Optional, Tuple

from .. import config
from ..utils import AsyncRateLimiter, clamp, get_embeddings

logger = config.get_logger(__name__)

# Candidate (module, class) names per metric, newest naming first.
_METRIC_CANDIDATES: Dict[str, List[Tuple[str, str]]] = {
    "faithfulness": [("ragas.metrics", "Faithfulness")],
    "answer_relevancy": [
        ("ragas.metrics", "ResponseRelevancy"),
        ("ragas.metrics", "AnswerRelevancy"),
    ],
    "context_precision": [
        ("ragas.metrics", "LLMContextPrecisionWithReference"),
        ("ragas.metrics", "ContextPrecision"),
    ],
}


def _import_first(candidates: List[Tuple[str, str]]) -> Optional[type]:
    """Return the first importable class from a list of (module, class) names."""
    for module_path, class_name in candidates:
        try:
            module = importlib.import_module(module_path)
            return getattr(module, class_name)
        except (ImportError, AttributeError):
            continue
    return None


class RagasEvaluator:
    """Compute RAGAS metrics for a single (question, answer, context) triple."""

    def __init__(
        self,
        llm_model_id: str = config.JUDGE_MODEL_ID,
        *,
        rate_limiter: Optional[AsyncRateLimiter] = None,
    ) -> None:
        self.llm_model_id = llm_model_id
        self.rate_limiter = rate_limiter  # advisory; RAGAS manages its own calls
        self._metrics: Dict[str, Any] = {}
        self._sample_cls: Any = None
        self._ready = False
        self._setup_error: Optional[str] = None

    # -- setup --------------------------------------------------------------
    def _ensure_setup(self) -> bool:
        """Import RAGAS, wire up the LLM + embeddings and instantiate metrics."""
        if self._ready:
            return True
        if self._setup_error is not None:
            return False

        if not config.GROQ_API_KEY:
            self._setup_error = "GROQ_API_KEY not set (RAGAS LLM unavailable)"
            logger.warning(self._setup_error)
            return False

        try:
            from langchain_groq import ChatGroq
            from ragas.embeddings import LangchainEmbeddingsWrapper
            from ragas.llms import LangchainLLMWrapper

            # SingleTurnSample lives in different modules across versions.
            sample_cls = _import_first(
                [
                    ("ragas.dataset_schema", "SingleTurnSample"),
                    ("ragas", "SingleTurnSample"),
                ]
            )
            if sample_cls is None:
                raise ImportError("Could not import SingleTurnSample from ragas")
            self._sample_cls = sample_cls

            chat = ChatGroq(
                model=self.llm_model_id,
                api_key=config.GROQ_API_KEY,
                temperature=0.0,
                max_tokens=512,
                max_retries=1,
            )
            ragas_llm = LangchainLLMWrapper(chat)

            embeddings = get_embeddings()
            ragas_embeddings = (
                LangchainEmbeddingsWrapper(embeddings) if embeddings is not None else None
            )

            for key, candidates in _METRIC_CANDIDATES.items():
                metric_cls = _import_first(candidates)
                if metric_cls is None:
                    logger.warning("RAGAS metric %s not found in this version", key)
                    continue
                metric = metric_cls()
                # Inject the LLM/embeddings on whichever attributes exist.
                if hasattr(metric, "llm"):
                    metric.llm = ragas_llm
                if hasattr(metric, "embeddings") and ragas_embeddings is not None:
                    metric.embeddings = ragas_embeddings
                self._metrics[key] = metric

            if not self._metrics:
                raise RuntimeError("No RAGAS metrics could be initialised")

            self._ready = True
            logger.info("RAGAS ready with metrics: %s", list(self._metrics))
            return True
        except Exception as exc:  # noqa: BLE001
            self._setup_error = f"{type(exc).__name__}: {exc}"
            logger.warning("RAGAS unavailable: %s", self._setup_error)
            return False

    @property
    def available(self) -> bool:
        """Try to set RAGAS up and report whether it is usable."""
        return self._ensure_setup()

    # -- scoring ------------------------------------------------------------
    async def evaluate(
        self,
        question: str,
        response: str,
        context: str = "",
        expected_answer: str = "",
    ) -> Dict[str, Optional[float]]:
        """Return {faithfulness, answer_relevancy, context_precision}.

        Any metric that is unavailable, not applicable (e.g. faithfulness with
        no context) or that errors out is returned as ``None``.
        """
        empty: Dict[str, Optional[float]] = {
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
        }
        if not response or not response.strip():
            return empty
        if not self._ensure_setup():
            return empty

        contexts = [context] if context and context.strip() else []
        sample = self._sample_cls(
            user_input=question,
            response=response,
            retrieved_contexts=contexts or [""],
            reference=expected_answer or "",
        )

        # Metrics that don't make sense without their inputs are skipped.
        skip = set()
        if not contexts:
            skip.update({"faithfulness", "context_precision"})
        if not (expected_answer and expected_answer.strip()):
            skip.add("context_precision")

        results: Dict[str, Optional[float]] = dict(empty)
        for key, metric in self._metrics.items():
            if key in skip:
                continue
            try:
                score = await metric.single_turn_ascore(sample)
                results[key] = clamp(float(score)) if score is not None else None
            except Exception as exc:  # noqa: BLE001 - per-metric isolation
                logger.warning("RAGAS %s failed: %s", key, exc)
                results[key] = None
        return results
