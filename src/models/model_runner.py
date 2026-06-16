"""Parallel async execution of all models for a single question.

``ModelRunner`` fans every question out to all selected models concurrently
with :func:`asyncio.gather`. Each provider has its own shared rate limiter, so
the global requests-per-minute budget is respected even though calls run in
parallel. When the consistency test is enabled each model is queried three
times so downstream metrics can measure answer stability.
"""

from __future__ import annotations

import asyncio
from typing import Dict, List, Optional, Type

from .. import config
from ..schemas import ModelResponse, QuestionItem
from ..utils import AsyncRateLimiter
from .base_client import BaseLLMClient
from .gemini_client import GeminiClient
from .groq_client import GroqClient

logger = config.get_logger(__name__)

# Provider -> client class registry.
_PROVIDER_CLIENTS: Dict[str, Type[BaseLLMClient]] = {
    "groq": GroqClient,
    "google": GeminiClient,
}

CONSISTENCY_RUNS = 3  # number of generations per model when consistency is on


class ModelRunner:
    """Build clients for the selected models and run them concurrently."""

    def __init__(
        self,
        model_names: Optional[List[str]] = None,
        *,
        temperature: float = 0.7,
        timeout: float = config.REQUEST_TIMEOUT,
        max_retries: int = config.MAX_RETRIES,
        rate_limiters: Optional[Dict[str, AsyncRateLimiter]] = None,
    ) -> None:
        selected = model_names or list(config.MODELS_CONFIG.keys())
        self.clients: Dict[str, BaseLLMClient] = {}
        self.unavailable: Dict[str, str] = {}
        # Limiters may be injected so the judge/RAGAS share one budget per
        # provider within a single event loop; otherwise they are created here.
        self._rate_limiters: Dict[str, AsyncRateLimiter] = dict(rate_limiters or {})

        for name in selected:
            cfg = config.MODELS_CONFIG.get(name)
            if cfg is None:
                self.unavailable[name] = f"Unknown model '{name}'"
                continue
            provider = cfg["provider"]
            client_cls = _PROVIDER_CLIENTS.get(provider)
            if client_cls is None:
                self.unavailable[name] = f"No client for provider '{provider}'"
                continue
            if not config.has_provider_key(provider):
                self.unavailable[name] = f"Missing API key for provider '{provider}'"
                continue
            self.clients[name] = client_cls(
                name=name,
                model_id=cfg["model_id"],
                rate_limiter=self._get_limiter(provider),
                temperature=temperature,
                timeout=timeout,
                max_retries=max_retries,
            )

        if self.unavailable:
            logger.warning("Models skipped: %s", self.unavailable)

    # -- setup helpers ------------------------------------------------------
    def _get_limiter(self, provider: str) -> AsyncRateLimiter:
        if provider not in self._rate_limiters:
            rpm = config.PROVIDER_RPM.get(provider, 30)
            self._rate_limiters[provider] = AsyncRateLimiter(rpm)
        return self._rate_limiters[provider]

    @property
    def active_model_names(self) -> List[str]:
        """Names of the models that were successfully initialised."""
        return list(self.clients.keys())

    def build_prompt(self, question: QuestionItem) -> str:
        """Render the evaluation prompt for a question (shared by all models)."""
        context = question.context.strip() or "(no context provided)"
        return config.EVAL_PROMPT_TEMPLATE.format(
            instruction=config.EVAL_INSTRUCTION,
            context=context,
            question=question.question,
        )

    # -- execution ----------------------------------------------------------
    async def _run_model(
        self, client: BaseLLMClient, prompt: str, num_runs: int
    ) -> ModelResponse:
        """Run one model ``num_runs`` times; return the primary ModelResponse.

        Extra successful generations are stored in ``extra_responses`` for the
        consistency metric.
        """
        responses = await asyncio.gather(
            *[client.generate(prompt) for _ in range(num_runs)]
        )
        successful = [r for r in responses if r.success]
        if not successful:
            return responses[0]  # propagate the (failed) response + error
        primary = successful[0]
        primary.extra_responses = [r.response for r in successful[1:]]
        return primary

    async def run_all_models(
        self, question: QuestionItem, with_consistency: bool = False
    ) -> List[ModelResponse]:
        """Run every selected model on *question*, concurrently."""
        num_runs = CONSISTENCY_RUNS if with_consistency else 1
        prompt = self.build_prompt(question)

        tasks = [
            self._run_model(client, prompt, num_runs)
            for client in self.clients.values()
        ]
        results: List[ModelResponse] = list(await asyncio.gather(*tasks)) if tasks else []

        # Surface configured-but-unavailable models as explicit error rows.
        for name, reason in self.unavailable.items():
            results.append(
                ModelResponse(
                    model_name=name,
                    response="",
                    latency=0.0,
                    success=False,
                    error=reason,
                )
            )
        return results
