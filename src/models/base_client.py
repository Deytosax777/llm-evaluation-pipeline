"""Base class for provider chat clients.

The base class owns everything that is provider-agnostic: building LangChain
messages, enforcing the shared rate limit, retrying with exponential backoff,
applying a per-request timeout and measuring latency. Subclasses only have to
build the concrete LangChain chat model in :meth:`_build_llm`.
"""

from __future__ import annotations

import abc
import time
from typing import Any, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from .. import config
from ..schemas import ModelResponse
from ..utils import AsyncRateLimiter, async_retry

logger = config.get_logger(__name__)


class BaseLLMClient(abc.ABC):
    """Async chat client wrapping a single LangChain chat model."""

    provider: str = "base"

    def __init__(
        self,
        name: str,
        model_id: str,
        rate_limiter: AsyncRateLimiter,
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
        timeout: float = config.REQUEST_TIMEOUT,
        max_retries: int = config.MAX_RETRIES,
        system_prompt: str = config.EVAL_SYSTEM_PROMPT,
    ) -> None:
        self.name = name
        self.model_id = model_id
        self.rate_limiter = rate_limiter
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.system_prompt = system_prompt
        self._llm: Any = None  # built lazily on first use

    # -- to be implemented by subclasses ------------------------------------
    @abc.abstractmethod
    def _build_llm(self) -> Any:
        """Construct and return the underlying LangChain chat model."""

    # -- internal helpers ---------------------------------------------------
    @property
    def llm(self) -> Any:
        """Lazily build the chat model so import never requires API keys."""
        if self._llm is None:
            self._llm = self._build_llm()
        return self._llm

    def _build_messages(self, system_prompt: str, prompt: str) -> List[Any]:
        return [SystemMessage(content=system_prompt), HumanMessage(content=prompt)]

    async def _ainvoke(self, messages: List[Any]) -> str:
        """Call the model and return its text content."""
        result = await self.llm.ainvoke(messages)
        content = getattr(result, "content", result)
        if isinstance(content, list):  # some providers return content parts
            content = " ".join(str(part) for part in content)
        return str(content)

    # -- public API ---------------------------------------------------------
    async def generate(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> ModelResponse:
        """Generate one response, returning a ModelResponse (never raises).

        Latency reflects the duration of the successful network call only,
        excluding any rate-limit wait or retry backoff.
        """
        sys_prompt = system_prompt if system_prompt is not None else self.system_prompt
        messages = self._build_messages(sys_prompt, prompt)

        async def _call() -> tuple[str, float]:
            await self.rate_limiter.acquire()
            start = time.perf_counter()
            text = await self._ainvoke(messages)
            latency = time.perf_counter() - start
            return text, latency

        try:
            text, latency = await async_retry(
                _call,
                max_retries=self.max_retries,
                timeout=self.timeout,
                label=f"{self.name} generate",
            )
            return ModelResponse(
                model_name=self.name,
                response=text.strip(),
                latency=round(latency, 3),
                success=True,
            )
        except Exception as exc:  # noqa: BLE001 - report, never crash the run
            logger.error("%s failed after %s retries: %s", self.name, self.max_retries, exc)
            return ModelResponse(
                model_name=self.name,
                response="",
                latency=0.0,
                success=False,
                error=f"{type(exc).__name__}: {exc}",
            )
