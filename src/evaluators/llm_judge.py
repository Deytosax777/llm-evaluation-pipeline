"""LLM-as-judge for the instruction-following metric.

Two complementary signals are combined:

1. A deterministic **regex/heuristic** check of the requested output format
   (sentence count, absence of bullet lists / headings).
2. An **LLM judge** (a Groq model) that reads the instruction and the response
   and returns a calibrated 0.0-1.0 score with a short justification.

The judge score is weighted more heavily; if the judge is unavailable (no key,
timeout, unparsable output) the metric degrades gracefully to the regex score.
"""

from __future__ import annotations

import re
from typing import Any, Optional, Tuple

from langchain_core.messages import HumanMessage

from .. import config
from ..utils import AsyncRateLimiter, async_retry, clamp, extract_json

logger = config.get_logger(__name__)

JUDGE_WEIGHT = 0.7
REGEX_WEIGHT = 0.3


class LLMJudge:
    """Evaluate whether a response followed the requested instructions/format."""

    def __init__(
        self,
        model_id: str = config.JUDGE_MODEL_ID,
        *,
        rate_limiter: Optional[AsyncRateLimiter] = None,
        timeout: float = config.REQUEST_TIMEOUT,
        max_retries: int = config.MAX_RETRIES,
    ) -> None:
        self.model_id = model_id
        self.timeout = timeout
        self.max_retries = max_retries
        self.rate_limiter = rate_limiter or AsyncRateLimiter(
            config.PROVIDER_RPM.get("groq", 30)
        )
        self._llm: Any = None

    @property
    def available(self) -> bool:
        """True if the judge has the API key it needs to run."""
        return bool(config.GROQ_API_KEY)

    @property
    def llm(self) -> Any:
        if self._llm is None:
            from langchain_groq import ChatGroq

            self._llm = ChatGroq(
                model=self.model_id,
                api_key=config.GROQ_API_KEY,
                temperature=0.0,  # deterministic judging
                max_tokens=256,
                timeout=self.timeout,
                max_retries=0,
            )
        return self._llm

    # -- heuristic check ----------------------------------------------------
    @staticmethod
    def regex_format_score(response: str) -> float:
        """Heuristic 0-1 score for adherence to the expected output format."""
        text = response.strip()
        if not text:
            return 0.0
        sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
        n = len(sentences)
        if 2 <= n <= 4:
            sentence_score = 1.0
        elif n == 1:
            sentence_score = 0.5
        elif n in (5, 6):
            sentence_score = 0.7
        else:
            sentence_score = 0.3

        penalty = 0.0
        if re.search(r"(?m)^\s*([-*•]|\d+\.)\s+", text):  # bullet/numbered list
            penalty += 0.3
        if re.search(r"(?m)^\s*#", text):  # markdown heading
            penalty += 0.2
        return clamp(sentence_score - penalty)

    # -- LLM judge ----------------------------------------------------------
    async def _judge_llm(
        self, instruction: str, response: str, expected_format: str
    ) -> Tuple[Optional[float], Optional[str]]:
        prompt = config.JUDGE_PROMPT.format(
            instruction=instruction,
            response=response,
            expected_format=expected_format,
        )

        async def _call() -> str:
            await self.rate_limiter.acquire()
            result = await self.llm.ainvoke([HumanMessage(content=prompt)])
            return str(getattr(result, "content", result))

        try:
            raw = await async_retry(
                _call,
                max_retries=self.max_retries,
                timeout=self.timeout,
                label="llm-judge",
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM judge call failed: %s", exc)
            return None, None

        parsed = extract_json(raw)
        if not parsed or "score" not in parsed:
            logger.warning("LLM judge returned unparsable output: %r", raw[:120])
            return None, None
        try:
            score = clamp(float(parsed["score"]))
        except (TypeError, ValueError):
            return None, None
        reason = str(parsed.get("reason", "")).strip() or None
        return score, reason

    # -- public API ---------------------------------------------------------
    async def evaluate(
        self,
        response: str,
        instruction: str = config.EVAL_INSTRUCTION,
        expected_format: str = config.EXPECTED_FORMAT,
    ) -> Tuple[Optional[float], Optional[str]]:
        """Return (instruction_following_score, reason).

        Combines the regex heuristic with the LLM judge. When the judge is
        unavailable the regex score is used on its own.
        """
        if not response or not response.strip():
            return 0.0, "Empty response"

        regex_score = self.regex_format_score(response)

        if not self.available:
            return regex_score, "Heuristic only (no judge key)"

        judge_score, reason = await self._judge_llm(
            instruction, response, expected_format
        )
        if judge_score is None:
            return regex_score, "Heuristic only (judge unavailable)"

        combined = JUDGE_WEIGHT * judge_score + REGEX_WEIGHT * regex_score
        return clamp(combined), reason
