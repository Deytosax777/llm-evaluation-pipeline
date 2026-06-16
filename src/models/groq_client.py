"""Groq chat client (LangChain ``ChatGroq``)."""

from __future__ import annotations

from typing import Any

from .. import config
from .base_client import BaseLLMClient


class GroqClient(BaseLLMClient):
    """Client for Groq-hosted models (Llama, Gemma, ...)."""

    provider = "groq"

    def _build_llm(self) -> Any:
        from langchain_groq import ChatGroq

        if not config.GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add it to your .env file "
                "(get one free at https://console.groq.com/keys)."
            )
        return ChatGroq(
            model=self.model_id,
            api_key=config.GROQ_API_KEY,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
            max_retries=0,  # retries are handled by BaseLLMClient.generate
        )
