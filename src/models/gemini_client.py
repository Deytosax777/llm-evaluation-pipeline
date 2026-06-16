"""Google Gemini chat client (LangChain ``ChatGoogleGenerativeAI``)."""

from __future__ import annotations

from typing import Any

from .. import config
from .base_client import BaseLLMClient


class GeminiClient(BaseLLMClient):
    """Client for Google Gemini models."""

    provider = "google"

    def _build_llm(self) -> Any:
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not config.GOOGLE_API_KEY:
            raise RuntimeError(
                "GOOGLE_API_KEY is not set. Add it to your .env file "
                "(get one free at https://aistudio.google.com/app/apikey)."
            )
        return ChatGoogleGenerativeAI(
            model=self.model_id,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
            timeout=self.timeout,
            max_retries=0,  # retries are handled by BaseLLMClient.generate
        )
