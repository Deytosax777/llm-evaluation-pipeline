"""Shared helpers: dataset IO, async rate limiting/retry, embeddings, text utils."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, TypeVar

from . import config
from .schemas import QuestionItem

logger = config.get_logger(__name__)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------
def list_sample_datasets() -> Dict[str, Path]:
    """Return a mapping of {dataset_name: path} for bundled sample datasets."""
    if not config.SAMPLE_DATASETS_DIR.exists():
        return {}
    return {
        path.stem: path
        for path in sorted(config.SAMPLE_DATASETS_DIR.glob("*.json"))
    }


def parse_questions(raw_items: Sequence[dict]) -> List[QuestionItem]:
    """Convert a list of raw dicts into validated QuestionItem objects."""
    questions: List[QuestionItem] = []
    for idx, raw in enumerate(raw_items):
        if not isinstance(raw, dict):
            logger.warning("Skipping non-dict dataset item at index %s", idx)
            continue
        item = QuestionItem.from_dict(raw)
        if not item.id:
            item.id = f"q{idx + 1:03d}"
        if not item.question:
            logger.warning("Skipping item %s with empty question", item.id)
            continue
        questions.append(item)
    return questions


def load_questions_from_file(path: Path | str) -> List[QuestionItem]:
    """Load and parse a QA dataset from a JSON file."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Dataset {path} must contain a JSON array of objects.")
    return parse_questions(data)


def load_sample_dataset(name: str) -> List[QuestionItem]:
    """Load a bundled sample dataset by name (e.g. 'qa_general')."""
    datasets = list_sample_datasets()
    if name not in datasets:
        raise KeyError(f"Unknown sample dataset {name!r}. Available: {list(datasets)}")
    return load_questions_from_file(datasets[name])


def load_from_huggingface(
    dataset_name: str,
    split: str = "validation",
    limit: int = 20,
    *,
    question_key: str = "question",
    context_key: str = "context",
    answer_key: str = "answers",
    category: str = "huggingface",
) -> List[QuestionItem]:
    """Load a QA dataset from the HuggingFace Hub and adapt it to our schema.

    Defaults match SQuAD-style datasets. Network access and the optional
    ``datasets`` package are required; import errors are surfaced clearly.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "The 'datasets' package is required for load_from_huggingface. "
            "Install it with: pip install datasets"
        ) from exc

    ds = load_dataset(dataset_name, split=split)
    items: List[dict] = []
    for i, row in enumerate(ds):
        if i >= limit:
            break
        answer = row.get(answer_key, "")
        if isinstance(answer, dict) and "text" in answer:  # SQuAD format
            texts = answer["text"]
            answer = texts[0] if texts else ""
        items.append(
            {
                "id": f"hf{i + 1:03d}",
                "question": row.get(question_key, ""),
                "context": row.get(context_key, ""),
                "expected_answer": answer,
                "category": category,
                "difficulty": "medium",
            }
        )
    return parse_questions(items)


# ---------------------------------------------------------------------------
# Numeric / text helpers
# ---------------------------------------------------------------------------
def word_count(text: str) -> int:
    """Return the number of whitespace-delimited words in *text*."""
    return len(text.split()) if text else 0


def safe_mean(values: Sequence[Optional[float]]) -> Optional[float]:
    """Mean of the non-None values, or None when there are none."""
    nums = [v for v in values if v is not None]
    if not nums:
        return None
    return sum(nums) / len(nums)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp *value* into the [low, high] range."""
    return max(low, min(high, value))


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Best-effort extraction of a single JSON object from LLM output.

    Handles fenced code blocks and leading/trailing prose around the object.
    """
    if not text:
        return None
    # Strip ```json ... ``` fences if present.
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        # Fall back to the first balanced-looking {...} span.
        match = re.search(r"\{.*\}", text, re.DOTALL)
        candidate = match.group(0) if match else None
    if candidate is None:
        return None
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# Embeddings (shared by RAGAS and the consistency metric)
# ---------------------------------------------------------------------------
_embeddings_cache: Any = None
_embeddings_resolved = False


def get_embeddings() -> Any:
    """Return a LangChain embeddings object, or None if unavailable.

    Prefers Google Generative AI embeddings (no torch dependency). Result is
    cached so repeated calls are cheap.
    """
    global _embeddings_cache, _embeddings_resolved
    if _embeddings_resolved:
        return _embeddings_cache

    _embeddings_resolved = True
    if not config.GOOGLE_API_KEY:
        logger.warning("No GOOGLE_API_KEY set; embedding-based metrics disabled.")
        _embeddings_cache = None
        return None
    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        _embeddings_cache = GoogleGenerativeAIEmbeddings(
            model=config.EMBEDDING_MODEL_ID,
            google_api_key=config.GOOGLE_API_KEY,
        )
    except Exception as exc:  # pragma: no cover - depends on installed extras
        logger.warning("Could not initialise embeddings: %s", exc)
        _embeddings_cache = None
    return _embeddings_cache


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Cosine similarity between two vectors, in [-1, 1] (0 if degenerate)."""
    import numpy as np

    a = np.asarray(vec_a, dtype=float)
    b = np.asarray(vec_b, dtype=float)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


# ---------------------------------------------------------------------------
# Async rate limiting + retry
# ---------------------------------------------------------------------------
class AsyncRateLimiter:
    """Token-bucket-ish limiter enforcing a minimum interval between calls.

    A single instance is shared by every client of one provider so the global
    requests-per-minute budget is respected even under ``asyncio.gather``.
    """

    def __init__(self, requests_per_minute: int) -> None:
        self.requests_per_minute = max(1, requests_per_minute)
        self._min_interval = 60.0 / self.requests_per_minute
        self._lock = asyncio.Lock()
        self._next_allowed = 0.0

    async def acquire(self) -> None:
        """Block until the next request is allowed under the rate budget."""
        async with self._lock:
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0:
                await asyncio.sleep(wait)
                now = time.monotonic()
            self._next_allowed = now + self._min_interval


async def async_retry(
    func: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    timeout: Optional[float] = None,
    label: str = "request",
) -> T:
    """Run *func* with retries, exponential backoff and an optional timeout.

    Raises the last exception if every attempt fails.
    """
    last_exc: Optional[BaseException] = None
    for attempt in range(1, max_retries + 1):
        try:
            if timeout is not None:
                return await asyncio.wait_for(func(), timeout=timeout)
            return await func()
        except Exception as exc:  # noqa: BLE001 - we want to retry on anything
            last_exc = exc
            if attempt >= max_retries:
                break
            delay = base_delay * (2 ** (attempt - 1))
            logger.warning(
                "%s failed (attempt %s/%s): %s -- retrying in %.1fs",
                label,
                attempt,
                max_retries,
                exc,
                delay,
            )
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc
