"""Central configuration for the LLM Evaluation Pipeline.

This module loads environment variables, defines the models under comparison,
the prompts used during evaluation, metric weights, filesystem paths and a
logging helper. Everything that another module might want to tune lives here so
there is a single source of truth.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, Final

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
SAMPLE_DATASETS_DIR: Final[Path] = DATA_DIR / "sample_datasets"
RESULTS_DIR: Final[Path] = DATA_DIR / "results"
DB_PATH: Final[Path] = PROJECT_ROOT / "evaluation_results.db"

# Make sure the writable output folders exist at import time.
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load .env (if present) from the project root.
load_dotenv(PROJECT_ROOT / ".env")


# ---------------------------------------------------------------------------
# Environment-driven settings
# ---------------------------------------------------------------------------
def _get_int(name: str, default: int) -> int:
    """Read an int env var, falling back to *default* when unset/invalid."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        logging.getLogger(__name__).warning(
            "Invalid int for %s=%r, using default %s", name, raw, default
        )
        return default


GROQ_API_KEY: Final[str] = os.getenv("GROQ_API_KEY", "")
GOOGLE_API_KEY: Final[str] = os.getenv("GOOGLE_API_KEY", "")

EVALUATION_BATCH_SIZE: Final[int] = _get_int("EVALUATION_BATCH_SIZE", 5)
MAX_RETRIES: Final[int] = _get_int("MAX_RETRIES", 3)
REQUEST_TIMEOUT: Final[int] = _get_int("REQUEST_TIMEOUT", 30)

# Requests-per-minute caps per provider (free-tier safe defaults).
GROQ_RPM: Final[int] = _get_int("GROQ_RPM", 30)
GOOGLE_RPM: Final[int] = _get_int("GOOGLE_RPM", 15)

# Model used internally for RAGAS metrics and the LLM-as-judge.
JUDGE_MODEL_ID: Final[str] = os.getenv("JUDGE_MODEL_ID", "llama-3.1-8b-instant")
# Google embedding model used by RAGAS and the consistency metric.
EMBEDDING_MODEL_ID: Final[str] = os.getenv("EMBEDDING_MODEL_ID", "models/embedding-001")


# ---------------------------------------------------------------------------
# Models under comparison
# ---------------------------------------------------------------------------
# NOTE: provider model ids change over time. If a request fails with a
# "model decommissioned / not found" error, update the `model_id` here with a
# currently available one from:
#   Groq   -> https://console.groq.com/docs/models
#   Google -> https://ai.google.dev/gemini-api/docs/models
MODELS_CONFIG: Final[Dict[str, Dict[str, str]]] = {
    "llama-3.3-70b": {
        "provider": "groq",
        "model_id": "llama-3.3-70b-versatile",
        "color": "#7C3AED",
    },
    "llama-3.1-8b": {
        "provider": "groq",
        "model_id": "llama-3.1-8b-instant",
        "color": "#10B981",
    },
    "gemma2-9b": {
        "provider": "groq",
        "model_id": "gemma2-9b-it",
        "color": "#F59E0B",
    },
    "gemini-flash": {
        "provider": "google",
        "model_id": "gemini-1.5-flash",
        "color": "#EF4444",
    },
}

PROVIDER_RPM: Final[Dict[str, int]] = {
    "groq": GROQ_RPM,
    "google": GOOGLE_RPM,
}


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
# Every evaluated model receives the *same* system prompt and format
# instruction so the comparison is fair. The format instruction is also what
# the instruction-following metric checks against.
EXPECTED_FORMAT: Final[str] = (
    "A direct answer in 2 to 4 complete sentences, written in the same "
    "language as the question, with no bullet points or headings."
)

EVAL_INSTRUCTION: Final[str] = (
    "Answer the question using only the information in the provided context. "
    f"Respond with {EXPECTED_FORMAT} "
    "If the context does not contain the answer, say so explicitly."
)

EVAL_SYSTEM_PROMPT: Final[str] = (
    "You are a precise, knowledgeable assistant being evaluated for answer "
    "quality. Follow the user's instructions and formatting requirements "
    "exactly. Be factual and do not invent information that is not supported "
    "by the given context."
)

# User-message template filled per question. Uses LangChain-style {placeholders}.
EVAL_PROMPT_TEMPLATE: Final[str] = (
    "{instruction}\n\n"
    "CONTEXT:\n{context}\n\n"
    "QUESTION:\n{question}\n\n"
    "ANSWER:"
)

# LLM-as-judge prompt for the instruction-following metric.
JUDGE_PROMPT: Final[str] = (
    "You are an expert evaluator assessing if an AI model followed specific "
    "instructions.\n\n"
    "ORIGINAL INSTRUCTION: {instruction}\n"
    "MODEL RESPONSE: {response}\n"
    "EXPECTED FORMAT: {expected_format}\n\n"
    "Evaluate on a scale of 0.0 to 1.0:\n"
    "- 1.0: Perfectly followed all instructions and format requirements\n"
    "- 0.7: Mostly followed instructions with minor deviations\n"
    "- 0.5: Partially followed instructions\n"
    "- 0.3: Followed some instructions but missed key requirements\n"
    "- 0.0: Did not follow instructions at all\n\n"
    'Respond ONLY with a JSON object: '
    '{{"score": float, "reason": "brief explanation"}}'
)


# ---------------------------------------------------------------------------
# Metric weights (used to compute the composite "overall" quality score)
# ---------------------------------------------------------------------------
# Weights are renormalised over the metrics that are actually available for a
# given response, so a missing metric (e.g. RAGAS failed) does not zero out the
# overall score.
METRIC_WEIGHTS: Final[Dict[str, float]] = {
    "faithfulness_score": 0.30,
    "relevancy_score": 0.30,
    "instruction_following_score": 0.20,
    "length_score": 0.10,
    "consistency_score": 0.10,
}

# Response length scoring (in words). Answers inside the ideal band score 1.0;
# outside it the score decays linearly down to a floor.
LENGTH_IDEAL_MIN: Final[int] = 20
LENGTH_IDEAL_MAX: Final[int] = 120
LENGTH_HARD_MIN: Final[int] = 3
LENGTH_HARD_MAX: Final[int] = 350


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
_LOGGING_CONFIGURED = False


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once with a concise, readable format."""
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    _LOGGING_CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module logger, ensuring logging has been configured."""
    setup_logging()
    return logging.getLogger(name)


def has_provider_key(provider: str) -> bool:
    """Return True if the API key required by *provider* is configured."""
    if provider == "groq":
        return bool(GROQ_API_KEY)
    if provider == "google":
        return bool(GOOGLE_API_KEY)
    return False


def available_models() -> Dict[str, Dict[str, str]]:
    """Return only the models whose provider API key is configured."""
    return {
        name: cfg
        for name, cfg in MODELS_CONFIG.items()
        if has_provider_key(cfg["provider"])
    }
