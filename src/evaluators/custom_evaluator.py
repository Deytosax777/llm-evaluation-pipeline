"""Custom (non-RAGAS) metrics: length, consistency, cost efficiency, overall.

These metrics need no human reference answer. Latency itself is measured by the
model client; here we turn raw signals into normalised [0, 1] scores and combine
everything into a single weighted ``overall`` quality score.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from itertools import combinations
from typing import Dict, List, Optional

from .. import config
from ..utils import clamp, cosine_similarity, get_embeddings, safe_mean, word_count

logger = config.get_logger(__name__)


class CustomEvaluator:
    """Compute the pipeline's bespoke quality/efficiency metrics."""

    def __init__(self) -> None:
        # Embeddings are optional; consistency falls back to lexical similarity.
        self._embeddings = get_embeddings()

    # -- length -------------------------------------------------------------
    @staticmethod
    def length_score(text: str) -> float:
        """Score answer length: 1.0 inside the ideal band, decaying outside.

        Penalises answers that are too short to be useful or so long they are
        likely rambling. Bands are configured in ``config``.
        """
        wc = word_count(text)
        imin, imax = config.LENGTH_IDEAL_MIN, config.LENGTH_IDEAL_MAX
        hmin, hmax = config.LENGTH_HARD_MIN, config.LENGTH_HARD_MAX

        if imin <= wc <= imax:
            return 1.0
        if wc < imin:
            if wc <= hmin:
                return 0.0
            return clamp((wc - hmin) / (imin - hmin))
        # wc > imax
        if wc >= hmax:
            return 0.1
        return clamp(1.0 - (wc - imax) / (hmax - imax)) * 0.9 + 0.1

    # -- consistency --------------------------------------------------------
    def consistency_score(self, responses: List[str]) -> Optional[float]:
        """Average pairwise similarity across repeated generations (stability).

        Returns None when fewer than two non-empty responses are available.
        Uses embedding cosine similarity when possible, else a lexical ratio.
        """
        texts = [r for r in responses if r and r.strip()]
        if len(texts) < 2:
            return None

        if self._embeddings is not None:
            try:
                vectors = self._embeddings.embed_documents(texts)
                sims = [
                    cosine_similarity(a, b) for a, b in combinations(vectors, 2)
                ]
                return clamp(safe_mean(sims) or 0.0)
            except Exception as exc:  # noqa: BLE001 - fall back gracefully
                logger.warning("Embedding consistency failed (%s); using lexical.", exc)

        sims = [
            SequenceMatcher(None, a, b).ratio() for a, b in combinations(texts, 2)
        ]
        return clamp(safe_mean(sims) or 0.0)

    # -- cost efficiency ----------------------------------------------------
    @staticmethod
    def cost_efficiency_score(quality: Optional[float], latency: float) -> Optional[float]:
        """Quality-per-second tradeoff, bounded to [0, 1].

        ``efficiency = quality / (1 + latency)``: a high-quality answer returned
        quickly scores near its quality; latency erodes the score. Returns None
        when no quality score is available.
        """
        if quality is None:
            return None
        return clamp(quality / (1.0 + max(0.0, latency)))

    # -- overall ------------------------------------------------------------
    @staticmethod
    def overall_score(scores: Dict[str, Optional[float]]) -> Optional[float]:
        """Weighted mean of the quality metrics, renormalised over what exists.

        Uses ``config.METRIC_WEIGHTS``; metrics that are None are dropped and the
        remaining weights are renormalised so a missing metric never zeroes the
        result. Returns None if no contributing metric is present.
        """
        num = 0.0
        denom = 0.0
        for metric, weight in config.METRIC_WEIGHTS.items():
            value = scores.get(metric)
            if value is None:
                continue
            num += weight * value
            denom += weight
        if denom == 0.0:
            return None
        return clamp(num / denom)
