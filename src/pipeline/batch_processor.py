"""Rate-limit-aware batching.

Splits a list of items into fixed-size batches and processes them with an
optional pause between batches. The per-provider rate limiter already enforces
the hard requests-per-minute budget; this inter-batch delay is an extra safety
margin that keeps bursts well under the Groq free-tier limit (30 RPM) and gives
the UI natural checkpoints for progress updates.
"""

from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, List, Optional, Sequence, TypeVar

from .. import config

logger = config.get_logger(__name__)

T = TypeVar("T")
R = TypeVar("R")


class BatchProcessor:
    """Process items in batches, awaiting an async handler for each item."""

    def __init__(
        self,
        batch_size: int = config.EVALUATION_BATCH_SIZE,
        inter_batch_delay: float = 2.0,
    ) -> None:
        self.batch_size = max(1, batch_size)
        self.inter_batch_delay = max(0.0, inter_batch_delay)

    @staticmethod
    def chunk(items: Sequence[T], size: int) -> List[List[T]]:
        """Split *items* into consecutive chunks of at most *size*."""
        return [list(items[i : i + size]) for i in range(0, len(items), size)]

    async def process(
        self,
        items: Sequence[T],
        handler: Callable[[T, int], Awaitable[R]],
        *,
        on_batch_start: Optional[Callable[[int, int], None]] = None,
    ) -> List[R]:
        """Run *handler(item, global_index)* over every item, batch by batch.

        Results are returned in the original item order.
        """
        batches = self.chunk(items, self.batch_size)
        results: List[R] = []
        global_index = 0
        for batch_idx, batch in enumerate(batches):
            if batch_idx > 0 and self.inter_batch_delay:
                logger.debug("Pausing %.1fs between batches", self.inter_batch_delay)
                await asyncio.sleep(self.inter_batch_delay)
            if on_batch_start is not None:
                on_batch_start(batch_idx, len(batches))
            for item in batch:
                results.append(await handler(item, global_index))
                global_index += 1
        return results
