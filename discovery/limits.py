"""Process-wide rate limits (Phase 8.2), shared by every run in the process.

Per-run limits (JUDGE_CONCURRENCY, FETCH_CONCURRENCY) multiply when the 8.1 worker runs
several subtopics at once; these don't:
- `search_limiter`: at most SEARCH_CALLS_PER_MINUTE Tavily calls in any minute.
- `llm_slots`: at most LLM_MAX_CONCURRENCY Anthropic calls in flight (query gen and judge).
- Cohere's 10 calls/min trial limit has its own limiter in rerank.py.

Cache hits never take a slot: only real API calls do.
"""

import asyncio
import time
from collections import deque

from discovery import config


class RateLimiter:
    """Allow at most `calls` requests in any `period`-second window."""

    def __init__(self, calls: int, period: float = 60.0):
        self.calls = calls
        self.period = period
        self._sent: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            while self._sent and now - self._sent[0] >= self.period:
                self._sent.popleft()
            if len(self._sent) >= self.calls:
                await asyncio.sleep(self.period - (now - self._sent[0]))
                self._sent.popleft()
            self._sent.append(time.monotonic())


search_limiter = RateLimiter(config.SEARCH_CALLS_PER_MINUTE)
llm_slots = asyncio.Semaphore(config.LLM_MAX_CONCURRENCY)
