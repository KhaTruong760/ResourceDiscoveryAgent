"""Retries with exponential backoff (Phase 8.2), for the calls that don't retry themselves:
Tavily searches, page fetches and Cohere rerank. The Anthropic SDK retries its own calls.

`with_retries(fn, retryable=...)` calls `fn` and, while it raises something `retryable`
says is transient, waits and calls it again, up to `retries` more times. The wait is "full
jitter" (a random time up to base · 2^attempt, capped at RETRY_MAX_DELAY_S), so concurrent
runs that failed together don't retry together. A server's Retry-After is used instead
when the error carries one (`retry_after()`), unless it is longer than RETRY_AFTER_MAX_S:
then waiting isn't worth it and the error is raised.
"""

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx

from discovery import config

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


def backoff_delay(
    attempt: int,
    base: float = config.RETRY_BASE_DELAY_S,
    cap: float = config.RETRY_MAX_DELAY_S,
) -> float:
    """Seconds to wait before retry number `attempt` (0 = the first retry)."""
    return random.uniform(0, min(cap, base * 2**attempt))


def parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    """Seconds from a Retry-After header (delta-seconds or an HTTP date); None if absent."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - (now or datetime.now(UTC))).total_seconds())


def retry_after(e: BaseException) -> float | None:
    """The Retry-After an HTTP error carries, if any."""
    response = getattr(e, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    return parse_retry_after(headers.get("retry-after"))


def is_transient_http(e: BaseException) -> bool:
    """httpx timeouts and connection errors, and HTTP 408/425/429/5xx status errors."""
    if isinstance(e, httpx.HTTPStatusError):
        return e.response.status_code in RETRYABLE_STATUS
    return isinstance(e, httpx.TransportError)


async def with_retries[T](
    fn: Callable[[], Awaitable[T]],
    *,
    retryable: Callable[[BaseException], bool],
    retries: int,
    what: str = "call",
    base: float = config.RETRY_BASE_DELAY_S,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """`await fn()`, retried up to `retries` times while it raises a `retryable` error."""
    for attempt in range(retries + 1):
        try:
            return await fn()
        except Exception as e:
            if attempt == retries or not retryable(e):
                raise
            delay = retry_after(e)
            if delay is None:
                delay = backoff_delay(attempt, base)
            elif delay > config.RETRY_AFTER_MAX_S:
                raise
            log.info(
                "%s failed (%s: %s); retry %d of %d in %.1fs",
                what,
                type(e).__name__,
                e,
                attempt + 1,
                retries,
                delay,
                extra={"event": "retry", "what": what, "attempt": attempt + 1},
            )
            await sleep(delay)
    raise AssertionError("unreachable")
