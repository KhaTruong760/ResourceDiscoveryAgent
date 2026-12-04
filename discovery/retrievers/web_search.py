"""Tavily search: the shared TavilyRetriever, and general web search for the topic queries.

- One Tavily call per query, all queries concurrently. "basic" depth costs 1 credit per call.
- Raw responses are cached on disk (SEARCH_CACHE_DIR) for SEARCH_CACHE_TTL_S, so development
  reruns are free. `calls` counts real API calls only, not cache hits.
- Real calls wait for the process-wide search_limiter, and timeouts, HTTP 429 (Tavily's rate
  limit; plan limits are 432/433) and 5xx are retried SEARCH_RETRIES times with backoff (8.2).
- Tavily only returns published dates for some results (mostly news); undated candidates
  are kept and vetting treats them as fresh.

WebSearchRetriever takes every intent except OFFICIAL_DOCS and sends DOMAIN_DENYLIST to Tavily
as exclude_domains, so dump sites and paywalls don't use up result slots. Cheap vetting still
checks the denylist, so this is a saving, not the filter. The official-docs retriever is the
same Tavily call restricted to the vendor's domains (official_docs.py).

Exa is the alternative named in the plan; it would be a second Retriever with the same
`handles`, picked by the Phase 7 eval.
"""

import os
from typing import Any

from dotenv import load_dotenv
from tavily import AsyncTavilyClient
from tavily.errors import (
    ForbiddenError,
    InvalidAPIKeyError,
    MissingAPIKeyError,
    UsageLimitExceededError,
)
from tavily.errors import TimeoutError as TavilyTimeout

from discovery import config
from discovery.cache import ResponseCache
from discovery.limits import search_limiter
from discovery.models import Candidate, SearchQuery, Source
from discovery.retrievers.base import (
    Retriever,
    guess_resource_type,
    is_topic_query,
    parse_published,
)
from discovery.retry import is_transient_http, with_retries

load_dotenv()

_client: AsyncTavilyClient | None = None


def _get_client() -> AsyncTavilyClient:
    global _client
    if _client is None:
        _client = AsyncTavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))
    return _client


def _transient(e: BaseException) -> bool:
    """Timeouts, rate limiting (HTTP 429) and server errors; not bad keys or used-up plans."""
    return isinstance(e, TavilyTimeout | UsageLimitExceededError) or is_transient_http(e)


def to_candidate(result: dict, query: SearchQuery, rank: int, source: Source) -> Candidate | None:
    """Map one Tavily result to a Candidate; None if it has no URL."""
    url = (result.get("url") or "").strip()
    if not url:
        return None
    return Candidate(
        url=url,
        title=(result.get("title") or "").strip() or url,
        snippet=(result.get("content") or "").strip(),
        source=source,
        query=query,
        resource_type=guess_resource_type(url),
        published_at=parse_published(result.get("published_date")),
        raw_meta={"tavily_score": result.get("score"), "tavily_rank": rank},
    )


class TavilyRetriever(Retriever):
    """One Tavily search per query. Subclasses pick queries and add search parameters."""

    fatal_errors = (
        InvalidAPIKeyError,
        MissingAPIKeyError,
        UsageLimitExceededError,
        ForbiddenError,
    )

    def __init__(self, *, use_cache: bool = True) -> None:
        super().__init__()
        self.cache = (
            ResponseCache(config.SEARCH_CACHE_DIR, config.SEARCH_CACHE_TTL_S)
            if use_cache and config.SEARCH_CACHE_TTL_S
            else None
        )

    def _search_params(self) -> dict[str, Any]:
        """Extra Tavily parameters, e.g. include_domains or exclude_domains."""
        return {}

    async def _search_one(self, query: SearchQuery) -> list[Candidate]:
        params = {
            "query": query.text,
            "search_depth": config.TAVILY_SEARCH_DEPTH,
            "topic": "general",
            "max_results": config.RESULTS_PER_QUERY,
            **self._search_params(),
        }
        key = ["tavily", params]
        res = self.cache.get(key) if self.cache else None
        if res is None:

            async def call() -> dict:
                await search_limiter.wait()
                self.calls += 1  # every attempt is a request Tavily may bill
                return await _get_client().search(**params, timeout=config.SEARCH_TIMEOUT_S)

            res = await with_retries(
                call,
                retryable=_transient,
                retries=config.SEARCH_RETRIES,
                what=f"Tavily search {query.text!r}",
            )
            if self.cache:
                self.cache.put(key, res)

        candidates = (
            to_candidate(r, query, rank, self.source)
            for rank, r in enumerate(res.get("results", []), 1)
        )
        return [c for c in candidates if c is not None]


class WebSearchRetriever(TavilyRetriever):
    source = Source.WEB_SEARCH

    def handles(self, query: SearchQuery) -> bool:
        return is_topic_query(query)

    def _search_params(self) -> dict[str, Any]:
        return {"exclude_domains": sorted(config.DOMAIN_DENYLIST)}
