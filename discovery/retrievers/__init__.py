"""Pipeline step 2: run every retriever over the queries concurrently and pool the results.

Each retriever already normalizes its results to Candidates (url, title, snippet, source,
query, type guess, published date, raw_meta), so pooling is concatenation in retriever order.
Nothing is deduped or filtered here: the same URL found by two queries stays twice, and cheap
vetting drops the copy with a duplicate_url rejection the run log can count.

One retriever failing (RetrievalError) doesn't fail the step while another one still returned
results; the error is kept in `errors`. Every retriever failing raises.
"""

import asyncio
import logging
from dataclasses import dataclass, field

from discovery.models import Candidate, DiscoveryInput, SearchQuery
from discovery.retrievers.base import RetrievalError, Retriever
from discovery.retrievers.official_docs import OfficialDocsRetriever
from discovery.retrievers.web_search import WebSearchRetriever

log = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    candidates: list[Candidate]
    search_calls: int  # real API calls, for RunLog.search_calls; cache hits not counted
    errors: list[str] = field(default_factory=list)  # failed queries and failed retrievers


def default_retrievers(input: DiscoveryInput, *, use_cache: bool = True) -> list[Retriever]:
    return [
        WebSearchRetriever(use_cache=use_cache),
        OfficialDocsRetriever.for_certification(input.certification_slug, use_cache=use_cache),
    ]


async def retrieve(queries: list[SearchQuery], retrievers: list[Retriever]) -> RetrievalResult:
    calls_before = sum(r.calls for r in retrievers)  # retrievers are reused by gap-fill
    results = await asyncio.gather(*(r.search(queries) for r in retrievers), return_exceptions=True)

    candidates: list[Candidate] = []
    errors: list[str] = []
    failed = 0
    for retriever, res in zip(retrievers, results, strict=True):
        if isinstance(res, RetrievalError):
            failed += 1
            log.warning("retriever failed: %s", res)
            errors.append(str(res))  # already lists that retriever's failed queries
        elif isinstance(res, BaseException):
            raise res  # a bug, not a search failure
        else:
            candidates += res
            errors += retriever.errors

    if failed and failed == len(retrievers):
        raise RetrievalError(f"every retriever failed: {errors}")
    return RetrievalResult(
        candidates=candidates,
        search_calls=sum(r.calls for r in retrievers) - calls_before,
        errors=errors,
    )
