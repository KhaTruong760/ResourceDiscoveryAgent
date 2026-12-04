"""Retriever interface (pipeline step 2): turn search queries into raw Candidates.

Each retriever picks the queries it handles (web search takes the topic queries, the
official-docs retriever takes the OFFICIAL_DOCS one), runs them concurrently and returns every
result as a Candidate. Retrievers don't dedup or filter: vetting does that, so each dropped
candidate gets a rejection reason.

One failed query doesn't fail the run: the error is logged and kept in `errors`, and the other
queries' results are still returned. Errors in `fatal_errors` (bad key, quota used up) and
every query failing do raise, since retrying the next query would fail the same way.
"""

import asyncio
import logging
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

from discovery import config
from discovery.models import Candidate, QueryIntent, ResourceType, SearchQuery, Source

log = logging.getLogger(__name__)

VIDEO_DOMAINS = {"youtube.com", "youtu.be", "vimeo.com"}


class RetrievalError(RuntimeError):
    """Every query failed, or a failure that would repeat on every query."""


class Retriever(ABC):
    source: Source
    fatal_errors: tuple[type[BaseException], ...] = ()

    def __init__(self) -> None:
        self.calls = 0  # API calls made over the retriever's life, for RunLog.search_calls
        self.errors: list[str] = []  # one entry per failed query of the latest search()

    @abstractmethod
    def handles(self, query: SearchQuery) -> bool:
        """Whether this retriever runs the query."""

    @abstractmethod
    async def _search_one(self, query: SearchQuery) -> list[Candidate]:
        """Run one query; count API calls in self.calls."""

    async def search(self, queries: list[SearchQuery]) -> list[Candidate]:
        # the gap-fill loop searches again with the same retrievers; start each search clean
        self.errors = []
        mine = [q for q in queries if self.handles(q)]
        if not mine:
            return []

        results = await asyncio.gather(*(self._search_one(q) for q in mine), return_exceptions=True)
        candidates: list[Candidate] = []
        for query, res in zip(mine, results, strict=True):
            if isinstance(res, self.fatal_errors):
                raise RetrievalError(f"{self.source}: {type(res).__name__}: {res}") from res
            if isinstance(res, BaseException):
                if not isinstance(res, Exception):
                    raise res  # CancelledError, KeyboardInterrupt
                msg = f"{query.text!r}: {type(res).__name__}: {res}"
                log.warning("%s query failed: %s", self.source, msg)
                self.errors.append(msg)
                continue
            candidates += res

        if len(self.errors) == len(mine):
            raise RetrievalError(f"{self.source}: all {len(mine)} queries failed: {self.errors}")
        return candidates


def host_matches(host: str, domains: set[str]) -> bool:
    """True if host is one of the domains or a subdomain of one."""
    return any(host == d or host.endswith(f".{d}") for d in domains)


_OFFICIAL_DOCS = {d for ds in config.OFFICIAL_DOCS_DOMAINS.values() for d in ds}


def guess_resource_type(url: str) -> ResourceType | None:
    """Type hint from the URL alone; None when the domain says nothing. The judge decides."""
    host = (urlsplit(url).hostname or "").removeprefix("www.")
    if host_matches(host, VIDEO_DOMAINS):
        return ResourceType.VIDEO
    if host_matches(host, config.INTERACTIVE_DOMAINS):
        return ResourceType.INTERACTIVE
    if host_matches(host, _OFFICIAL_DOCS):
        return ResourceType.DOCS
    return None


def parse_published(value: str | None) -> datetime | None:
    """Parse an ISO 8601 or RFC 2822 date; naive values are taken as UTC. None if unparsable."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        try:
            dt = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def is_topic_query(query: SearchQuery) -> bool:
    return query.intent != QueryIntent.OFFICIAL_DOCS
