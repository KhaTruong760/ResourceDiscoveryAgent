"""Rerank : order candidates by how well title + snippet match the subtopic,
keep the top RERANK_TOP_N for fetching, reject the rest as below_rerank_cutoff.

`rerank_candidates()` is what the orchestrator calls. It tries the backends in order,
starting at config.RERANKER: Cohere → local cross-encoder → none (retrieval order). A
backend that can't run (budget used up, API down, model not installed) hands over to the
next, so a run never fails for want of a reranker; RerankOutcome.backend says which one ran.

The Cohere wrapper is tuned for the trial tier (10 calls/min, 1,000 calls/month). Every API
call is made to count:
- One call per subtopic: all candidates go into a single request (never one call per query).
- Disk cache keyed on (model, query, documents): repeat runs during development cost nothing.
  Scores for every document are cached, so a different top_n is still a cache hit.
- A sliding-window limiter keeps us under the per-minute limit instead of hitting 429s.
- Transient errors (429, 5xx, timeouts) are retried COHERE_RETRIES times with backoff (8.2)
  before the local reranker takes over.
- A monthly call counter stops at COHERE_MONTHLY_CALL_BUDGET and raises RerankBudgetExceeded,
  so the caller can fall back to the local reranker instead of failing mid-month.
"""

import asyncio
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cohere
import httpx
from dotenv import load_dotenv

from discovery import config
from discovery.limits import RateLimiter
from discovery.models import Candidate, DiscoveryInput, RejectionReason, Stage
from discovery.retry import is_transient_http, with_retries

log = logging.getLogger(__name__)

load_dotenv()

_CACHE_DIR = config.CACHE_DIR / "rerank"
_USAGE_FILE = config.CACHE_DIR / "cohere_usage.json"


class RerankBudgetExceeded(RuntimeError):
    """The monthly Cohere call budget is used up; use the local reranker instead."""


_limiter = RateLimiter(config.COHERE_CALLS_PER_MINUTE)
_client: cohere.AsyncClientV2 | None = None


def _get_client() -> cohere.AsyncClientV2:
    global _client
    if _client is None:
        _client = cohere.AsyncClientV2(api_key=os.environ["COHERE_API_KEY"])
    return _client


def _cache_path(query: str, documents: list[str]) -> Path:
    key = json.dumps(
        [config.COHERE_RERANK_MODEL, config.RERANK_MAX_TOKENS_PER_DOC, query, documents]
    )
    return _CACHE_DIR / f"{hashlib.sha256(key.encode()).hexdigest()}.json"


def _current_month() -> str:
    return datetime.now(UTC).strftime("%Y-%m")


def calls_this_month() -> int:
    try:
        usage = json.loads(_USAGE_FILE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return 0
    return usage["calls"] if usage.get("month") == _current_month() else 0


def _record_call() -> None:
    _USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    _USAGE_FILE.write_text(json.dumps({"month": _current_month(), "calls": calls_this_month() + 1}))


def _transient(e: BaseException) -> bool:
    if isinstance(e, cohere.core.ApiError):
        return e.status_code is None or e.status_code == 429 or e.status_code >= 500
    return is_transient_http(e)


async def rerank(query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
    """Return up to top_n (document index, relevance score) pairs, best first."""
    if not documents:
        return []
    if len(documents) > config.RERANK_MAX_DOCS:
        raise ValueError(f"{len(documents)} documents; trim to {config.RERANK_MAX_DOCS} first")

    path = _cache_path(query, documents)
    if path.exists():
        scored = json.loads(path.read_text())
    else:
        if calls_this_month() >= config.COHERE_MONTHLY_CALL_BUDGET:
            raise RerankBudgetExceeded(
                f"{calls_this_month()} Cohere calls used this month "
                f"(budget {config.COHERE_MONTHLY_CALL_BUDGET})"
            )

        async def call():
            await _limiter.wait()
            _record_call()  # a failed call still counts against the trial's monthly calls
            return await _get_client().rerank(
                model=config.COHERE_RERANK_MODEL,
                query=query,
                documents=documents,
                max_tokens_per_doc=config.RERANK_MAX_TOKENS_PER_DOC,
            )

        res = await with_retries(
            call, retryable=_transient, retries=config.COHERE_RETRIES, what="Cohere rerank"
        )
        scored = [[r.index, r.relevance_score] for r in res.results]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(scored))

    return [(i, s) for i, s in scored[:top_n]]


# --- Local cross-encoder ----------------------------------------------------------------------


class LocalRerankerUnavailable(RuntimeError):
    """sentence-transformers isn't installed (pip install -e ".[local]")."""


_local_model: Any = None


def _get_local_model() -> Any:
    """Load the cross-encoder once per process (~2 GB download the first time)."""
    global _local_model
    if _local_model is None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise LocalRerankerUnavailable(str(e)) from e
        _local_model = CrossEncoder(config.LOCAL_RERANK_MODEL)
    return _local_model


async def rerank_local(query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
    """Same contract as rerank(), scored on this machine. Scores are 0–1 (sigmoid) like
    Cohere's, but the two models aren't calibrated against each other."""
    if not documents:
        return []
    model = _get_local_model()
    # predict() is CPU/GPU-bound; run it off the event loop so fetches etc. keep going
    scores = await asyncio.to_thread(model.predict, [(query, d) for d in documents])
    ranked = sorted(enumerate(float(s) for s in scores), key=lambda p: p[1], reverse=True)
    return ranked[:top_n]


# --- Candidates in, top N out -----------------------------------------------------------------

BACKENDS = ("cohere", "local", "none")


@dataclass
class RerankOutcome:
    kept: list[Candidate]  # best first, rerank_score set (None with the "none" backend)
    backend: str  # the backend that actually ran
    api_calls: int  # Cohere calls made (cache hits are free)


def rerank_query(input: DiscoveryInput) -> str:
    """What candidates are scored against: the subtopic, its objectives and the level."""
    parts = [input.exam_domain_name]
    if input.certification_name:
        parts.insert(0, input.certification_name)
    if input.learning_objectives:
        parts.append("; ".join(input.learning_objectives))
    parts.append(f"level: {input.level.value}")
    return " — ".join(parts)


def rerank_document(c: Candidate) -> str:
    return f"{c.title}\n{c.snippet}".strip()


async def rerank_candidates(
    input: DiscoveryInput,
    candidates: list[Candidate],
    *,
    top_n: int = config.RERANK_TOP_N,
    backend: str = config.RERANKER,
    focus: str = "",
) -> RerankOutcome:
    """Keep the top_n candidates, best first; reject the rest as below_rerank_cutoff.

    `focus` is appended to the rerank query; gap-fill uses it to rank for what's missing
    (e.g. a hands-on lab) rather than for the subtopic in general."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    query = rerank_query(input) + (f" — looking for: {focus}" if focus else "")
    docs = [rerank_document(c) for c in candidates]
    api_calls = 0
    scored: list[tuple[int, float]] | None = None

    if backend == "cohere":
        before = calls_this_month()
        try:
            # score everything, not just top_n, so the rejection detail can give each rank
            scored = await rerank(query, docs, top_n=len(docs))
        except (RerankBudgetExceeded, cohere.core.ApiError, httpx.HTTPError) as e:
            log.warning("Cohere rerank unavailable (%s); trying the local reranker", e)
            backend = "local"
        else:
            api_calls = calls_this_month() - before
    if backend == "local":
        try:
            scored = await rerank_local(query, docs, top_n=len(docs))
        except LocalRerankerUnavailable as e:
            log.warning("local reranker unavailable (%s); keeping retrieval order", e)
            backend = "none"
    if backend == "none":
        scored = [(i, None) for i in range(len(docs))]

    kept: list[Candidate] = []
    for rank, (i, score) in enumerate(scored, 1):
        c = candidates[i]
        c.rerank_score = score
        if rank <= top_n:
            kept.append(c)
        else:
            detail = f"rank {rank} of {len(scored)}"
            if score is not None:
                detail += f", score {score:.3f}"
            c.reject(Stage.RERANK, RejectionReason.BELOW_RERANK_CUTOFF, detail)
    return RerankOutcome(kept=kept, backend=backend, api_calls=api_calls)
