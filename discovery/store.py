"""Supabase access for the discovery tables (the 20261111000000_discovery migration, and
migrations/20261203000000_discovery_jobs.sql for Phase 8).

Tables, all written with the secret key (RLS is on with no policies):
    resources           one row per canonical URL
    subtopic_resources  the shared library, keyed by (exam_domain_id, level)
    discovery_runs      one RunLog per pipeline run
    discovery_jobs      queued (exam_domain_id, level) runs for the worker (8.1)

Local only (DEVELOPMENT_PLAN.md scope change, 2026-11-16): Supabase settings come from
`.env.test`, the local stack, unless `env_file` or ENV_FILE names another file. Values are read
from that file directly, never from os.environ, because other modules call load_dotenv() on
`.env` (the hosted project) at import.

Ingest (documents + document_chunks) is in discovery/ingest.py.
"""

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

from dotenv import dotenv_values
from pydantic import BaseModel
from supabase import AsyncClient, acreate_client

from discovery import config
from discovery.models import (
    Candidate,
    DiscoveryInput,
    Level,
    ResourceType,
    RunLog,
    SelectedResource,
)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = ".env.test"

_RESOURCE_COLUMNS = (
    "id,url,url_canonical,title,resource_type,source,domain,published_at,language,"
    "word_count,content_hash,minhash,status,last_checked_at,check_failures,last_check_error,"
    "created_at,updated_at"
)


# --- Client -----------------------------------------------------------------------------------


def supabase_settings(env_file: str | Path | None = None) -> tuple[str, str]:
    """(SUPABASE_URL, SUPABASE_SECRET_KEY) from `env_file`, else ENV_FILE, else `.env.test`."""
    path = Path(env_file or os.environ.get("ENV_FILE") or DEFAULT_ENV_FILE)
    if not path.is_absolute():
        path = _PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(path)
    values = dotenv_values(path)
    url, key = values.get("SUPABASE_URL"), values.get("SUPABASE_SECRET_KEY")
    if not url or not key:
        raise RuntimeError("SUPABASE_URL and SUPABASE_SECRET_KEY must be set")
    return url, key


async def get_client(env_file: str | Path | None = None) -> AsyncClient:
    url, key = supabase_settings(env_file)
    return await acreate_client(url, key)


# --- Inputs -----------------------------------------------------------------------------------


async def get_discovery_input(
    client: AsyncClient, exam_domain_id: int, level: Level, **fields: Any
) -> DiscoveryInput:
    """DiscoveryInput for an exam domain and its certification. `fields` sets the rest
    (learning_objectives, goal, ...), which the tutor's tables don't hold."""
    # The tutor's schema has two identical FKs exam_domains → certifications (..._fkey and
    # ..._fkey1, both in its remote_schema migration), so PostgREST needs one named (PGRST201).
    resp = (
        await client.table("exam_domains")
        .select(
            "id,name,"
            "certification:certifications!exam_domains_certification_id_fkey!inner(id,name,slug)"
        )
        .eq("id", exam_domain_id)
        .execute()
    )
    if not resp.data:
        raise LookupError(f"no exam domain {exam_domain_id}")
    row = resp.data[0]
    cert = row["certification"]
    return DiscoveryInput(
        certification_id=cert["id"],
        certification_slug=cert["slug"],
        certification_name=cert["name"],
        exam_domain_id=row["id"],
        exam_domain_name=row["name"],
        level=level,
        **fields,
    )


# --- Resources --------------------------------------------------------------------------------


class StoredResource(BaseModel):
    """A row of public.resources."""

    id: int
    url: str
    url_canonical: str
    title: str
    resource_type: ResourceType
    source: str
    domain: str
    published_at: datetime | None = None
    language: str | None = None
    word_count: int | None = None
    content_hash: str | None = None
    minhash: list[int] | None = None
    status: str
    last_checked_at: datetime | None = None
    check_failures: int = 0  # failed re-checks in a row (8.3)
    last_check_error: str | None = None
    created_at: datetime
    updated_at: datetime


def resource_row(candidate: Candidate, minhash: list[int] | None = None) -> dict[str, Any]:
    """Columns written for a vetted candidate. Leaves `status` alone, so an upsert never
    re-activates a resource that was marked broken or rejected."""
    if candidate.url_canonical is None:
        raise ValueError(f"candidate has no url_canonical: {candidate.url}")
    resource_type = (
        candidate.judgement.resource_type if candidate.judgement else candidate.resource_type
    )
    if resource_type is None:
        raise ValueError(f"candidate has no resource_type: {candidate.url}")
    return {
        "url": candidate.url,
        "url_canonical": candidate.url_canonical,
        "title": candidate.title,
        "resource_type": resource_type.value,
        "source": candidate.source.value,
        "domain": candidate.domain,
        "published_at": candidate.published_at.isoformat() if candidate.published_at else None,
        "language": candidate.language,
        "word_count": candidate.word_count,
        "content_hash": candidate.content_hash,
        "minhash": minhash,
        # The candidate was fetched in this run (expensive vetting), so it was alive just now.
        "last_checked_at": datetime.now(UTC).isoformat(),
        "check_failures": 0,
        "last_check_error": None,
    }


async def upsert_resources(
    client: AsyncClient,
    candidates: list[Candidate],
    minhashes: dict[str, list[int]] | None = None,
) -> dict[str, int]:
    """Insert or update resources by url_canonical. Returns {url_canonical: resource id}.

    `minhashes` is keyed by url_canonical."""
    if not candidates:
        return {}
    minhashes = minhashes or {}
    rows = [resource_row(c, minhashes.get(c.url_canonical or "")) for c in candidates]
    resp = (
        await client.table("resources")
        .upsert(rows, on_conflict="url_canonical")
        .select("id,url_canonical")
        .execute()
    )
    return {r["url_canonical"]: r["id"] for r in resp.data}


async def get_resources_by_canonical(
    client: AsyncClient, urls_canonical: list[str]
) -> dict[str, StoredResource]:
    """Stored resources among `urls_canonical` (any status), for dedup in cheap vetting."""
    if not urls_canonical:
        return {}
    resp = (
        await client.table("resources")
        .select(_RESOURCE_COLUMNS)
        .in_("url_canonical", urls_canonical)
        .execute()
    )
    return {r["url_canonical"]: StoredResource.model_validate(r) for r in resp.data}


async def get_near_dup_index(client: AsyncClient) -> list[StoredResource]:
    """Active resources that have a content hash or MinHash, for the near-dup check (3.4)."""
    resp = (
        await client.table("resources")
        .select(_RESOURCE_COLUMNS)
        .eq("status", "active")
        .or_("content_hash.not.is.null,minhash.not.is.null")
        .execute()
    )
    return [StoredResource.model_validate(r) for r in resp.data]


async def set_resource_status(
    client: AsyncClient, resource_id: int, status: str, *, checked: bool = True
) -> None:
    """Mark a resource active, broken or rejected (re-check job, admin review)."""
    row: dict[str, Any] = {"status": status}
    if checked:
        row["last_checked_at"] = datetime.now(UTC).isoformat()
    await client.table("resources").update(row).eq("id", resource_id).execute()


# --- Shared library ---------------------------------------------------------------------------


class LibraryEntry(BaseModel):
    """A row of public.subtopic_resources with its resource."""

    exam_domain_id: int
    level: Level
    rank: int
    final_score: float
    score_parts: dict[str, float] = {}
    judgement: dict[str, Any] | None = None
    run_id: UUID | None = None
    resource: StoredResource


async def set_library(
    client: AsyncClient,
    exam_domain_id: int,
    level: Level,
    selected: list[SelectedResource],
    resource_ids: dict[str, int],
    run_id: UUID | None,
) -> None:
    """Make `selected` the library for (exam_domain_id, level).

    Upserts the new rows, then deletes the key's other rows. Two requests, not one
    transaction: a failure in between leaves a superset of the old and new sets, never
    an empty library. `resource_ids` comes from upsert_resources()."""
    rows = []
    for s in selected:
        canonical = s.candidate.url_canonical
        if canonical not in resource_ids:
            raise KeyError(f"no resource id for {canonical}; upsert_resources() first")
        rows.append(
            {
                "exam_domain_id": exam_domain_id,
                "level": level.value,
                "resource_id": resource_ids[canonical],
                "rank": s.rank,
                "final_score": s.final_score,
                "score_parts": s.score_parts,
                "judgement": (
                    s.candidate.judgement.model_dump(mode="json") if s.candidate.judgement else None
                ),
                "run_id": str(run_id) if run_id else None,
            }
        )
    if rows:
        await (
            client.table("subtopic_resources")
            .upsert(rows, on_conflict="exam_domain_id,level,resource_id")
            .execute()
        )
    keep = [r["resource_id"] for r in rows]
    delete = (
        client.table("subtopic_resources")
        .delete()
        .eq("exam_domain_id", exam_domain_id)
        .eq("level", level.value)
    )
    if keep:
        delete = delete.not_.in_("resource_id", keep)
    await delete.execute()


async def get_library(
    client: AsyncClient,
    exam_domain_id: int,
    level: Level,
    *,
    fresh_only: bool = True,
) -> list[LibraryEntry]:
    """The library for (exam_domain_id, level) in rank order.

    With `fresh_only`, keeps only active resources checked within LIBRARY_MAX_AGE_DAYS:
    what the Step 0 library lookup (6.3) may reuse."""
    query = (
        client.table("subtopic_resources")
        .select(
            "exam_domain_id,level,rank,final_score,score_parts,judgement,run_id,"
            f"resource:resources!inner({_RESOURCE_COLUMNS})"
        )
        .eq("exam_domain_id", exam_domain_id)
        .eq("level", level.value)
        .order("rank")
    )
    if fresh_only:
        cutoff = datetime.now(UTC) - timedelta(days=config.LIBRARY_MAX_AGE_DAYS)
        query = query.eq("resource.status", "active").gte(
            "resource.last_checked_at", cutoff.isoformat()
        )
    resp = await query.execute()
    return [LibraryEntry.model_validate(r) for r in resp.data]


# --- Runs -------------------------------------------------------------------------------------


def run_row(run: RunLog) -> dict[str, Any]:
    data = run.model_dump(mode="json")
    return {
        "id": data["id"],
        "exam_domain_id": run.input.exam_domain_id,
        "level": run.input.level.value,
        "user_id": run.input.user_id,
        "status": data["status"],
        "input": data["input"],
        "queries": data["queries"],
        "gap_fill_rounds": run.gap_fill_rounds,
        "stage_counts": data["stage_counts"],
        "rejections": data["rejections"],
        "selected_urls": data["selected_urls"],
        "unmet_constraints": data["unmet_constraints"],
        "llm_input_tokens": run.llm_input_tokens,
        "llm_output_tokens": run.llm_output_tokens,
        "search_calls": run.search_calls,
        "rerank_calls": run.rerank_calls,
        "rerank_backend": run.rerank_backend,
        "cost_usd": run.cost_usd,
        "error": run.error,
        "started_at": data["started_at"],
        "finished_at": data["finished_at"],
    }


async def save_run(client: AsyncClient, run: RunLog) -> None:
    """Insert or update the run's discovery_runs row. Call at start and again at finish."""
    await client.table("discovery_runs").upsert(run_row(run), on_conflict="id").execute()


async def get_run(client: AsyncClient, run_id: UUID) -> RunLog | None:
    resp = await client.table("discovery_runs").select("*").eq("id", str(run_id)).execute()
    if not resp.data:
        return None
    return RunLog.model_validate(resp.data[0])


async def spend_since(client: AsyncClient, since: datetime) -> float:
    """LLM cost of the runs started since `since` (the worker's daily cap, 8.2)."""
    resp = (
        await client.table("discovery_runs")
        .select("cost_usd")
        .gte("started_at", since.isoformat())
        .execute()
    )
    return sum(float(r["cost_usd"]) for r in resp.data)


# --- Jobs (8.1) -------------------------------------------------------------------------------


class Job(BaseModel):
    """A row of public.discovery_jobs."""

    id: int
    exam_domain_id: int
    certification_id: int
    level: Level
    reason: str  # enrollment | recheck | manual
    enrollment_id: int | None = None
    user_id: int | None = None
    status: str  # queued | running | done | failed
    attempts: int
    run_after: datetime
    worker: str | None = None
    run_id: UUID | None = None
    run_status: str | None = None
    error: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


async def enqueue_job(
    client: AsyncClient,
    exam_domain_id: int,
    level: Level,
    reason: str,
    *,
    enrollment_id: int | None = None,
    user_id: int | None = None,
) -> int | None:
    """Queue one (exam domain, level). Returns the job id, or None if one is already open."""
    resp = await client.rpc(
        "discovery_enqueue",
        {
            "p_exam_domain_id": exam_domain_id,
            "p_level": level.value,
            "p_reason": reason,
            "p_enrollment_id": enrollment_id,
            "p_user_id": user_id,
        },
    ).execute()
    return resp.data


async def enqueue_enrollment(client: AsyncClient, enrollment_id: int) -> int:
    """What the enrollment trigger does: queue every leaf domain of the enrollment's
    certification at the learner's level. Returns how many jobs were added."""
    resp = await client.rpc(
        "discovery_enqueue_enrollment", {"p_enrollment_id": enrollment_id}
    ).execute()
    return resp.data or 0


async def active_enrollment_ids(client: AsyncClient) -> list[int]:
    resp = (
        await client.table("enrollments").select("id").eq("status", "active").order("id").execute()
    )
    return [r["id"] for r in resp.data]


async def claim_job(client: AsyncClient, worker: str) -> Job | None:
    """The next due job, marked running for `worker` (discovery_claim_job: never two jobs of
    one certification at once; jobs of a dead worker are requeued first)."""
    resp = await client.rpc(
        "discovery_claim_job",
        {
            "p_worker": worker,
            "p_stale_after": f"{int(config.JOB_STALE_AFTER_S)} seconds",
            "p_max_attempts": config.JOB_MAX_ATTEMPTS,
        },
    ).execute()
    return Job.model_validate(resp.data[0]) if resp.data else None


async def finish_job(
    client: AsyncClient,
    job_id: int,
    status: str,
    *,
    run_id: UUID | None = None,
    run_status: str | None = None,
    error: str | None = None,
    retry_at: datetime | None = None,
) -> None:
    """Close a claimed job as done or failed, or put it back in the queue (status queued,
    due at `retry_at`) for another attempt."""
    row: dict[str, Any] = {
        "status": status,
        "run_id": str(run_id) if run_id else None,
        "run_status": run_status,
        "error": error,
        "worker": None,
    }
    if status == "queued":
        row["run_after"] = (retry_at or datetime.now(UTC)).isoformat()
    else:
        row["finished_at"] = datetime.now(UTC).isoformat()
    await client.table("discovery_jobs").update(row).eq("id", job_id).execute()


async def job_counts(client: AsyncClient) -> dict[str, int]:
    resp = await client.table("discovery_jobs").select("status").execute()
    counts: dict[str, int] = {}
    for r in resp.data:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return counts


# --- Re-check (8.3) ---------------------------------------------------------------------------


async def get_resources_due(
    client: AsyncClient, older_than: timedelta, limit: int
) -> list[StoredResource]:
    """Active resources not checked within `older_than` (never checked first, then oldest)."""
    cutoff = datetime.now(UTC) - older_than
    resp = (
        await client.table("resources")
        .select(_RESOURCE_COLUMNS)
        .eq("status", "active")
        .or_(f"last_checked_at.is.null,last_checked_at.lt.{cutoff.isoformat()}")
        .order("last_checked_at", nullsfirst=True)
        .limit(limit)
        .execute()
    )
    return [StoredResource.model_validate(r) for r in resp.data]


async def record_check(
    client: AsyncClient,
    resource: StoredResource,
    *,
    error: str | None = None,
    broken: bool = False,
) -> None:
    """Write a re-check's outcome: alive (no `error`) → checked now, failures reset; a failed
    check → one more failure, last_checked_at kept so the next pass retries it; `broken` →
    status broken, and its documents leave the tutor's search (status broken, since
    match_document_chunks only searches ready documents)."""
    now = datetime.now(UTC).isoformat()
    if error is None:
        row: dict[str, Any] = {
            "last_checked_at": now,
            "check_failures": 0,
            "last_check_error": None,
        }
    else:
        row = {"check_failures": resource.check_failures + 1, "last_check_error": error[:500]}
        if broken:
            row |= {"status": "broken", "last_checked_at": now}
    await client.table("resources").update(row).eq("id", resource.id).execute()
    if broken:
        await (
            client.table("documents")
            .update({"status": "broken"})
            .eq("resource_id", resource.id)
            .execute()
        )


async def library_keys_of(client: AsyncClient, resource_ids: list[int]) -> list[tuple[int, Level]]:
    """The (exam_domain_id, level) libraries that list any of `resource_ids`."""
    if not resource_ids:
        return []
    resp = (
        await client.table("subtopic_resources")
        .select("exam_domain_id,level")
        .in_("resource_id", resource_ids)
        .execute()
    )
    return sorted({(r["exam_domain_id"], Level(r["level"])) for r in resp.data})
