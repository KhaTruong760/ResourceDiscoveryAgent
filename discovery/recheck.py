"""Periodic re-check (Phase 8.3): fetch stored resources again and mark dead ones broken.

A pass takes up to RECHECK_BATCH active resources not checked within RECHECK_AFTER_DAYS
(never-checked first, then oldest) and runs them through expensive vetting's own checks:
`vetting.fetch_all` (robots.txt, HTTP status, login walls, paywalls, with 8.2's retries) and
`vetting.extract_all` (the page must still extract to MIN_WORDS of text). Freshness isn't
re-checked: the resource passed it when it was found, and its age alone isn't a fault.

Outcomes, written with store.record_check():
- alive: last_checked_at = now, failures reset. This is what keeps a library inside
  LIBRARY_MAX_AGE_DAYS without rediscovering it.
- dead for sure (HTTP 404/410, robots.txt now disallows us, a login wall or a paywall):
  broken at once.
- anything else (timeouts, 5xx, 403/429, a page that no longer extracts): one more failure,
  last_checked_at kept so the next pass tries again; RECHECK_MAX_FAILURES in a row → broken.

A broken resource's documents get status broken, so the tutor's search (which only reads
ready documents) stops citing it, and get_library() stops counting it. Each library that
listed it and now has fewer than LIBRARY_MIN_RESOURCES fresh resources gets a discovery job
(reason recheck) for the worker. A page whose text changed is counted and logged but not
re-ingested: that happens when its library is next rediscovered.

Usage (local stack, .env.test):

    python -m discovery.recheck                      # one pass
    python -m discovery.recheck --dry-run --limit 20 # check, write nothing
    python -m discovery.recheck --older-than-days 0  # every active resource

The worker (discovery/worker.py) also runs a pass every RECHECK_EVERY_HOURS.
"""

import argparse
import asyncio
import logging
import sys
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING

import httpx

from discovery import config, logs, vetting
from discovery.models import (
    Candidate,
    Level,
    QueryIntent,
    RejectionReason,
    SearchQuery,
    Source,
    Volatility,
)

if TYPE_CHECKING:
    from supabase import AsyncClient

    from discovery.store import StoredResource

log = logging.getLogger(__name__)

# Candidate needs the query that found it; a re-check has none.
_RECHECK_QUERY = SearchQuery(text="(re-check)", intent=QueryIntent.EXPLAINED)

# Rejections that mean the page is gone or closed to us, not that this attempt was unlucky.
_HARD_REASONS = {
    RejectionReason.ROBOTS_DISALLOWED,
    RejectionReason.LOGIN_WALL,
    RejectionReason.PAYWALL,
}
_HARD_HTTP = {"HTTP 404", "HTTP 410"}


@dataclass
class CheckOutcome:
    resource: "StoredResource"
    error: str | None = None  # None = alive
    hard: bool = False  # the error means dead at once
    changed: bool = False  # alive, but its text's content_hash differs from the stored one

    @property
    def broken(self) -> bool:
        """Whether this check makes the resource broken."""
        if self.error is None:
            return False
        return self.hard or self.resource.check_failures + 1 >= config.RECHECK_MAX_FAILURES


@dataclass
class RecheckSummary:
    outcomes: list[CheckOutcome] = field(default_factory=list)
    requeued: list[tuple[int, Level]] = field(default_factory=list)  # libraries sent to discovery

    def count(self) -> dict[str, int]:
        o = self.outcomes
        return {
            "checked": len(o),
            "alive": sum(x.error is None for x in o),
            "changed": sum(x.changed for x in o),
            "failed": sum(x.error is not None and not x.broken for x in o),
            "broken": sum(x.broken for x in o),
            "requeued": len(self.requeued),
        }


async def check_resources(
    resources: list["StoredResource"], *, client: httpx.AsyncClient | None = None
) -> list[CheckOutcome]:
    """Fetch and extract each resource like expensive vetting does; no DB access. `client`
    is the HTTP client (vetting.new_client() when None)."""
    candidates = [
        Candidate(
            url=r.url,
            url_canonical=r.url_canonical,
            title=r.title,
            source=Source(r.source),
            query=_RECHECK_QUERY,
        )
        for r in resources
    ]
    fetched = await vetting.fetch_all(candidates, client=client)
    # Volatility.LOW has no age cutoff: freshness isn't what's being checked
    await asyncio.to_thread(vetting.extract_all, fetched, Volatility.LOW)

    outcomes = []
    for r, c in zip(resources, candidates, strict=True):
        rej = c.rejection
        if rej is None:
            changed = bool(r.content_hash and c.content_hash != r.content_hash)
            outcomes.append(CheckOutcome(r, changed=changed))
            continue
        hard = rej.reason in _HARD_REASONS or (
            rej.reason == RejectionReason.HTTP_ERROR and rej.detail in _HARD_HTTP
        )
        error = f"{rej.reason}: {rej.detail}" if rej.detail else str(rej.reason)
        outcomes.append(CheckOutcome(r, error=error, hard=hard))
    return outcomes


async def recheck(
    client: "AsyncClient",
    *,
    older_than: timedelta = timedelta(days=config.RECHECK_AFTER_DAYS),
    limit: int = config.RECHECK_BATCH,
    dry_run: bool = False,
) -> RecheckSummary:
    """One pass over the resources due for a check. `dry_run` checks and logs, writes nothing."""
    from discovery import store

    resources = await store.get_resources_due(client, older_than, limit)
    summary = RecheckSummary(outcomes=await check_resources(resources))
    broken_ids = []
    for o in summary.outcomes:
        r = o.resource
        outcome = "alive" if o.error is None else "broken" if o.broken else "failed"
        log.log(
            logging.WARNING if o.broken else logging.INFO,
            "re-check %s: %s%s",
            outcome,
            r.url,
            f" ({o.error})" if o.error else "",
            extra={
                "event": "resource_checked",
                "resource_id": r.id,
                "outcome": outcome,
                "error": o.error,
                "check_failures": r.check_failures + (o.error is not None),
                "changed": o.changed,
            },
        )
        if o.broken:
            broken_ids.append(r.id)
        if not dry_run:
            await store.record_check(client, r, error=o.error, broken=o.broken)

    if broken_ids and not dry_run:
        for domain_id, level in await store.library_keys_of(client, broken_ids):
            library = await store.get_library(client, domain_id, level)
            if len(library) >= config.LIBRARY_MIN_RESOURCES:
                continue
            job_id = await store.enqueue_job(client, domain_id, level, "recheck")
            summary.requeued.append((domain_id, level))
            log.info(
                "library (%d, %s) down to %d fresh resources: rediscovery %s",
                domain_id,
                level,
                len(library),
                f"queued as job {job_id}" if job_id else "already queued",
                extra={"event": "library_requeued", "exam_domain_id": domain_id, "job_id": job_id},
            )
    log.info("re-check pass done", extra={"event": "recheck_done", **summary.count()})
    return summary


# --- CLI --------------------------------------------------------------------------------------


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m discovery.recheck", description=__doc__.split("\n")[0]
    )
    p.add_argument("--limit", type=int, default=config.RECHECK_BATCH)
    p.add_argument(
        "--older-than-days",
        type=float,
        default=config.RECHECK_AFTER_DAYS,
        help="check resources last checked longer ago than this (default %(default)s)",
    )
    p.add_argument("--dry-run", action="store_true", help="check and report; write nothing")
    p.add_argument("--log-json", action="store_true", help="structured JSON logs on stderr")
    return p.parse_args(argv)


async def _main(args: argparse.Namespace) -> int:
    from discovery import store

    client = await store.get_client()
    summary = await recheck(
        client,
        older_than=timedelta(days=args.older_than_days),
        limit=args.limit,
        dry_run=args.dry_run,
    )
    for o in summary.outcomes:
        if o.error is not None or o.changed:
            what = "BROKEN" if o.broken else "failed" if o.error else "changed"
            print(f"{what:8} {o.resource.url}" + (f"\n         {o.error}" if o.error else ""))
    print(", ".join(f"{k} {v}" for k, v in summary.count().items()))
    for domain_id, level in summary.requeued:
        print(f"queued rediscovery: exam domain {domain_id}, {level}")
    if args.dry_run:
        print("(dry run: nothing written)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logs.configure(
        json_output=args.log_json, level=logging.INFO if args.log_json else logging.WARNING
    )
    return asyncio.run(_main(args))


if __name__ == "__main__":
    sys.exit(main())
