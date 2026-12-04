"""Background discovery for approved plans (Phase 8.1): the discovery_jobs queue and its worker.

The tutor has no plan tables, so an active enrollment is the approved plan. When an
enrollment becomes active, a trigger on public.enrollments (migrations/20261203000000_...)
queues one job per leaf exam domain of its certification at the learner's experience_level
(beginner when unset). A key with an open job isn't queued twice, so many learners enrolling
in the same certification cost one discovery per (domain, level).

The worker claims due jobs (store.claim_job) and runs each through
`run.discover_and_store`: a fresh library is a free library_hit; otherwise the run
discovers, ingests and stores the library, and is logged in discovery_runs.
- Up to WORKER_CONCURRENCY jobs at once, never two of one certification (documents are per
  certification, and ingest's lookup-then-insert isn't atomic).
- A failed run (status failed, or an exception) is retried with backoff (JOB_RETRY_BASE_S,
  doubling) until JOB_MAX_ATTEMPTS, then the job is failed. completed, under_resourced and
  library_hit runs finish the job: an under-resourced set is still a set, and repeating it
  now would find the same pages.
- A job whose worker died is requeued after JOB_STALE_AFTER_S (in the claim).
- No new job is claimed once today's (UTC) discovery_runs cost DAILY_COST_CAP_USD; each
  run is itself held to RUN_COST_CAP_USD.
- Every RECHECK_EVERY_HOURS a re-check pass runs (discovery/recheck.py, 8.3); libraries it
  leaves short come back as jobs with reason recheck.
- SIGINT/SIGTERM stop claiming and wait for the running jobs.

Usage (local stack, .env.test; ingest needs the tutor repo, like discovery.run):

    python -m discovery.worker run                 # poll until stopped
    python -m discovery.worker run --once          # drain the due jobs, then exit
    python -m discovery.worker enqueue --enrollment-id 4
    python -m discovery.worker enqueue --all-active   # backfill enrollments made before 8.1
    python -m discovery.worker enqueue --exam-domain-id 2 --level beginner
    python -m discovery.worker status
"""

import argparse
import asyncio
import logging
import os
import signal
import socket
import sys
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from discovery import config, logs, recheck
from discovery.models import Level, RunStatus

if TYPE_CHECKING:
    from supabase import AsyncClient

    from discovery.ingest import Embedder
    from discovery.store import Job

log = logging.getLogger(__name__)


def retry_delay(attempts: int) -> timedelta:
    """Backoff before the next attempt of a job that has had `attempts`."""
    return timedelta(seconds=config.JOB_RETRY_BASE_S * 2 ** max(attempts - 1, 0))


async def process_job(client: "AsyncClient", embedder: "Embedder", job: "Job") -> str:
    """Run one claimed job and close it (done, failed, or queued again for a retry).
    Returns the job's new status. Never raises: the job row records what went wrong."""
    from discovery import run, store

    with logs.bind(job_id=job.id, exam_domain_id=job.exam_domain_id, level=job.level.value):
        log.info(
            "job %d started (attempt %d, %s)",
            job.id,
            job.attempts,
            job.reason,
            extra={"event": "job_started", "attempt": job.attempts, "reason": job.reason},
        )
        run_id = run_status = error = None
        try:
            input = await store.get_discovery_input(
                client, job.exam_domain_id, job.level, user_id=job.user_id
            )
            existing = await store.get_near_dup_index(client)
            result = await run.discover_and_store(
                client, input, embedder=embedder, existing=existing
            )
            run_id, run_status = result.run.id, result.run.status
            errors = [result.run.error, result.save_error and f"run not saved: {result.save_error}"]
            error = "; ".join(e for e in errors if e) or None
            ok = run_status != RunStatus.FAILED
        except Exception as e:
            log.exception("job %d crashed", job.id)
            error, ok = f"{type(e).__name__}: {e}", False

        if ok:
            status, retry_at = "done", None
        elif job.attempts < config.JOB_MAX_ATTEMPTS:
            status, retry_at = "queued", datetime.now(UTC) + retry_delay(job.attempts)
        else:
            status, retry_at = "failed", None
        try:
            await store.finish_job(
                client,
                job.id,
                status,
                run_id=run_id,
                run_status=run_status.value if run_status else None,
                error=error,
                retry_at=retry_at,
            )
        except Exception:
            # the claim requeues it once JOB_STALE_AFTER_S passes
            log.exception("could not close job %d", job.id)
        log.log(
            logging.INFO if ok else logging.WARNING,
            "job %d %s%s",
            job.id,
            status,
            f" (retry at {retry_at:%H:%M:%S})" if retry_at else "",
            extra={
                "event": "job_finished",
                "status": status,
                "run_id": str(run_id) if run_id else None,
                "run_status": run_status.value if run_status else None,
                "error": error,
            },
        )
        return status


async def over_daily_cap(client: "AsyncClient") -> bool:
    from discovery import store

    midnight = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    spent = await store.spend_since(client, midnight)
    if spent >= config.DAILY_COST_CAP_USD:
        log.warning(
            "daily cost cap reached: $%.2f of $%.2f; not claiming jobs",
            spent,
            config.DAILY_COST_CAP_USD,
            extra={"event": "daily_cost_cap", "cost_usd": spent},
        )
        return True
    return False


async def run_worker(
    client: "AsyncClient",
    embedder: "Embedder",
    *,
    worker_id: str,
    concurrency: int = config.WORKER_CONCURRENCY,
    poll_s: float = config.WORKER_POLL_S,
    once: bool = False,
    recheck_every: timedelta | None = timedelta(hours=config.RECHECK_EVERY_HOURS),
    stop: asyncio.Event | None = None,
) -> dict[str, int]:
    """Claim and run jobs until `stop` is set, or with `once` until no due job is left.
    Returns how many jobs ended in each status."""
    from discovery import store

    stop = stop or asyncio.Event()
    running: set[asyncio.Task] = set()
    ended: dict[str, int] = {}
    next_recheck = datetime.now(UTC) if recheck_every else None

    def track(task: asyncio.Task) -> None:
        running.add(task)
        task.add_done_callback(running.discard)

    def tally(task: asyncio.Task) -> None:
        if not task.cancelled() and task.exception() is None and task.get_name() == "job":
            ended[task.result()] = ended.get(task.result(), 0) + 1

    with logs.bind(worker=worker_id):
        stopping = asyncio.create_task(stop.wait())
        log.info("worker started", extra={"event": "worker_started", "concurrency": concurrency})
        while not stop.is_set():
            if next_recheck and datetime.now(UTC) >= next_recheck and not once:
                next_recheck = datetime.now(UTC) + recheck_every
                track(asyncio.create_task(_recheck_pass(client), name="recheck"))

            claimed = False
            jobs = sum(t.get_name() == "job" for t in running)
            while jobs < concurrency and not stop.is_set():
                try:
                    if await over_daily_cap(client):
                        break
                    job = await store.claim_job(client, worker_id)
                except Exception:
                    log.exception("could not claim a job")
                    break
                if job is None:
                    break
                claimed = True
                jobs += 1
                task = asyncio.create_task(process_job(client, embedder, job), name="job")
                task.add_done_callback(tally)
                track(task)

            if once and not claimed and not running:
                break  # nothing due (or the cap is reached) and nothing left to wait for
            # wake when a task ends (a slot or its certification is free), on stop, or to poll
            await asyncio.wait(
                [*running, stopping], timeout=poll_s, return_when=asyncio.FIRST_COMPLETED
            )

        stopping.cancel()
        if running:
            log.info("waiting for %d running task(s)", len(running))
            await asyncio.gather(*running, return_exceptions=True)
        log.info("worker stopped", extra={"event": "worker_stopped", **ended})
    return ended


async def _recheck_pass(client: "AsyncClient") -> None:
    try:
        await recheck.recheck(client)
    except Exception:
        log.exception("re-check pass failed")


# --- CLI --------------------------------------------------------------------------------------


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m discovery.worker", description=__doc__.split("\n")[0]
    )
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="claim and run queued jobs")
    r.add_argument("--once", action="store_true", help="drain the due jobs, then exit")
    r.add_argument("--concurrency", type=int, default=config.WORKER_CONCURRENCY)
    r.add_argument(
        "--recheck-every-hours",
        type=float,
        default=config.RECHECK_EVERY_HOURS,
        help="re-check pass interval (0 = no re-check; never with --once)",
    )
    r.add_argument("--log-json", action="store_true", help="structured JSON logs on stderr")

    e = sub.add_parser("enqueue", help="queue discovery jobs")
    what = e.add_mutually_exclusive_group(required=True)
    what.add_argument("--enrollment-id", type=int, help="as the enrollment trigger does")
    what.add_argument("--all-active", action="store_true", help="every active enrollment")
    what.add_argument("--exam-domain-id", type=int, help="one domain (needs --level)")
    e.add_argument("--level", type=Level, choices=list(Level))

    sub.add_parser("status", help="job counts by status")
    return p.parse_args(argv)


async def _main(args: argparse.Namespace) -> int:
    from discovery import store

    client = await store.get_client()
    if args.command == "status":
        counts = await store.job_counts(client)
        print(", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "no jobs")
        return 0
    if args.command == "enqueue":
        if args.exam_domain_id is not None:
            if args.level is None:
                print("--exam-domain-id needs --level", file=sys.stderr)
                return 2
            job_id = await store.enqueue_job(client, args.exam_domain_id, args.level, "manual")
            print(f"queued job {job_id}" if job_id else "a job for that key is already open")
            return 0
        ids = (
            [args.enrollment_id]
            if args.enrollment_id
            else await store.active_enrollment_ids(client)
        )
        for enrollment_id in ids:
            n = await store.enqueue_enrollment(client, enrollment_id)
            print(f"enrollment {enrollment_id}: {n} job(s) queued")
        return 0

    from discovery.ingest import TutorEmbedder

    try:
        embedder = TutorEmbedder()  # before any job is claimed: ingest can't run without it
    except FileNotFoundError as e:
        print(f"cannot ingest: {e}", file=sys.stderr)
        return 2
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    ended = await run_worker(
        client,
        embedder,
        worker_id=f"{socket.gethostname()}:{os.getpid()}",
        concurrency=args.concurrency,
        once=args.once,
        recheck_every=timedelta(hours=args.recheck_every_hours)
        if args.recheck_every_hours
        else None,
        stop=stop,
    )
    print("jobs: " + (", ".join(f"{k} {v}" for k, v in sorted(ended.items())) or "none run"))
    return 1 if ended.get("failed") else 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    # the worker runs unattended: its INFO events (jobs, runs, re-checks) are the record
    logs.configure(json_output=getattr(args, "log_json", False), level=logging.INFO)
    return asyncio.run(_main(args))


if __name__ == "__main__":
    sys.exit(main())
