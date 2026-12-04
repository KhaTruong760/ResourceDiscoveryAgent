"""Phase 8.1: the discovery_jobs queue (local DB) and the worker (with discovery faked).

Needs the local stack with migrations/20261203000000_discovery_jobs.sql applied; skipped
when it's down. The worker claims any due job, so tests that run it skip when the queue
holds jobs they didn't make. Every job and run a test makes is deleted afterwards.
"""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from discovery import config, run, store, worker
from discovery.models import DiscoveryInput, Level, RunLog, RunStatus


@pytest.fixture
async def leaves(db):
    """{certification_id: [leaf exam domain ids]} for two certifications."""
    resp = await db.table("exam_domains").select("id,certification_id,parent_id").execute()
    parents = {r["parent_id"] for r in resp.data}
    by_cert: dict[int, list[int]] = {}
    for r in sorted(resp.data, key=lambda r: r["id"]):
        if r["id"] not in parents:
            by_cert.setdefault(r["certification_id"], []).append(r["id"])
    if len(by_cert) < 2:
        pytest.skip("needs exam domains of two certifications")
    return dict(list(by_cert.items())[:2])


@pytest.fixture
async def empty_queue(db):
    """Skip rather than touch jobs this test didn't make."""
    resp = (
        await db.table("discovery_jobs").select("id").in_("status", ["queued", "running"]).execute()
    )
    if resp.data:
        pytest.skip(f"{len(resp.data)} open job(s) in the local queue")


async def open_jobs(db, ids):
    resp = await db.table("discovery_jobs").select("*").in_("id", ids).order("id").execute()
    return [store.Job.model_validate(r) for r in resp.data]


async def test_enqueue_enrollment_queues_each_leaf_domain_once(db, cleanup, empty_queue):
    resp = (
        await db.table("enrollments")
        .select("id,user_id,certification_id")
        .eq("status", "active")
        .limit(1)
        .execute()
    )
    if not resp.data:
        pytest.skip("no active enrollment")
    e = resp.data[0]
    profile = (
        await db.table("learner_profiles")
        .select("experience_level")
        .eq("user_id", e["user_id"])
        .execute()
    ).data
    level = (profile[0]["experience_level"] if profile else None) or "beginner"

    n = await store.enqueue_enrollment(db, e["id"])
    jobs = (
        await db.table("discovery_jobs").select("*").eq("enrollment_id", e["id"]).execute()
    ).data
    cleanup["jobs"].extend(j["id"] for j in jobs)

    domains = (
        await db.table("exam_domains")
        .select("id,parent_id")
        .eq("certification_id", e["certification_id"])
        .execute()
    ).data
    parents = {d["parent_id"] for d in domains}
    leaf_ids = sorted(d["id"] for d in domains if d["id"] not in parents)
    assert n == len(jobs) == len(leaf_ids) > 0
    assert sorted(j["exam_domain_id"] for j in jobs) == leaf_ids
    assert {(j["level"], j["reason"], j["status"], j["user_id"]) for j in jobs} == {
        (level, "enrollment", "queued", e["user_id"])
    }
    # an open job per key already: enqueueing again adds nothing
    assert await store.enqueue_enrollment(db, e["id"]) == 0


async def test_reactivated_enrollment_enqueues_through_the_trigger(db, cleanup, empty_queue):
    resp = await db.table("enrollments").select("id").eq("status", "active").limit(1).execute()
    if not resp.data:
        pytest.skip("no active enrollment")
    eid = resp.data[0]["id"]
    try:
        await db.table("enrollments").update({"status": "paused"}).eq("id", eid).execute()
        await db.table("enrollments").update({"status": "active"}).eq("id", eid).execute()
    finally:
        await db.table("enrollments").update({"status": "active"}).eq("id", eid).execute()
        jobs = (
            await db.table("discovery_jobs").select("id").eq("enrollment_id", eid).execute()
        ).data
        cleanup["jobs"].extend(j["id"] for j in jobs)
    assert jobs


async def test_claim_runs_one_job_per_certification(db, cleanup, leaves, empty_queue):
    (cert_a, domains_a), (cert_b, domains_b) = leaves.items()
    if len(domains_a) < 2:
        pytest.skip("needs two leaf domains in one certification")
    a1 = await store.enqueue_job(db, domains_a[0], Level.ADVANCED, "manual")
    a2 = await store.enqueue_job(db, domains_a[1], Level.ADVANCED, "manual")
    b1 = await store.enqueue_job(db, domains_b[0], Level.ADVANCED, "manual")
    cleanup["jobs"].extend([a1, a2, b1])
    assert await store.enqueue_job(db, domains_a[0], Level.ADVANCED, "manual") is None

    first = await store.claim_job(db, "w1")
    second = await store.claim_job(db, "w2")
    assert (first.id, second.id) == (a1, b1)  # a2 waits: its certification has a running job
    assert first.status == "running" and first.attempts == 1 and first.worker == "w1"
    assert await store.claim_job(db, "w3") is None

    await store.finish_job(db, a1, "done")
    third = await store.claim_job(db, "w1")
    assert third.id == a2
    # a closed job frees its key
    reopened = await store.enqueue_job(db, domains_a[0], Level.ADVANCED, "manual")
    cleanup["jobs"].append(reopened)
    assert reopened is not None


async def test_retry_waits_and_a_dead_workers_job_is_requeued(db, cleanup, leaves, empty_queue):
    domain = next(iter(leaves.values()))[0]
    job_id = await store.enqueue_job(db, domain, Level.ADVANCED, "manual")
    cleanup["jobs"].append(job_id)
    job = await store.claim_job(db, "w1")
    assert job.id == job_id

    later = datetime.now(UTC) + timedelta(minutes=5)
    await store.finish_job(db, job_id, "queued", error="boom", retry_at=later)
    assert await store.claim_job(db, "w1") is None  # not due yet

    # due again, claimed, then its worker dies: started long ago
    await (
        db.table("discovery_jobs")
        .update({"run_after": datetime.now(UTC).isoformat()})
        .eq("id", job_id)
        .execute()
    )
    assert (await store.claim_job(db, "w1")).attempts == 2
    stale = datetime.now(UTC) - timedelta(seconds=config.JOB_STALE_AFTER_S + 60)
    await (
        db.table("discovery_jobs")
        .update({"started_at": stale.isoformat()})
        .eq("id", job_id)
        .execute()
    )
    job = await store.claim_job(db, "w2")
    assert (job.id, job.attempts, job.worker) == (job_id, 3, "w2")

    # the third attempt dies too: out of attempts, so failed rather than requeued
    await (
        db.table("discovery_jobs")
        .update({"started_at": stale.isoformat()})
        .eq("id", job_id)
        .execute()
    )
    assert await store.claim_job(db, "w3") is None
    (job,) = await open_jobs(db, [job_id])
    assert job.status == "failed" and "w2 stopped responding" in job.error


# --- worker, discovery faked ------------------------------------------------------------------


@pytest.fixture
def fake_discovery(db, cleanup, monkeypatch):
    """discover_and_store that saves a run row with the status in `outcomes` (by domain;
    an exception is raised) instead of discovering."""
    outcomes: dict[int, RunStatus | Exception] = {}
    seen: list[DiscoveryInput] = []

    async def discover_and_store(client, input, *, embedder, **kw):
        seen.append(input)
        outcome = outcomes.get(input.exam_domain_id, RunStatus.COMPLETED)
        if isinstance(outcome, Exception):
            raise outcome
        r = RunLog(input=input)
        r.finish(outcome, "search down" if outcome == RunStatus.FAILED else None)
        await store.save_run(client, r)
        cleanup["runs"].append(str(r.id))
        return run.RunResult(run=r)

    monkeypatch.setattr(run, "discover_and_store", discover_and_store)

    async def under_cap(client):
        return False

    monkeypatch.setattr(worker, "over_daily_cap", under_cap)
    return outcomes, seen


async def test_worker_runs_due_jobs_and_retries_failures(
    db, cleanup, leaves, empty_queue, fake_discovery
):
    outcomes, seen = fake_discovery
    (_, domains_a), (_, domains_b) = leaves.items()
    ok = await store.enqueue_job(db, domains_a[0], Level.ADVANCED, "manual", user_id=None)
    bad = await store.enqueue_job(db, domains_b[0], Level.ADVANCED, "manual")
    cleanup["jobs"].extend([ok, bad])
    outcomes[domains_b[0]] = RunStatus.FAILED

    ended = await worker.run_worker(
        db, embedder=None, worker_id="test", once=True, recheck_every=None, poll_s=0.05
    )
    assert ended == {"done": 1, "queued": 1}
    done, retry = await open_jobs(db, [ok, bad])
    assert done.status == "done" and done.run_status == "completed" and done.run_id
    assert done.finished_at is not None and done.worker is None
    assert retry.status == "queued" and retry.error == "search down"
    assert retry.run_after > datetime.now(UTC) + timedelta(seconds=config.JOB_RETRY_BASE_S - 30)
    assert {(i.exam_domain_id, i.level) for i in seen} == {
        (domains_a[0], Level.ADVANCED),
        (domains_b[0], Level.ADVANCED),
    }


async def test_out_of_attempts_and_crashes_fail_the_job(
    db, cleanup, leaves, empty_queue, fake_discovery
):
    outcomes, _ = fake_discovery
    domain = next(iter(leaves.values()))[0]
    job_id = await store.enqueue_job(db, domain, Level.ADVANCED, "manual")
    cleanup["jobs"].append(job_id)
    outcomes[domain] = RuntimeError("bug")
    job = await store.claim_job(db, "test")
    job.attempts = config.JOB_MAX_ATTEMPTS

    assert await worker.process_job(db, None, job) == "failed"
    (job,) = await open_jobs(db, [job_id])
    assert job.status == "failed" and job.error == "RuntimeError: bug" and job.run_id is None


async def test_worker_stops_on_signal_after_running_jobs(
    db, cleanup, leaves, empty_queue, fake_discovery
):
    domain = next(iter(leaves.values()))[0]
    job_id = await store.enqueue_job(db, domain, Level.ADVANCED, "manual")
    cleanup["jobs"].append(job_id)
    stop = asyncio.Event()

    async def stop_soon():
        await asyncio.sleep(0.3)
        stop.set()

    stopper = asyncio.create_task(stop_soon())
    ended = await worker.run_worker(
        db, embedder=None, worker_id="test", recheck_every=None, poll_s=0.05, stop=stop
    )
    await stopper
    assert ended == {"done": 1}


async def test_daily_cap_reads_todays_runs(monkeypatch):
    since = []

    async def spend(client, s):
        since.append(s)
        return config.DAILY_COST_CAP_USD

    monkeypatch.setattr(store, "spend_since", spend)
    assert await worker.over_daily_cap(None)
    assert since[0].hour == 0 and since[0].tzinfo is UTC


def test_retry_delay_doubles():
    base = config.JOB_RETRY_BASE_S
    assert [worker.retry_delay(n).total_seconds() for n in (1, 2, 3)] == [base, 2 * base, 4 * base]


def test_cli_parses_commands():
    assert worker._parse_args(["run", "--once"]).once
    args = worker._parse_args(["enqueue", "--exam-domain-id", "2", "--level", "beginner"])
    assert (args.exam_domain_id, args.level) == (2, Level.BEGINNER)
    assert worker._parse_args(["enqueue", "--all-active"]).all_active
