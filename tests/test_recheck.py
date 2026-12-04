"""Phase 8.3: the re-check job. Classification with a fake web; the DB writes and the
rediscovery hand-off on the local stack (skipped when it's down)."""

from datetime import UTC, datetime, timedelta

import pytest

from discovery import config, recheck, store
from discovery.models import Level, Volatility
from discovery.store import StoredResource
from discovery.vetting import content_hash, extract_all
from tests.test_vetting import LONG, Site, fetched, page, prose

NOW = datetime(2026, 12, 3, tzinfo=UTC)
ALIVE = page(LONG)


def resource(url, i=1, failures=0, content=None, **kw):
    return StoredResource(
        id=i,
        url=url,
        url_canonical=url.removeprefix("https://"),
        title="IAM roles explained",
        resource_type="text",
        source="web_search",
        domain="a.com",
        content_hash=content,
        status="active",
        check_failures=failures,
        created_at=NOW,
        updated_at=NOW,
        **kw,
    )


async def check(site, *resources):
    async with site.client() as client:
        return await recheck.check_resources(list(resources), client=client)


async def test_dead_pages_are_broken_at_once_flaky_ones_count_a_failure():
    site = Site(
        {
            "https://a.com/alive": (200, {}, ALIVE),
            "https://a.com/gone": (404, {}, ""),
            "https://a.com/removed": (410, {}, ""),
            "https://a.com/busy": (503, {}, ""),
            "https://a.com/forbidden": (403, {}, ""),
            "https://a.com/gutted": (200, {}, page(prose(3))),
        },
        robots={"https://b.com": (200, "User-agent: *\nDisallow: /private")},
    )
    outcomes = await check(
        site,
        *[
            resource(f"https://a.com/{p}", i)
            for i, p in enumerate(["alive", "gone", "removed", "busy", "forbidden", "gutted"])
        ],
        resource("https://b.com/private/page", 9),
    )
    got = {o.resource.url.rsplit("/", 1)[-1]: (o.error, o.hard, o.broken) for o in outcomes}
    assert got["alive"] == (None, False, False)
    assert got["gone"] == ("http_error: HTTP 404", True, True)
    assert got["removed"] == ("http_error: HTTP 410", True, True)
    assert got["page"][1:] == (True, True) and got["page"][0].startswith("robots_disallowed")
    for flaky in ("busy", "forbidden", "gutted"):
        assert got[flaky][1:] == (False, False), flaky  # one failure, not broken yet
    assert got["gutted"][0].startswith("too_short")


async def test_repeated_failures_break_and_changed_text_is_noticed():
    site = Site({"https://a.com/busy": (503, {}, ""), "https://a.com/p": (200, {}, ALIVE)})
    busy = resource("https://a.com/busy", 1, failures=config.RECHECK_MAX_FAILURES - 1)
    same = resource("https://a.com/p", 2)
    (o_busy, o_same) = await check(site, busy, same)
    assert o_busy.broken and not o_busy.hard
    assert o_same.error is None and not o_same.changed  # no stored hash: nothing to compare

    # the stored hash differs from today's text → changed, still alive
    (o,) = await check(site, resource("https://a.com/p", 3, content="old-hash"))
    assert o.error is None and o.changed
    (o,) = await check(site, resource("https://a.com/p", 4, content=content_hash(_text(site))))
    assert not o.changed


def _text(site):
    c = fetched("https://a.com/p", ALIVE)
    extract_all([c], Volatility.LOW)
    return c.extracted_text


def test_summary_counts():
    r = resource("https://a.com/x")
    s = recheck.RecheckSummary(
        outcomes=[
            recheck.CheckOutcome(r),
            recheck.CheckOutcome(r, changed=True),
            recheck.CheckOutcome(r, error="http_error: HTTP 503"),
            recheck.CheckOutcome(r, error="http_error: HTTP 404", hard=True),
        ],
        requeued=[(2, Level.BEGINNER)],
    )
    assert s.count() == {
        "checked": 4,
        "alive": 2,
        "changed": 1,
        "failed": 1,
        "broken": 1,
        "requeued": 1,
    }


# --- local DB ---------------------------------------------------------------------------------


async def _insert(db, tag, n, **cols):
    url = f"https://discovery-test.invalid/recheck/{tag}/{n}"
    row = {
        "url": url,
        "url_canonical": url.removeprefix("https://"),
        "title": f"recheck test {n}",
        "resource_type": "text",
        "source": "web_search",
        "domain": "discovery-test.invalid",
        "last_checked_at": datetime.now(UTC).isoformat(),
        **cols,
    }
    resp = await db.table("resources").insert(row).select("*").execute()
    return StoredResource.model_validate(resp.data[0])


async def test_resources_due_are_active_and_unchecked_for_long(db, cleanup):
    tag = datetime.now(UTC).strftime("%H%M%S%f")
    old = (datetime.now(UTC) - timedelta(days=400)).isoformat()
    due = await _insert(db, tag, 1, last_checked_at=old)
    never = await _insert(db, tag, 2, last_checked_at=None)
    fresh = await _insert(db, tag, 3)
    broken = await _insert(db, tag, 4, last_checked_at=old, status="broken")
    cleanup["urls"].extend(r.url_canonical for r in (due, never, fresh, broken))

    got = await store.get_resources_due(db, timedelta(days=365), limit=1000)
    ids = [r.id for r in got]
    assert never.id in ids and due.id in ids
    assert fresh.id not in ids and broken.id not in ids
    assert ids.index(never.id) < ids.index(due.id)  # never checked first


async def test_recheck_writes_outcomes_and_requeues_a_short_library(
    db, cleanup, domain, monkeypatch
):
    level = Level.ADVANCED
    existing = (
        await db.table("subtopic_resources")
        .select("resource_id")
        .eq("exam_domain_id", domain["id"])
        .eq("level", level.value)
        .execute()
    ).data
    open_jobs = (
        await db.table("discovery_jobs")
        .select("id")
        .eq("exam_domain_id", domain["id"])
        .eq("level", level.value)
        .in_("status", ["queued", "running"])
        .execute()
    ).data
    if existing or open_jobs:
        pytest.skip(f"the ({domain['id']}, {level}) library or its job is in use")

    tag = datetime.now(UTC).strftime("%H%M%S%f")
    old = (datetime.now(UTC) - timedelta(days=60)).isoformat()
    alive = await _insert(db, tag, 1, last_checked_at=old, check_failures=1)
    flaky = await _insert(db, tag, 2, last_checked_at=old)
    dead = await _insert(db, tag, 3, last_checked_at=old)
    mine = [alive, flaky, dead]
    cleanup["urls"].extend(r.url_canonical for r in mine)
    doc = (
        await db.table("documents")
        .insert(
            {
                "certification_id": domain["certification_id"],
                "title": "recheck test",
                "blob_path": dead.url_canonical,
                "status": "ready",
                "resource_id": dead.id,
            }
        )
        .select("id")
        .execute()
    ).data[0]
    await (
        db.table("subtopic_resources")
        .insert(
            [
                {
                    "exam_domain_id": domain["id"],
                    "level": level.value,
                    "resource_id": r.id,
                    "rank": i,
                    "final_score": 0.5,
                }
                for i, r in enumerate(mine, 1)
            ]
        )
        .execute()
    )

    async def due(client, older_than, limit):  # only ours: never touch real resources
        return mine

    async def checked(resources, client=None):
        return [
            recheck.CheckOutcome(alive),
            recheck.CheckOutcome(flaky, error="http_error: HTTP 503"),
            recheck.CheckOutcome(dead, error="http_error: HTTP 404", hard=True),
        ]

    monkeypatch.setattr(store, "get_resources_due", due)
    monkeypatch.setattr(recheck, "check_resources", checked)
    summary = await recheck.recheck(db)
    jobs = (
        await db.table("discovery_jobs")
        .select("id,reason,status")
        .eq("exam_domain_id", domain["id"])
        .eq("level", level.value)
        .in_("status", ["queued", "running"])
        .execute()
    ).data
    cleanup["jobs"].extend(j["id"] for j in jobs)

    rows = {
        r["id"]: r
        for r in (
            await db.table("resources")
            .select("id,status,check_failures,last_check_error,last_checked_at")
            .in_("id", [r.id for r in mine])
            .execute()
        ).data
    }
    a, f, d = rows[alive.id], rows[flaky.id], rows[dead.id]
    assert (a["status"], a["check_failures"], a["last_check_error"]) == ("active", 0, None)
    assert datetime.fromisoformat(a["last_checked_at"]) > datetime.now(UTC) - timedelta(minutes=5)
    assert (f["status"], f["check_failures"], f["last_check_error"]) == (
        "active",
        1,
        "http_error: HTTP 503",
    )
    assert datetime.fromisoformat(f["last_checked_at"]) < datetime.now(UTC) - timedelta(days=59)
    assert (d["status"], d["check_failures"]) == ("broken", 1)
    doc_status = (await db.table("documents").select("status").eq("id", doc["id"]).execute()).data
    assert doc_status == [{"status": "broken"}]

    # 2 fresh resources left < LIBRARY_MIN_RESOURCES → rediscovery queued
    assert summary.requeued == [(domain["id"], level)]
    assert [(j["reason"], j["status"]) for j in jobs] == [("recheck", "queued")]
    assert summary.count()["broken"] == 1


async def test_dry_run_writes_nothing(db, cleanup, monkeypatch):
    tag = datetime.now(UTC).strftime("%H%M%S%f")
    r = await _insert(db, tag, 1, last_checked_at=None)
    cleanup["urls"].append(r.url_canonical)

    async def due(client, older_than, limit):
        return [r]

    async def checked(resources, client=None):
        return [recheck.CheckOutcome(r, error="http_error: HTTP 404", hard=True)]

    monkeypatch.setattr(store, "get_resources_due", due)
    monkeypatch.setattr(recheck, "check_resources", checked)
    summary = await recheck.recheck(db, dry_run=True)
    row = (
        await db.table("resources").select("status,check_failures").eq("id", r.id).execute()
    ).data
    assert row == [{"status": "active", "check_failures": 0}]
    assert summary.count()["broken"] == 1 and summary.requeued == []
