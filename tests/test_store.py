"""Round-trip tests against the local Supabase stack (.env.test). Phase 1 exit check.

Needs `supabase start` in ~/rag-test with the discovery migration applied. Skipped when the
stack is unreachable. Refuses to run against anything but localhost, since `.env` is the
hosted project. Every row it writes uses a unique URL or run id and is deleted afterwards.
"""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from discovery import store
from discovery.models import (
    Candidate,
    DiscoveryInput,
    Judgement,
    Level,
    QueryIntent,
    RejectionReason,
    ResourceType,
    RunLog,
    RunStatus,
    SearchQuery,
    SelectedResource,
    Source,
    Stage,
)


def _candidate(tag: str, n: int, rtype: ResourceType = ResourceType.TEXT) -> Candidate:
    url = f"https://discovery-test.invalid/{tag}/{n}"
    return Candidate(
        url=url + "?utm_source=test",
        url_canonical=url,
        title=f"Test resource {n}",
        source=Source.WEB_SEARCH,
        query=SearchQuery(text="iam policies explained", intent=QueryIntent.EXPLAINED),
        resource_type=rtype,
        published_at=datetime(2025, 3, 1, tzinfo=UTC),
        word_count=850,
        language="en",
        content_hash=f"hash-{tag}-{n}",
        judgement=Judgement(
            relevance=4,
            level_fit="ok",
            quality=5,
            resource_type=rtype,
            has_exercises=False,
            covers_objectives=["IAM policies"],
            reason="Clear walkthrough.",
        ),
    )


def _input(domain: dict, level: Level = Level.BEGINNER) -> DiscoveryInput:
    return DiscoveryInput(
        certification_id=domain["certification_id"],
        certification_slug="test-cert",
        certification_name="Test certification",
        exam_domain_id=domain["id"],
        exam_domain_name="Test domain",
        level=level,
    )


async def test_resource_round_trip(db, cleanup):
    tag = uuid4().hex[:8]
    c = _candidate(tag, 1)
    cleanup["urls"].append(c.url_canonical)
    minhash = [1, 2, 4294967295]

    ids = await store.upsert_resources(db, [c], {c.url_canonical: minhash})
    assert set(ids) == {c.url_canonical}

    stored = (await store.get_resources_by_canonical(db, [c.url_canonical]))[c.url_canonical]
    assert stored.id == ids[c.url_canonical]
    assert stored.url == c.url
    assert stored.domain == "discovery-test.invalid"
    assert stored.resource_type is ResourceType.TEXT
    assert stored.source == "web_search"
    assert stored.published_at == c.published_at
    assert stored.minhash == minhash
    assert stored.status == "active"
    assert stored.last_checked_at is not None

    assert any(r.id == stored.id for r in await store.get_near_dup_index(db))

    # Upsert is keyed by url_canonical: same id, fields updated, status left alone.
    await store.set_resource_status(db, stored.id, "rejected")
    again = _candidate(tag, 1).model_copy(update={"title": "Renamed"})
    ids2 = await store.upsert_resources(db, [again])
    assert ids2 == ids
    stored2 = (await store.get_resources_by_canonical(db, [c.url_canonical]))[c.url_canonical]
    assert stored2.title == "Renamed"
    assert stored2.status == "rejected"
    assert all(r.id != stored.id for r in await store.get_near_dup_index(db))


async def test_library_round_trip(db, domain, cleanup):
    tag = uuid4().hex[:8]
    # Use a level other tests and seeds are unlikely to fill, and start from an empty key.
    level = Level.ADVANCED
    existing = await store.get_library(db, domain["id"], level, fresh_only=False)
    if existing:
        pytest.skip(f"library for domain {domain['id']}/{level} is not empty; won't touch it")

    run = RunLog(input=_input(domain, level))
    cleanup["runs"].append(str(run.id))
    await store.save_run(db, run)

    cands = [
        _candidate(tag, i, t)
        for i, t in enumerate(
            [ResourceType.DOCS, ResourceType.TEXT, ResourceType.INTERACTIVE], start=1
        )
    ]
    cleanup["urls"].extend(c.url_canonical for c in cands)
    ids = await store.upsert_resources(db, cands)
    selected = [
        SelectedResource(candidate=c, rank=i, final_score=1 - i / 10, score_parts={"rerank": 0.3})
        for i, c in enumerate(cands, start=1)
    ]

    try:
        await store.set_library(db, domain["id"], level, selected, ids, run.id)
        lib = await store.get_library(db, domain["id"], level)
        assert [e.rank for e in lib] == [1, 2, 3]
        assert [e.resource.url_canonical for e in lib] == [c.url_canonical for c in cands]
        assert lib[0].run_id == run.id
        assert lib[0].judgement["relevance"] == 4
        assert lib[0].score_parts == {"rerank": 0.3}

        # Broken or stale resources drop out of the fresh view but stay in the table.
        await store.set_resource_status(db, ids[cands[0].url_canonical], "broken")
        old = (datetime.now(UTC) - timedelta(days=365)).isoformat()
        await (
            db.table("resources")
            .update({"last_checked_at": old})
            .eq("id", ids[cands[1].url_canonical])
            .execute()
        )
        fresh = await store.get_library(db, domain["id"], level)
        assert [e.resource.url_canonical for e in fresh] == [cands[2].url_canonical]
        assert len(await store.get_library(db, domain["id"], level, fresh_only=False)) == 3

        # A new selection replaces the old one: dropped resources leave, kept ones re-rank.
        reselected = [selected[2].model_copy(update={"rank": 1})]
        await store.set_library(db, domain["id"], level, reselected, ids, run.id)
        lib = await store.get_library(db, domain["id"], level, fresh_only=False)
        assert [(e.rank, e.resource.url_canonical) for e in lib] == [(1, cands[2].url_canonical)]
    finally:
        await (
            db.table("subtopic_resources")
            .delete()
            .eq("exam_domain_id", domain["id"])
            .eq("level", level.value)
            .in_("resource_id", list(ids.values()))
            .execute()
        )


async def test_run_round_trip(db, domain, cleanup):
    run = RunLog(input=_input(domain))
    cleanup["runs"].append(str(run.id))
    await store.save_run(db, run)
    loaded = await store.get_run(db, run.id)
    assert loaded is not None and loaded.status is RunStatus.RUNNING

    run.queries = [SearchQuery(text="iam basics", intent=QueryIntent.HOW_TO)]
    run.stage_counts = {"retrieved": 52, "after_rerank": 15}
    bad = _candidate("run", 9)
    bad.reject(Stage.FETCH, RejectionReason.TOO_SHORT, "212 words")
    run.record_rejections([bad])
    run.selected_urls = ["https://example.com/a"]
    run.llm_input_tokens, run.search_calls, run.cost_usd = 1200, 4, 0.0123
    run.finish(RunStatus.COMPLETED)
    await store.save_run(db, run)

    loaded = await store.get_run(db, run.id)
    assert loaded == run
    row = (
        await db.table("discovery_runs").select("latency_s").eq("id", str(run.id)).execute()
    ).data[0]
    assert row["latency_s"] == pytest.approx(run.latency_s, abs=1e-3)

    assert await store.get_run(db, uuid4()) is None


async def test_get_discovery_input(db, domain):
    inp = await store.get_discovery_input(
        db, domain["id"], Level.BEGINNER, learning_objectives=["IAM roles"]
    )
    assert inp.exam_domain_id == domain["id"]
    assert inp.certification_id == domain["certification_id"]
    assert inp.certification_slug and inp.certification_name and inp.exam_domain_name
    assert inp.learning_objectives == ["IAM roles"]


async def test_get_discovery_input_unknown_domain(db):
    with pytest.raises(LookupError):
        await store.get_discovery_input(db, -1, Level.BEGINNER)


async def test_discover_and_log_writes_the_run_row(db, domain, cleanup, monkeypatch):
    """5.4 against the local DB: the row exists as running while discover() runs, and holds
    the finished RunLog afterwards (gap-fill stage counts and rejections included)."""
    from discovery import run as run_mod

    input = _input(domain)
    seen_while_running = []

    async def fake_discover(input, *, run, **kw):
        cleanup["runs"].append(str(run.id))
        seen_while_running.append(await store.get_run(db, run.id))
        run.stage_counts = {"retrieved": 60, "gap_fill_1/retrieved": 30, "selected": 7}
        bad = _candidate("dl", 3)
        bad.reject(Stage.SELECT, RejectionReason.NOT_SELECTED, "score 0.575; already 2 from x")
        run.record_rejections([bad])
        run.gap_fill_rounds = 1
        run.unmet_constraints = ["need 1 more interactive"]
        run.finish(RunStatus.UNDER_RESOURCED)
        return run_mod.RunResult(run=run)

    monkeypatch.setattr(run_mod, "discover", fake_discover)
    res = await run_mod.discover_and_log(db, input)

    (during,) = seen_while_running
    assert during is not None and during.status is RunStatus.RUNNING
    loaded = await store.get_run(db, res.run.id)
    assert loaded == res.run
    assert loaded.stage_counts["gap_fill_1/retrieved"] == 30
