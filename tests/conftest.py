"""Shared fixtures. Most are for tests against the local Supabase stack (.env.test):
tests/test_store.py, tests/test_ingest.py, tests/test_jobs.py and tests/test_recheck.py.

Needs `supabase start` in ~/rag-test with the discovery migration applied. Skipped when the
stack is unreachable. Refuses to run against anything but localhost, since `.env` is the
hosted project. Every row a test writes is registered with `cleanup` and deleted afterwards.
"""

from urllib.parse import urlsplit

import httpx
import pytest

from discovery import retry, store

ENV_FILE = ".env.test"


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    """Retries (discovery/retry.py) happen at once in tests; tests/test_retry.py tests delays."""
    monkeypatch.setattr(retry, "backoff_delay", lambda attempt, base=0, cap=0: 0.0)


def _local_settings() -> tuple[str, str]:
    try:
        url, key = store.supabase_settings(ENV_FILE)
    except (FileNotFoundError, RuntimeError) as e:
        pytest.skip(f"{ENV_FILE}: {e}")
    host = urlsplit(url).hostname
    assert host in {"127.0.0.1", "localhost"}, f"{ENV_FILE} must point at the local stack: {url}"
    try:
        httpx.get(f"{url}/rest/v1/", headers={"apikey": key}, timeout=2)
    except httpx.HTTPError:
        pytest.skip("local Supabase stack is not running (supabase start in ~/rag-test)")
    return url, key


@pytest.fixture
async def db():
    _local_settings()
    return await store.get_client(ENV_FILE)


@pytest.fixture
async def domain(db):
    resp = await db.table("exam_domains").select("id,certification_id").limit(1).execute()
    if not resp.data:
        pytest.skip("no exam_domains in the local DB (run supabase db reset to seed)")
    return resp.data[0]


@pytest.fixture
async def cleanup(db):
    """Collects what a test wrote; deletes it afterwards even if the test failed."""
    made = {"urls": [], "runs": [], "jobs": []}
    yield made
    if made["jobs"]:
        await db.table("discovery_jobs").delete().in_("id", made["jobs"]).execute()
    if made["urls"]:
        # Ingested documents first: deleting a resource only nulls documents.resource_id.
        ids = [
            r["id"]
            for r in (
                await db.table("resources")
                .select("id")
                .in_("url_canonical", made["urls"])
                .execute()
            ).data
        ]
        docs = [
            d["id"]
            for d in (
                await db.table("documents").select("id").in_("resource_id", ids).execute()
            ).data
        ]
        if docs:
            await db.table("document_chunks").delete().in_("document_id", docs).execute()
            await db.table("documents").delete().in_("id", docs).execute()
        await db.table("resources").delete().in_("url_canonical", made["urls"]).execute()
    if made["runs"]:
        await db.table("discovery_runs").delete().in_("id", made["runs"]).execute()
