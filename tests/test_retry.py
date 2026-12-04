"""Phase 8.2: retries with backoff, rate limits and structured logs."""

import json
import logging
from datetime import UTC, datetime

import httpx
import pytest
from tavily.errors import InvalidAPIKeyError, UsageLimitExceededError

from discovery import config, logs, retry
from discovery.models import QueryIntent, RejectionReason, SearchQuery
from discovery.retrievers import web_search
from discovery.retrievers.base import RetrievalError
from tests.test_retrievers import FakeTavily, result
from tests.test_vetting import ARTICLE, Site, fetch


def status_error(code, headers=None):
    request = httpx.Request("GET", "https://a.com")
    response = httpx.Response(code, headers=headers or {}, request=request)
    return httpx.HTTPStatusError(f"HTTP {code}", request=request, response=response)


class Flaky:
    """Raises the given errors in turn, then returns "ok"."""

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0

    async def __call__(self):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return "ok"


def test_backoff_is_full_jitter_capped(monkeypatch):
    monkeypatch.undo()  # the autouse no_backoff fixture replaces backoff_delay
    for attempt in range(8):
        d = retry.backoff_delay(attempt, base=1.0, cap=5.0)
        assert 0 <= d <= min(5.0, 2**attempt)


def test_parse_retry_after():
    now = datetime(2026, 12, 3, 12, 0, 0, tzinfo=UTC)
    assert retry.parse_retry_after("7") == 7.0
    assert retry.parse_retry_after("Thu, 03 Dec 2026 12:00:30 GMT", now) == 30.0
    assert retry.parse_retry_after("Thu, 03 Dec 2026 11:00:00 GMT", now) == 0.0
    assert retry.parse_retry_after(None) is None and retry.parse_retry_after("soon") is None


def test_transient_http_errors():
    assert retry.is_transient_http(status_error(429))
    assert retry.is_transient_http(status_error(503))
    assert retry.is_transient_http(httpx.ReadTimeout("slow"))
    assert retry.is_transient_http(httpx.ConnectError("refused"))
    assert not retry.is_transient_http(status_error(404))
    assert not retry.is_transient_http(ValueError("bug"))


async def test_with_retries_until_success():
    fn = Flaky(status_error(503), httpx.ReadTimeout("slow"))
    slept = []

    async def sleep(s):
        slept.append(s)

    out = await retry.with_retries(fn, retryable=retry.is_transient_http, retries=3, sleep=sleep)
    assert out == "ok" and fn.calls == 3 and len(slept) == 2


async def test_with_retries_gives_up_and_skips_permanent_errors():
    fn = Flaky(*[status_error(503)] * 5)
    with pytest.raises(httpx.HTTPStatusError):
        await retry.with_retries(fn, retryable=retry.is_transient_http, retries=2)
    assert fn.calls == 3

    fn = Flaky(status_error(404))
    with pytest.raises(httpx.HTTPStatusError):
        await retry.with_retries(fn, retryable=retry.is_transient_http, retries=2)
    assert fn.calls == 1


async def test_with_retries_waits_retry_after_unless_too_long():
    slept = []

    async def sleep(s):
        slept.append(s)

    fn = Flaky(status_error(429, {"retry-after": "3"}))
    await retry.with_retries(fn, retryable=retry.is_transient_http, retries=1, sleep=sleep)
    assert slept == [3.0]

    too_long = str(int(config.RETRY_AFTER_MAX_S) + 1)
    fn = Flaky(status_error(429, {"retry-after": too_long}))
    with pytest.raises(httpx.HTTPStatusError):
        await retry.with_retries(fn, retryable=retry.is_transient_http, retries=3, sleep=sleep)
    assert fn.calls == 1


# --- where retries are used -------------------------------------------------------------------

Q = SearchQuery(text="IAM roles explained for beginners", intent=QueryIntent.EXPLAINED)


@pytest.fixture
def tavily(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SEARCH_CACHE_DIR", tmp_path / "search")

    def install(*replies):
        client = FakeTavily({})
        queue = list(replies)

        async def search(query, **kw):
            client.calls.append((query, kw))
            reply = queue.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return {"query": query, "results": reply}

        client.search = search
        monkeypatch.setattr(web_search, "_get_client", lambda: client)
        return client

    return install


async def test_tavily_rate_limit_and_timeout_are_retried(tavily):
    client = tavily(
        UsageLimitExceededError("429"),
        web_search.TavilyTimeout(30),
        [result("https://a.com")],
    )
    r = web_search.WebSearchRetriever()
    cands = await r.search([Q])
    assert [c.url for c in cands] == ["https://a.com"]
    assert len(client.calls) == 3 and r.calls == 3  # every attempt counts as a call


async def test_tavily_bad_key_is_not_retried(tavily):
    client = tavily(InvalidAPIKeyError("bad"), [result("https://a.com")])
    with pytest.raises(RetrievalError, match="InvalidAPIKeyError"):
        await web_search.WebSearchRetriever().search([Q])
    assert len(client.calls) == 1


async def test_tavily_rate_limit_still_fatal_after_retries(tavily):
    client = tavily(*[UsageLimitExceededError("429")] * (config.SEARCH_RETRIES + 1))
    with pytest.raises(RetrievalError, match="UsageLimitExceededError"):
        await web_search.WebSearchRetriever().search([Q])
    assert len(client.calls) == config.SEARCH_RETRIES + 1


async def test_fetch_retries_429_and_5xx_once():
    site = Site()
    replies = {"https://a.com/busy": [(429, {}, ""), (200, {}, ARTICLE)]}
    replies["https://a.com/down"] = [(503, {}, ""), (503, {}, ""), (200, {}, ARTICLE)]
    real = site.handler

    def handler(request):
        url = str(request.url)
        if url in replies and replies[url]:
            site.pages[url] = replies[url].pop(0)
        return real(request)

    site.handler = handler
    (busy, down), passed = await fetch(site, "https://a.com/busy", "https://a.com/down")
    assert passed == [busy]
    assert down.rejection.reason == RejectionReason.HTTP_ERROR
    assert down.rejection.detail == "HTTP 503"  # FETCH_RETRIES = 1: two tries, both 503
    assert site.requests.count("https://a.com/down") == 1 + config.FETCH_RETRIES


async def test_fetch_does_not_retry_404():
    site = Site({"https://a.com/gone": (404, {}, "")})
    (c,), _ = await fetch(site, "https://a.com/gone")
    assert c.rejection.detail == "HTTP 404"
    assert site.requests.count("https://a.com/gone") == 1


# --- structured logs --------------------------------------------------------------------------


def test_json_logs_carry_bound_fields_and_extra():
    record = logging.LogRecord("discovery.x", logging.INFO, __file__, 1, "%d pages", (3,), None)
    record.event = "stage"
    with logs.bind(run_id="r1", level="beginner"), logs.bind(job_id=7):
        assert logs.ContextFilter().filter(record)
        assert logs.bound() == {"run_id": "r1", "level": "beginner", "job_id": 7}
    assert logs.bound() == {}
    data = json.loads(logs.JsonFormatter().format(record))
    del data["ts"]
    assert data == {
        "severity": "INFO",
        "logger": "discovery.x",
        "msg": "3 pages",
        "event": "stage",
        "run_id": "r1",
        "level": "beginner",  # the learner level, not the log level
        "job_id": 7,
    }


def test_extra_field_wins_over_bound_one():
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "m", (), None)
    record.level = "advanced"  # e.g. extra={"level": ...}
    with logs.bind(level="beginner"):
        logs.ContextFilter().filter(record)
    assert record.level == "advanced"
