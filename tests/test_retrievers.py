from datetime import UTC, datetime

import pytest
from tavily.errors import InvalidAPIKeyError

from discovery import config
from discovery.models import QueryIntent, ResourceType, SearchQuery, Source
from discovery.retrievers import RetrievalResult, retrieve, web_search
from discovery.retrievers.base import RetrievalError, guess_resource_type, parse_published
from discovery.retrievers.official_docs import OfficialDocsRetriever, docs_domains_for

TOPIC = [
    SearchQuery(text="IAM policy evaluation logic for beginners", intent=QueryIntent.EXPLAINED),
    SearchQuery(text="create IAM role cross account for beginners", intent=QueryIntent.HOW_TO),
]
DOCS = SearchQuery(text="IAM roles user guide", intent=QueryIntent.OFFICIAL_DOCS)


def result(url, **kw):
    return {"url": url, "title": f"Title {url}", "content": "snippet", "score": 0.8, **kw}


class FakeTavily:
    def __init__(self, responses):
        self.responses = responses  # query text -> results list or exception
        self.calls = []

    async def search(self, query, **kwargs):
        self.calls.append((query, kwargs))
        res = self.responses[query]
        if isinstance(res, Exception):
            raise res
        return {"query": query, "results": res}


@pytest.fixture(autouse=True)
def tmp_cache(monkeypatch, tmp_path):
    """Keep tests off the real response cache in .cache/search."""
    monkeypatch.setattr(config, "SEARCH_CACHE_DIR", tmp_path / "search")


@pytest.fixture
def fake(monkeypatch):
    def install(responses):
        client = FakeTavily(responses)
        monkeypatch.setattr(web_search, "_get_client", lambda: client)
        return client

    return install


async def test_runs_topic_queries_only_and_maps_results(fake):
    client = fake(
        {
            TOPIC[0].text: [
                result("https://docs.aws.amazon.com/IAM/latest/UserGuide/x.html"),
                result("https://example.com/post", published_date="2025-03-01"),
            ],
            TOPIC[1].text: [result("https://www.youtube.com/watch?v=abc"), {"url": ""}],
        }
    )
    r = web_search.WebSearchRetriever()
    cands = await r.search([*TOPIC, DOCS])

    assert [q for q, _ in client.calls] == [TOPIC[0].text, TOPIC[1].text]
    assert r.calls == 2 and r.errors == []
    assert [c.url for c in cands] == [
        "https://docs.aws.amazon.com/IAM/latest/UserGuide/x.html",
        "https://example.com/post",
        "https://www.youtube.com/watch?v=abc",
    ]
    assert all(c.source == Source.WEB_SEARCH for c in cands)
    assert cands[0].query == TOPIC[0] and cands[2].query == TOPIC[1]
    assert [c.resource_type for c in cands] == [ResourceType.DOCS, None, ResourceType.VIDEO]
    assert cands[1].published_at == datetime(2025, 3, 1, tzinfo=UTC)
    assert cands[1].raw_meta == {"tavily_score": 0.8, "tavily_rank": 2}

    kwargs = client.calls[0][1]
    assert kwargs["max_results"] == config.RESULTS_PER_QUERY
    assert set(kwargs["exclude_domains"]) == config.DOMAIN_DENYLIST


async def test_one_failed_query_keeps_the_rest(fake):
    fake({TOPIC[0].text: TimeoutError("slow"), TOPIC[1].text: [result("https://a.com")]})
    r = web_search.WebSearchRetriever()
    cands = await r.search(TOPIC)

    assert [c.url for c in cands] == ["https://a.com"]
    assert len(r.errors) == 1 and "slow" in r.errors[0]


async def test_all_queries_failed_raises(fake):
    fake({q.text: TimeoutError("slow") for q in TOPIC})
    with pytest.raises(RetrievalError, match="all 2 queries failed"):
        await web_search.WebSearchRetriever().search(TOPIC)


async def test_fatal_error_raises(fake):
    fake({TOPIC[0].text: InvalidAPIKeyError("bad key"), TOPIC[1].text: []})
    with pytest.raises(RetrievalError, match="InvalidAPIKeyError"):
        await web_search.WebSearchRetriever().search(TOPIC)


async def test_no_matching_queries_makes_no_calls(fake):
    client = fake({})
    assert await web_search.WebSearchRetriever().search([DOCS]) == []
    assert client.calls == []


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://youtu.be/abc", ResourceType.VIDEO),
        ("https://catalog.workshops.aws/iam/en-US", ResourceType.INTERACTIVE),
        ("https://cloud.google.com/iam/docs/overview", ResourceType.DOCS),
        ("https://notdocs.aws.amazon.com.evil.io/x", None),
        ("https://tutorialsdojo.com/aws-iam/", None),
    ],
)
def test_guess_resource_type(url, expected):
    assert guess_resource_type(url) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        ("2025-03-01T12:00:00Z", datetime(2025, 3, 1, 12, tzinfo=UTC)),
        ("Sat, 01 Mar 2025 12:00:00 GMT", datetime(2025, 3, 1, 12, tzinfo=UTC)),
        ("not a date", None),
        (None, None),
    ],
)
def test_parse_published(value, expected):
    assert parse_published(value) == expected


# --- Official docs (2.4) ----------------------------------------------------------------------


async def test_official_docs_runs_docs_query_on_vendor_domains(fake):
    client = fake({DOCS.text: [result("https://docs.aws.amazon.com/IAM/latest/UserGuide/r.html")]})
    r = OfficialDocsRetriever.for_certification("aws-saa-c03")
    cands = await r.search([*TOPIC, DOCS])

    assert [q for q, _ in client.calls] == [DOCS.text]
    assert set(client.calls[0][1]["include_domains"]) == set(config.OFFICIAL_DOCS_DOMAINS["aws"])
    assert "exclude_domains" not in client.calls[0][1]
    assert len(cands) == 1
    assert cands[0].source == Source.OFFICIAL_DOCS
    assert cands[0].resource_type == ResourceType.DOCS
    assert cands[0].query == DOCS


async def test_official_docs_unknown_vendor_makes_no_calls(fake):
    client = fake({})
    r = OfficialDocsRetriever.for_certification("cka-kubernetes")
    assert await r.search([*TOPIC, DOCS]) == []
    assert client.calls == []


@pytest.mark.parametrize(
    "slug, expected",
    [
        ("aws-saa-c03", config.OFFICIAL_DOCS_DOMAINS["aws"]),
        ("GCP-pca", config.OFFICIAL_DOCS_DOMAINS["gcp"]),
        ("terraform-associate-003", config.OFFICIAL_DOCS_DOMAINS["terraform"]),
        ("unknown-x", []),
        ("", []),
    ],
)
def test_docs_domains_for(slug, expected):
    assert docs_domains_for(slug) == expected


# --- Response cache (2.5) ---------------------------------------------------------------------


async def test_cache_hit_makes_no_call(fake):
    client = fake({TOPIC[0].text: [result("https://a.com")]})
    first = web_search.WebSearchRetriever()
    await first.search(TOPIC[:1])
    second = web_search.WebSearchRetriever()
    cands = await second.search(TOPIC[:1])

    assert len(client.calls) == 1
    assert (first.calls, second.calls) == (1, 0)
    assert [c.url for c in cands] == ["https://a.com"]


async def test_cache_off_always_calls(fake):
    client = fake({TOPIC[0].text: [result("https://a.com")]})
    for _ in range(2):
        await web_search.WebSearchRetriever(use_cache=False).search(TOPIC[:1])
    assert len(client.calls) == 2


async def test_cache_key_includes_search_params(fake):
    # Same query text, different domains: must not share a cache entry.
    query = SearchQuery(text="same text", intent=QueryIntent.OFFICIAL_DOCS)
    client = fake({query.text: [result("https://cloud.google.com/x")]})
    await OfficialDocsRetriever(["cloud.google.com"]).search([query])
    await OfficialDocsRetriever(["learn.microsoft.com"]).search([query])
    assert len(client.calls) == 2


async def test_failed_query_is_not_cached(fake):
    client = fake({TOPIC[0].text: TimeoutError("slow"), TOPIC[1].text: []})
    await web_search.WebSearchRetriever().search(TOPIC)
    client.responses[TOPIC[0].text] = [result("https://a.com")]
    cands = await web_search.WebSearchRetriever().search(TOPIC[:1])
    assert [c.url for c in cands] == ["https://a.com"]


# --- retrieve(): all retrievers together (2.5) -------------------------------------------------


async def test_retrieve_pools_retrievers_in_order(fake):
    fake(
        {
            TOPIC[0].text: [result("https://a.com"), result("https://b.com")],
            TOPIC[1].text: [result("https://a.com")],
            DOCS.text: [result("https://docs.aws.amazon.com/x")],
        }
    )
    res = await retrieve(
        [*TOPIC, DOCS],
        [web_search.WebSearchRetriever(), OfficialDocsRetriever.for_certification("aws-x")],
    )

    assert isinstance(res, RetrievalResult)
    # No dedup here: vetting drops the second a.com with a duplicate_url reason.
    assert [c.url for c in res.candidates] == [
        "https://a.com",
        "https://b.com",
        "https://a.com",
        "https://docs.aws.amazon.com/x",
    ]
    assert [c.source for c in res.candidates] == [Source.WEB_SEARCH] * 3 + [Source.OFFICIAL_DOCS]
    assert res.search_calls == 3
    assert res.errors == []


async def test_retrieve_keeps_going_when_one_retriever_fails(fake):
    fake({**{q.text: TimeoutError("slow") for q in TOPIC}, DOCS.text: [result("https://d.io")]})
    res = await retrieve(
        [*TOPIC, DOCS],
        [web_search.WebSearchRetriever(), OfficialDocsRetriever(["d.io"])],
    )
    assert [c.url for c in res.candidates] == ["https://d.io"]
    assert len(res.errors) == 1 and "all 2 queries failed" in res.errors[0]


async def test_retrieve_reports_failed_queries_of_working_retrievers(fake):
    fake({TOPIC[0].text: TimeoutError("slow"), TOPIC[1].text: [result("https://a.com")]})
    res = await retrieve(TOPIC, [web_search.WebSearchRetriever()])
    assert len(res.errors) == 1 and "slow" in res.errors[0]


async def test_retrieve_raises_when_every_retriever_fails(fake):
    bad = InvalidAPIKeyError("bad key")
    fake({TOPIC[0].text: bad, TOPIC[1].text: bad, DOCS.text: bad})
    with pytest.raises(RetrievalError, match="every retriever failed"):
        await retrieve(
            [*TOPIC, DOCS],
            [web_search.WebSearchRetriever(), OfficialDocsRetriever(["d.io"])],
        )


async def test_reused_retriever_reports_calls_and_errors_per_search(monkeypatch):
    """Gap-fill searches again with the same retrievers: each retrieve() reports only its
    own calls, and an earlier search's failed query doesn't count against the next one."""
    fake = FakeTavily(
        {TOPIC[0].text: RuntimeError("timeout"), TOPIC[1].text: [result("https://a.com")]}
    )
    monkeypatch.setattr(web_search, "_get_client", lambda: fake)
    r = web_search.WebSearchRetriever(use_cache=False)
    first = await retrieve(TOPIC, [r])
    assert first.search_calls == 2 and len(first.errors) == 1

    gap = [SearchQuery(text=TOPIC[1].text, intent=QueryIntent.GAP_FILL)]
    second = await retrieve(gap, [r])
    assert second.search_calls == 1
    assert second.errors == [] and len(second.candidates) == 1
