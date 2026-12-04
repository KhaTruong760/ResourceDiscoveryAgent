import time
from types import SimpleNamespace

import pytest

from discovery import config, rerank
from discovery.limits import RateLimiter
from discovery.models import (
    Candidate,
    DiscoveryInput,
    Level,
    QueryIntent,
    RejectionReason,
    SearchQuery,
    Source,
    Stage,
)


class FakeClient:
    def __init__(self):
        self.calls = 0
        self.queries = []

    async def rerank(self, *, model, query, documents, max_tokens_per_doc):
        self.calls += 1
        self.queries.append(query)
        results = [
            SimpleNamespace(index=i, relevance_score=1.0 / (i + 1)) for i in range(len(documents))
        ]
        return SimpleNamespace(results=results)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.setattr(rerank, "_CACHE_DIR", tmp_path / "rerank")
    monkeypatch.setattr(rerank, "_USAGE_FILE", tmp_path / "usage.json")
    client = FakeClient()
    monkeypatch.setattr(rerank, "_get_client", lambda: client)
    return client


async def test_cache_hit_costs_no_call(fake):
    docs = ["a", "b", "c"]
    first = await rerank.rerank("q", docs, top_n=2)
    second = await rerank.rerank("q", docs, top_n=3)
    assert fake.calls == 1
    assert first == [(0, 1.0), (1, 0.5)]
    assert len(second) == 3
    assert rerank.calls_this_month() == 1


async def test_budget_exceeded_raises(fake, monkeypatch):
    monkeypatch.setattr(config, "COHERE_MONTHLY_CALL_BUDGET", 1)
    await rerank.rerank("q1", ["a"], top_n=1)
    with pytest.raises(rerank.RerankBudgetExceeded):
        await rerank.rerank("q2", ["a"], top_n=1)
    assert fake.calls == 1


async def test_empty_documents_makes_no_call(fake):
    assert await rerank.rerank("q", [], top_n=5) == []
    assert fake.calls == 0


async def test_rate_limiter_waits_when_window_full():
    limiter = RateLimiter(calls=2, period=0.2)
    start = time.monotonic()
    for _ in range(3):
        await limiter.wait()
    assert time.monotonic() - start >= 0.19


# --- rerank_candidates ------------------------------------------------------------------------

INPUT = DiscoveryInput(
    certification_id=1,
    certification_slug="aws-saa-c03",
    certification_name="AWS SAA",
    exam_domain_id=2,
    exam_domain_name="Design secure access",
    learning_objectives=["IAM policies", "SCPs"],
    level=Level.BEGINNER,
)
Q = SearchQuery(text="q", intent=QueryIntent.EXPLAINED)


def cands(n):
    return [
        Candidate(url=f"https://x.com/{i}", title=f"t{i}", source=Source.WEB_SEARCH, query=Q)
        for i in range(n)
    ]


def test_rerank_query_has_subtopic_objectives_and_level():
    assert rerank.rerank_query(INPUT) == (
        "AWS SAA — Design secure access — IAM policies; SCPs — level: beginner"
    )


async def test_rerank_candidates_keeps_top_n_and_rejects_the_rest(fake):
    cs = cands(4)
    out = await rerank.rerank_candidates(INPUT, cs, top_n=2, backend="cohere")
    # FakeClient scores index i as 1/(i+1): retrieval order is already best first
    assert out.backend == "cohere" and out.api_calls == 1
    assert out.kept == cs[:2]
    assert [c.rerank_score for c in cs] == [1.0, 0.5, 1 / 3, 0.25]
    r = cs[3].rejection
    assert (r.stage, r.reason) == (Stage.RERANK, RejectionReason.BELOW_RERANK_CUTOFF)
    assert r.detail == "rank 4 of 4, score 0.250"


async def test_focus_is_added_to_the_rerank_query(fake):
    await rerank.rerank_candidates(INPUT, cands(2), top_n=2, focus="a hands-on lab")
    assert fake.queries[-1] == rerank.rerank_query(INPUT) + " — looking for: a hands-on lab"


async def test_rerank_candidates_cache_hit_counts_no_call(fake):
    await rerank.rerank_candidates(INPUT, cands(3), top_n=2)
    again = await rerank.rerank_candidates(INPUT, cands(3), top_n=2)
    assert again.api_calls == 0 and fake.calls == 1


async def test_budget_exceeded_falls_back_to_local(fake, monkeypatch):
    monkeypatch.setattr(config, "COHERE_MONTHLY_CALL_BUDGET", 0)

    async def local(query, documents, top_n):
        return [(i, 0.1 * i) for i in reversed(range(len(documents)))][:top_n]

    monkeypatch.setattr(rerank, "rerank_local", local)
    cs = cands(3)
    out = await rerank.rerank_candidates(INPUT, cs, top_n=2, backend="cohere")
    assert out.backend == "local" and out.api_calls == 0 and fake.calls == 0
    assert out.kept == [cs[2], cs[1]]
    assert cs[0].rejection.reason == RejectionReason.BELOW_RERANK_CUTOFF


async def test_no_local_model_keeps_retrieval_order(monkeypatch):
    def unavailable():
        raise rerank.LocalRerankerUnavailable("no sentence_transformers")

    monkeypatch.setattr(rerank, "_get_local_model", unavailable)
    cs = cands(3)
    out = await rerank.rerank_candidates(INPUT, cs, top_n=2, backend="local")
    assert out.backend == "none"
    assert out.kept == cs[:2] and all(c.rerank_score is None for c in cs)
    assert cs[2].rejection.detail == "rank 3 of 3"


async def test_local_reranker_sorts_by_score(monkeypatch):
    class Model:
        def predict(self, pairs):
            return [0.2, 0.9, 0.5][: len(pairs)]

    monkeypatch.setattr(rerank, "_get_local_model", lambda: Model())
    assert await rerank.rerank_local("q", ["a", "b", "c"], top_n=2) == [(1, 0.9), (2, 0.5)]
