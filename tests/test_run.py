import logging
from types import SimpleNamespace

import pytest

from discovery import config, judge, logs, query_gen, rerank, run, vetting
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
    Source,
    Stage,
)
from discovery.retrievers.base import RetrievalError, Retriever
from tests.test_vetting import LONG, edited, page, prose

INPUT = DiscoveryInput(
    certification_id=1,
    certification_slug="aws-saa-c03",
    certification_name="AWS Certified Solutions Architect – Associate",
    exam_domain_id=2,
    exam_domain_name="Design secure access to AWS resources",
    level=Level.BEGINNER,
)
QUERIES = [
    SearchQuery(text="IAM policy evaluation for beginners", intent=QueryIntent.EXPLAINED),
    SearchQuery(text="IAM user guide", intent=QueryIntent.OFFICIAL_DOCS),
]


@pytest.fixture(autouse=True)
def no_rerank_api(monkeypatch):
    """Run the real rerank_candidates without Cohere: the "none" backend keeps retrieval
    order, so tests that don't care about rerank see every candidate (≤ RERANK_TOP_N)."""
    real = rerank.rerank_candidates

    async def offline(input, candidates, **kw):
        return await real(input, candidates, **(kw | {"backend": "none"}))

    monkeypatch.setattr(rerank, "rerank_candidates", offline)


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    """Fail loudly instead of calling Anthropic when a test forgets to fake an LLM step
    (gap-fill runs on its own once selection finds a gap)."""

    def refuse():
        raise AssertionError("a test reached the real Anthropic client; fake that step")

    monkeypatch.setattr(query_gen, "_get_client", refuse)
    monkeypatch.setattr(judge, "_get_client", refuse)


class FakeRetriever(Retriever):
    source = Source.WEB_SEARCH

    def __init__(self, n=3, fail=False):
        super().__init__()
        self.n, self.fail = n, fail

    def handles(self, query):
        return True

    async def _search_one(self, query):
        self.calls += 1
        if self.fail:
            raise RetrievalError("down")
        return [
            Candidate(url=f"https://x.com/{i}", title="t", source=self.source, query=query)
            for i in range(self.n)
        ]


def fake_query_gen(monkeypatch, error=None):
    async def generate(input, use_cache=True):
        if error:
            raise error
        return query_gen.QueryGenResult(queries=QUERIES, input_tokens=700, output_tokens=120)

    monkeypatch.setattr(query_gen, "generate_queries", generate)


async def test_discover_up_to_retrieve(monkeypatch):
    fake_query_gen(monkeypatch)
    res = await run.discover(INPUT, stop_after="retrieve", retrievers=[FakeRetriever(n=3)])

    assert res.run.status == RunStatus.COMPLETED
    assert res.run.queries == QUERIES
    assert (res.run.llm_input_tokens, res.run.llm_output_tokens) == (700, 120)
    assert len(res.candidates) == 6  # 3 per query × 2 queries
    assert res.run.stage_counts == {"retrieved": 6}
    assert all(c.url_canonical is None for c in res.candidates)  # not vetted
    assert res.run.search_calls == 2
    assert res.run.latency_s is not None


async def test_discover_up_to_cheap_vet(monkeypatch):
    fake_query_gen(monkeypatch)
    res = await run.discover(INPUT, stop_after="cheap_vet", retrievers=[FakeRetriever(n=3)])

    # both queries return the same 3 URLs: the second query's copies are duplicates
    assert res.run.status == RunStatus.COMPLETED
    assert len(res.candidates) == 6  # rejected candidates stay in the result
    assert res.run.stage_counts == {"retrieved": 6, "after_cheap_vetting": 3}
    dups = [c for c in res.candidates if c.rejected]
    assert len(dups) == 3 and all(c.query == QUERIES[1] for c in dups)
    assert {c.rejection.reason for c in dups} == {RejectionReason.DUPLICATE_URL}
    assert res.run.rejections == {}  # same raw URLs as the kept copies, so not logged


async def test_discover_up_to_fetch(monkeypatch):
    fake_query_gen(monkeypatch)
    fetched = []

    async def fake_fetch(candidates):
        fetched.extend(candidates)
        candidates[0].reject(Stage.FETCH, RejectionReason.HTTP_ERROR, "HTTP 404")
        return candidates[1:]

    monkeypatch.setattr(vetting, "fetch_all", fake_fetch)
    res = await run.discover(INPUT, stop_after="fetch", retrievers=[FakeRetriever(n=3)])

    assert len(fetched) == 3  # only what passed cheap vetting
    assert res.passed == fetched[1:]
    assert res.run.stage_counts == {
        "retrieved": 6,
        "after_cheap_vetting": 3,
        "after_rerank": 3,
        "after_fetch": 2,
    }
    assert res.run.rejections == {"https://x.com/0": fetched[0].rejection}


async def test_stop_after_queries_skips_retrieval(monkeypatch):
    fake_query_gen(monkeypatch)
    retriever = FakeRetriever()
    res = await run.discover(INPUT, stop_after="queries", retrievers=[retriever])
    assert res.run.status == RunStatus.COMPLETED
    assert res.candidates == [] and retriever.calls == 0


async def test_query_gen_failure_finishes_run_as_failed(monkeypatch):
    fake_query_gen(monkeypatch, error=query_gen.QueryGenError("refusal"))
    res = await run.discover(INPUT, retrievers=[FakeRetriever()])
    assert res.run.status == RunStatus.FAILED
    assert "query generation: refusal" in res.run.error


async def test_retrieval_failure_finishes_run_as_failed(monkeypatch):
    fake_query_gen(monkeypatch)
    res = await run.discover(INPUT, retrievers=[FakeRetriever(fail=True)])
    assert res.run.status == RunStatus.FAILED
    assert res.run.error.startswith("retrieval:")
    assert res.run.queries == QUERIES  # what ran before the failure is still logged


def test_cli_parses_exit_check_command():
    args = run._parse_args(
        ["--subtopic", "React useEffect", "--level", "beginner", "--stop-after", "retrieve"]
    )
    assert args.subtopic == "React useEffect"
    assert args.level == Level.BEGINNER
    assert args.stop_after == "retrieve"
    defaults = run._parse_args(["--subtopic", "x", "--level", "beginner"])
    assert defaults.stop_after == "select"
    assert defaults.reranker == "cohere"


async def test_discover_runs_all_of_vetting(monkeypatch):
    """Phase 3 exit check: every candidate either passed or carries a rejection reason."""
    fake_query_gen(monkeypatch)
    pages = {
        "https://x.com/0": page(LONG),
        "https://x.com/1": page(edited(LONG, 1)),  # near-dup of /0
        "https://x.com/2": page(prose(5)),  # too short
        "https://x.com/3": page(prose(40, 3)),
    }

    async def fake_fetch(candidates):
        for c in candidates:
            c.html = pages[c.url]
        return candidates

    monkeypatch.setattr(vetting, "fetch_all", fake_fetch)
    res = await run.discover(INPUT, stop_after="near_dup", retrievers=[FakeRetriever(n=4)])

    assert res.run.status == RunStatus.COMPLETED
    assert [c.url for c in res.passed] == ["https://x.com/0", "https://x.com/3"]
    assert res.run.stage_counts == {
        "retrieved": 8,
        "after_cheap_vetting": 4,
        "after_rerank": 4,
        "after_fetch": 4,
        "after_extract": 3,
        "after_near_dup": 2,
    }
    assert res.minhashes.keys() == {"https://x.com/0", "https://x.com/3"}
    for c in res.candidates:
        assert (c in res.passed) != c.rejected
        assert c in res.passed or c.rejection.detail
    assert {u: r.reason for u, r in res.run.rejections.items()} == {
        "https://x.com/1": RejectionReason.NEAR_DUPLICATE,
        "https://x.com/2": RejectionReason.TOO_SHORT,
    }


async def test_rerank_cuts_what_gets_fetched(monkeypatch):
    fake_query_gen(monkeypatch)
    fetched = []

    async def fake_fetch(candidates):
        fetched.extend(candidates)
        return candidates

    monkeypatch.setattr(vetting, "fetch_all", fake_fetch)
    monkeypatch.setattr(rerank.config, "RERANK_TOP_N", 2)
    real = rerank.rerank_candidates

    async def top2(input, candidates, **kw):
        return await real(input, candidates, **(kw | {"top_n": 2}))

    monkeypatch.setattr(rerank, "rerank_candidates", top2)
    res = await run.discover(INPUT, stop_after="fetch", retrievers=[FakeRetriever(n=3)])

    assert [c.url for c in fetched] == ["https://x.com/0", "https://x.com/1"]
    assert res.run.rerank_backend == "none"
    assert res.run.stage_counts["after_rerank"] == 2
    assert res.run.rejections["https://x.com/2"].reason == RejectionReason.BELOW_RERANK_CUTOFF


async def test_discover_judges_and_logs_cost(monkeypatch):
    """Phase 4: the judge's tokens and cost land in the RunLog."""
    fake_query_gen(monkeypatch)
    pages = {"https://x.com/0": page(LONG), "https://x.com/1": page(prose(40, 3))}

    async def fake_fetch(candidates):
        for c in candidates:
            c.html = pages[c.url]
        return candidates

    async def fake_judge_one(input, c, usage, model=None):
        usage.calls += 1
        usage.input_tokens += 2000
        usage.output_tokens += 300
        usage.cost_usd += 0.014
        relevance = 5 if c.url.endswith("/0") else 1
        return Judgement(
            relevance=relevance,
            level_fit="ok",
            quality=4,
            resource_type=ResourceType.TEXT,
            has_exercises=False,
            covers_objectives=[],
            reason="r",
        )

    monkeypatch.setattr(vetting, "fetch_all", fake_fetch)
    monkeypatch.setattr(judge, "judge_one", fake_judge_one)
    res = await run.discover(INPUT, stop_after="judge", retrievers=[FakeRetriever(n=2)])

    assert res.run.status == RunStatus.COMPLETED
    assert [c.url for c in res.passed] == ["https://x.com/0"]
    assert res.run.stage_counts["after_judge"] == 1
    assert res.run.rejections["https://x.com/1"].reason == RejectionReason.LOW_RELEVANCE
    # query gen (700 in / 120 out on Haiku) + 2 judge calls
    assert (res.run.llm_input_tokens, res.run.llm_output_tokens) == (4700, 720)
    haiku = (700 * 1.00 + 120 * 5.00) / 1_000_000
    assert res.run.cost_usd == pytest.approx(haiku + 0.028)


async def test_discover_selects_by_default_and_logs_gaps(monkeypatch):
    """Phase 5: the default run ends with selection. Too few survivors and no interactive
    resource → under_resourced (gap-fill off), with the unmet constraints in the RunLog."""
    fake_query_gen(monkeypatch)

    async def fake_fetch(candidates):
        for i, c in enumerate(candidates):
            c.html = page(prose(80, i))  # distinct text, so near-dup keeps all of them
        return candidates

    async def fake_judge_one(input, c, usage, model=None):
        return Judgement(
            relevance=4,
            level_fit="ok",
            quality=4,
            resource_type=ResourceType.TEXT,
            has_exercises=False,
            covers_objectives=[],
            reason="r",
        )

    monkeypatch.setattr(vetting, "fetch_all", fake_fetch)
    monkeypatch.setattr(judge, "judge_one", fake_judge_one)
    res = await run.discover(INPUT, retrievers=[FakeRetriever(n=3)], gap_fill_rounds=0)

    # FakeRetriever puts every page on x.com, so MAX_PER_DOMAIN (2) caps the set
    assert res.run.status == RunStatus.UNDER_RESOURCED
    assert [s.rank for s in res.selected] == [1, 2]
    assert res.run.selected_urls == [s.candidate.url for s in res.selected]
    assert res.run.stage_counts["selected"] == 2
    assert res.run.unmet_constraints == [
        "need 1 more interactive",
        "need 3 more resources (minimum 5)",
    ]
    (left_out,) = [c for c in res.candidates if c.rejection and c.rejection.stage == Stage.SELECT]
    assert left_out.rejection.reason == RejectionReason.NOT_SELECTED
    assert "already 2 from x.com" in left_out.rejection.detail


# --- Gap-fill (Phase 5.3) -------------------------------------------------------------------


class SiteRetriever(Retriever):
    """Five text pages on five sites for the first queries; `gap_pages` for GAP_FILL ones."""

    source = Source.WEB_SEARCH

    def __init__(self, gap_pages=()):
        super().__init__()
        self.gap_pages = list(gap_pages)

    def handles(self, query):
        return True

    async def _search_one(self, query):
        self.calls += 1
        if query.intent == QueryIntent.GAP_FILL:
            urls = self.gap_pages
        else:
            urls = [f"https://site{i}.com/article" for i in range(5)]
        return [Candidate(url=u, title=u, source=self.source, query=query) for u in urls]


@pytest.fixture
def gap_pipeline(monkeypatch):
    """Fakes for fetch, judge and gap-fill query generation. Pages on lab*.com are judged
    interactive, everything else text. Returns the gap query calls as (gaps, tried)."""
    fake_query_gen(monkeypatch)
    seeds = {}

    async def fake_fetch(candidates):
        for c in candidates:
            c.html = page(prose(80, seeds.setdefault(c.url, len(seeds))))
        return candidates

    async def fake_judge_one(input, c, usage, model=None):
        lab = c.domain.startswith("lab")
        return Judgement(
            relevance=4,
            level_fit="ok",
            quality=4,
            resource_type=ResourceType.INTERACTIVE if lab else ResourceType.TEXT,
            has_exercises=False,
            covers_objectives=[],
            reason="r",
        )

    calls = []

    async def fake_gap_queries(input, gaps, tried, use_cache=True):
        calls.append((list(gaps), list(tried)))
        n = len(calls)
        return query_gen.QueryGenResult(
            queries=[SearchQuery(text=f"hands-on lab {n}", intent=QueryIntent.GAP_FILL)],
            input_tokens=300,
            output_tokens=40,
        )

    monkeypatch.setattr(vetting, "fetch_all", fake_fetch)
    monkeypatch.setattr(judge, "judge_one", fake_judge_one)
    monkeypatch.setattr(query_gen, "generate_gap_queries", fake_gap_queries)
    return calls


async def test_gap_fill_finds_the_missing_interactive(gap_pipeline):
    retriever = SiteRetriever(gap_pages=["https://lab1.com/sandbox", "https://site0.com/article"])
    res = await run.discover(INPUT, retrievers=[retriever])

    assert res.run.status == RunStatus.COMPLETED
    assert res.run.gap_fill_rounds == 1
    assert res.run.unmet_constraints == []
    assert "https://lab1.com/sandbox" in res.run.selected_urls
    assert len(res.selected) == 6

    # the LLM was told what's missing and what had been searched already
    ((gaps, tried),) = gap_pipeline
    assert [str(g) for g in gaps] == ["need 1 more interactive"]
    assert [q.text for q in tried] == [q.text for q in QUERIES]
    assert res.run.queries[-1].intent == QueryIntent.GAP_FILL

    # a URL the first round already had is a duplicate, not fetched or judged again
    assert res.run.stage_counts["gap_fill_1/retrieved"] == 2
    assert res.run.stage_counts["gap_fill_1/after_cheap_vetting"] == 1
    assert res.run.stage_counts["gap_fill_1/after_judge"] == 1
    assert res.run.stage_counts["selected"] == 6
    assert res.run.search_calls == len(QUERIES) + 1
    # query gen (700/120) + one gap-fill call (300/40)
    assert (res.run.llm_input_tokens, res.run.llm_output_tokens) == (1000, 160)


async def test_gap_fill_gives_up_after_max_rounds(gap_pipeline):
    retriever = SiteRetriever(gap_pages=["https://another-blog.com/post"])
    res = await run.discover(INPUT, retrievers=[retriever])

    assert res.run.status == RunStatus.UNDER_RESOURCED
    assert res.run.gap_fill_rounds == config.MAX_GAP_FILL_ROUNDS == 2
    assert res.run.unmet_constraints == ["need 1 more interactive"]
    # the second round's LLM call sees the first round's query as tried
    assert [q.text for q in gap_pipeline[1][1]][-1] == "hands-on lab 1"
    # the blog found in round 1 is a plain duplicate in round 2
    assert res.run.stage_counts["gap_fill_2/after_cheap_vetting"] == 0
    assert len(res.selected) == 6


async def test_gap_fill_failure_keeps_the_set(gap_pipeline, monkeypatch):
    async def no_queries(input, gaps, tried, use_cache=True):
        raise query_gen.QueryGenError("no new gap-fill queries")

    monkeypatch.setattr(query_gen, "generate_gap_queries", no_queries)
    res = await run.discover(INPUT, retrievers=[SiteRetriever()])

    assert res.run.status == RunStatus.UNDER_RESOURCED
    assert res.run.gap_fill_rounds == 1
    assert len(res.selected) == 5
    assert res.retrieval_errors == ["gap_fill_1/ QueryGenError: no new gap-fill queries"]


async def test_no_gap_fill_when_the_set_is_complete(gap_pipeline):
    retriever = SiteRetriever()
    retriever_pages = [f"https://site{i}.com/article" for i in range(5)]
    retriever_pages.append("https://lab9.com/exercise")

    async def search_one(query):
        retriever.calls += 1
        return [
            Candidate(url=u, title=u, source=retriever.source, query=query) for u in retriever_pages
        ]

    retriever._search_one = search_one
    res = await run.discover(INPUT, retrievers=[retriever])
    assert res.run.status == RunStatus.COMPLETED
    assert res.run.gap_fill_rounds == 0
    assert gap_pipeline == []


# --- Ablations (Phase 7.4) ------------------------------------------------------------------


async def test_no_query_translation_searches_the_domain_name(gap_pipeline, monkeypatch):
    async def no_llm(input, use_cache=True):
        raise AssertionError("query translation is off")

    monkeypatch.setattr(query_gen, "generate_queries", no_llm)
    retriever = SiteRetriever(gap_pages=["https://lab1.com/sandbox"])
    res = await run.discover(INPUT, retrievers=[retriever], query_translation=False)

    assert [(q.text, q.intent) for q in res.run.queries] == [
        (
            "AWS Certified Solutions Architect – Associate Design secure access to AWS "
            "resources for beginners",
            QueryIntent.EXPLAINED,
        ),
        ("Design secure access to AWS resources", QueryIntent.OFFICIAL_DOCS),
    ]
    # gap-fill queries are LLM-written too, so the interactive gap stays open
    assert res.run.status == RunStatus.UNDER_RESOURCED
    assert res.run.gap_fill_rounds == 0 and gap_pipeline == []
    assert res.run.llm_input_tokens == 0
    assert len(res.selected) == 5


async def test_no_judge_selects_without_the_llm(gap_pipeline, monkeypatch):
    async def no_llm(input, c, usage, model=None):
        raise AssertionError("the judge is off")

    monkeypatch.setattr(judge, "judge_one", no_llm)
    retriever = SiteRetriever(gap_pages=["https://lab1.com/sandbox"])
    res = await run.discover(INPUT, retrievers=[retriever], use_judge=False)

    assert len(res.selected) == 5
    assert all(s.candidate.judgement.reason == judge.NOT_JUDGED for s in res.selected)
    # equal judge parts for everyone: score is rerank (none here: 0) + authority
    assert {s.score_parts["relevance"] for s in res.selected} == {0.15}
    assert res.run.gap_fill_rounds == 0 and gap_pipeline == []
    assert res.run.cost_usd == pytest.approx(700 * 1e-6 + 120 * 5e-6)  # query gen only
    assert res.run.status == RunStatus.UNDER_RESOURCED


async def test_judge_model_reaches_the_judge(gap_pipeline, monkeypatch):
    models = set()

    async def fake_judge_one(input, c, usage, model=None):
        models.add(model)
        return Judgement(
            relevance=4,
            level_fit="ok",
            quality=4,
            resource_type=ResourceType.TEXT,
            has_exercises=False,
            covers_objectives=[],
            reason="r",
        )

    monkeypatch.setattr(judge, "judge_one", fake_judge_one)
    retriever = SiteRetriever(gap_pages=["https://lab1.com/sandbox"])
    await run.discover(
        INPUT, retrievers=[retriever], gap_fill_rounds=0, judge_model="claude-haiku-4-5"
    )
    assert models == {"claude-haiku-4-5"}


def test_skip_all_keeps_the_type_guess():
    q = SearchQuery(text="q", intent=QueryIntent.EXPLAINED)
    docs = Candidate(
        url="https://docs.aws.amazon.com/x",
        title="t",
        source=Source.OFFICIAL_DOCS,
        query=q,
        resource_type=ResourceType.DOCS,
    )
    blog = Candidate(url="https://b.com/x", title="t", source=Source.WEB_SEARCH, query=q)
    res = judge.skip_all([docs, blog])
    assert res.passed == [docs, blog] and res.usage.calls == 0
    assert (docs.resource_type, blog.resource_type) == (ResourceType.DOCS, ResourceType.TEXT)
    assert docs.judgement.relevance == 3 and docs.judgement.covers_objectives == []


def test_cli_has_ablation_flags():
    args = run._parse_args(
        ["--subtopic", "x", "--level", "beginner", "--no-query-translation", "--no-judge"]
    )
    assert args.no_query_translation and args.no_judge
    defaults = run._parse_args(["--subtopic", "x", "--level", "beginner"])
    assert not defaults.no_query_translation and not defaults.no_judge


# --- discovery_runs log (Phase 5.4) ---------------------------------------------------------


@pytest.fixture
def saved(monkeypatch):
    """Replaces store.save_run; records (status, error) at each call. Set `fail_on` to the
    call numbers (1-based) that should raise."""
    from discovery import store

    rows = []
    fail_on = set()

    async def save_run(client, run):
        rows.append((run.id, run.status, run.error))
        if len(rows) in fail_on:
            raise RuntimeError("db down")

    monkeypatch.setattr(store, "save_run", save_run)
    return SimpleNamespace(rows=rows, fail_on=fail_on)


async def test_run_is_saved_as_running_then_finished(saved, monkeypatch):
    fake_query_gen(monkeypatch)
    res = await run.discover_and_log(
        None, INPUT, stop_after="retrieve", retrievers=[FakeRetriever()]
    )

    assert [status for _, status, _ in saved.rows] == [RunStatus.RUNNING, RunStatus.COMPLETED]
    assert {run_id for run_id, _, _ in saved.rows} == {res.run.id}
    assert res.save_error is None


async def test_crash_is_recorded_and_raised(saved, monkeypatch):
    async def boom(input, **kw):
        raise KeyError("bug")

    monkeypatch.setattr(run, "discover", boom)
    with pytest.raises(KeyError):
        await run.discover_and_log(None, INPUT)
    (_, first, _), (_, last, error) = saved.rows
    assert (first, last) == (RunStatus.RUNNING, RunStatus.FAILED)
    assert error == "crashed: KeyError: 'bug'"


async def test_failed_first_save_stops_before_any_api_call(saved, monkeypatch):
    saved.fail_on.add(1)
    fake_query_gen(monkeypatch, error=AssertionError("must not be called"))
    with pytest.raises(RuntimeError, match="db down"):
        await run.discover_and_log(None, INPUT)


async def test_failed_last_save_keeps_the_result(saved, monkeypatch):
    saved.fail_on.add(2)
    fake_query_gen(monkeypatch)
    res = await run.discover_and_log(None, INPUT, stop_after="queries")
    assert res.run.status == RunStatus.COMPLETED
    assert res.save_error == "RuntimeError: db down"


async def test_discover_rejects_a_run_for_another_input():
    other = INPUT.model_copy(update={"exam_domain_id": 99})
    with pytest.raises(ValueError, match="run.input"):
        await run.discover(INPUT, run=RunLog(input=other))


def test_cli_has_no_save_flag():
    args = run._parse_args(["--exam-domain-id", "2", "--level", "beginner", "--no-save"])
    assert args.no_save


# --- storing the selection (Phase 6) ------------------------------------------------------------


@pytest.fixture
def fake_store(monkeypatch):
    """store/ingest writes as fakes: records set_library calls; `failed` URLs fail ingest,
    `upsert_error` makes upsert_resources raise."""
    from discovery import ingest, store

    state = SimpleNamespace(library=[], failed=set(), upsert_error=None)

    async def upsert_resources(client, candidates, minhashes=None):
        if state.upsert_error:
            raise state.upsert_error
        return {c.url_canonical: i for i, c in enumerate(candidates, start=1)}

    async def ingest_all(client, embedder, input, candidates, ids):
        return ingest.IngestSummary(
            [
                ingest.IngestResult(
                    c.url_canonical,
                    ids[c.url_canonical],
                    error="RuntimeError: 429" if c.url_canonical in state.failed else None,
                    chunks=3,
                    embedded=3,
                )
                for c in candidates
            ]
        )

    async def set_library(client, exam_domain_id, level, selected, ids, run_id):
        state.library.append([s.candidate.url_canonical for s in selected])

    monkeypatch.setattr(store, "upsert_resources", upsert_resources)
    monkeypatch.setattr(ingest, "ingest_all", ingest_all)
    monkeypatch.setattr(store, "set_library", set_library)
    return state


def selection(n=3) -> run.RunResult:
    from discovery.models import SelectedResource

    res = run.RunResult(run=RunLog(input=INPUT))
    for i in range(1, n + 1):
        c = Candidate(
            url=f"https://x.com/{i}", title="t", source=Source.WEB_SEARCH, query=QUERIES[0]
        )
        c.url_canonical = c.url
        res.selected.append(SelectedResource(candidate=c, rank=i, final_score=1 - i / 10))
    res.run.finish(RunStatus.COMPLETED)
    return res


async def test_only_ingested_resources_join_the_library(fake_store):
    fake_store.failed.add("https://x.com/2")
    res = selection()
    await run.store_selection(None, None, res)

    assert fake_store.library == [["https://x.com/1", "https://x.com/3"]]
    assert res.run.status == RunStatus.COMPLETED  # selection's verdict stands
    assert res.run.error.startswith("ingest failed for 1 of 3: https://x.com/2: RuntimeError")
    assert res.run.stage_counts == {"ingested": 2, "chunks_embedded": 9}


async def test_nothing_ingested_keeps_the_old_library(fake_store):
    fake_store.failed |= {f"https://x.com/{i}" for i in (1, 2, 3)}
    res = selection()
    await run.store_selection(None, None, res)
    assert fake_store.library == []  # set_library([]) would have emptied it


async def test_a_db_error_while_storing_is_recorded_not_raised(fake_store):
    fake_store.upsert_error = RuntimeError("db down")
    res = selection()
    await run.store_selection(None, None, res)
    assert res.run.error == "store: RuntimeError: db down"
    assert res.ingest is None


async def test_discover_and_log_stores_before_the_last_save(saved, fake_store, monkeypatch):
    async def fake_discover(input, *, run, **kw):
        res = selection()
        res.run = run
        run.finish(RunStatus.COMPLETED)
        return res

    from datetime import UTC, datetime

    from discovery import store

    stored_at = []
    real_set_library = store.set_library

    async def set_library(*args):
        stored_at.append(datetime.now(UTC))
        await real_set_library(*args)

    monkeypatch.setattr(store, "set_library", set_library)
    monkeypatch.setattr(run, "discover", fake_discover)
    res = await run.discover_and_log(None, INPUT, embedder=object())
    assert fake_store.library  # stored
    assert saved.rows[-1][1] == RunStatus.COMPLETED
    assert res.run.stage_counts["ingested"] == 3  # in the row written last
    assert res.run.finished_at >= stored_at[0]  # latency includes storing


async def test_no_embedder_means_no_store(saved, fake_store, monkeypatch):
    async def fake_discover(input, *, run, **kw):
        res = selection()
        res.run = run
        return res

    monkeypatch.setattr(run, "discover", fake_discover)
    await run.discover_and_log(None, INPUT)
    assert fake_store.library == []


def test_cli_has_refresh_flag():
    args = run._parse_args(["--exam-domain-id", "2", "--level", "beginner", "--refresh"])
    assert args.refresh


async def test_cost_cap_stops_judging_and_gap_fill(gap_pipeline, monkeypatch):
    """Phase 8.2: each judge call here costs $0.50, the cap is $1."""
    real = judge.judge_one

    async def pricey(input, c, usage, model=None):
        usage.cost_usd += 0.50
        return await real(input, c, usage, model)

    monkeypatch.setattr(judge, "judge_one", pricey)
    res = await run.discover(INPUT, retrievers=[SiteRetriever()], cost_cap=1.0)

    capped = [c for c in res.candidates if c.rejection and "run cost cap" in c.rejection.detail]
    assert res.run.stage_counts["after_judge"] == 2 and len(capped) == 3
    assert res.run.cost_usd >= 1.0
    assert res.run.gap_fill_rounds == 0 and gap_pipeline == []  # no round started
    assert res.run.status == RunStatus.UNDER_RESOURCED
    assert res.run.error.startswith("cost cap $1.00 reached")


async def test_discover_logs_run_events_with_the_run_id(gap_pipeline, caplog):
    caplog.set_level(logging.INFO, logger="discovery.run")
    caplog.handler.addFilter(logs.ContextFilter())
    res = await run.discover(INPUT, retrievers=[SiteRetriever()], gap_fill_rounds=0)

    mine = {(str(res.run.id), INPUT.exam_domain_id, INPUT.level.value)}
    assert {(r.run_id, r.exam_domain_id, r.level) for r in caplog.records} == mine

    events = {r.event: r for r in caplog.records if hasattr(r, "event")}
    assert {"run_started", "stage", "run_finished"} <= set(events)
    finished = events["run_finished"]
    assert finished.status == res.run.status.value and finished.selected == len(res.selected)
    stages = [r.stage for r in caplog.records if getattr(r, "event", None) == "stage"]
    assert stages[0] == "after_cheap_vetting" and stages[-1] == "after_judge"
