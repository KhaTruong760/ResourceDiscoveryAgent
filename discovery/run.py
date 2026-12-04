"""Discovery orchestrator and CLI. So far: query generation (step 1), retrieval (step 2),
cheap vetting (step 3), rerank (step 4), expensive vetting (step 5: fetch, extract, near-dup),
the LLM judge (step 6), selection (step 7) and the gap-fill loop (step 8).

Only the rerank top RERANK_TOP_N are fetched and judged. Selection picks the final 5–8 and
lists the constraints it couldn't meet. Each gap-fill round (at most MAX_GAP_FILL_ROUNDS) has
the LLM write queries for those gaps, runs the new results through steps 2–6 (only the
GAP_FILL_RERANK_TOP_N best get fetched) and selects again from everything judged so far.
Gaps left after the last round → under_resourced.

`discover_and_log` (Phase 5.4) wraps `discover` with its discovery_runs row: counts per
stage, rejections, queries, tokens, cost and latency. `discover` itself never touches the DB,
so --subtopic runs and unit tests need no Supabase.

`discover_and_store` (Phase 6) is the full path for an exam domain: step 0 looks up the
shared library and returns it when it holds enough fresh resources (status library_hit, no
search). Otherwise it runs `discover_and_log` with an embedder, which stores the selection
before the run's last save: resources upserted, each one ingested into the tutor's documents
and document_chunks (discovery/ingest.py), and the ones that ingested made the library.

Usage (from the project root):

    # free-text subtopic, no DB needed; --docs-domain adds a docs search on those sites
    python -m discovery.run --subtopic "React useEffect" --level beginner --stop-after retrieve
    python -m discovery.run --subtopic "React useEffect" --level beginner --volatility high
    python -m discovery.run --subtopic "React useEffect" --level beginner --stop-after cheap_vet
    python -m discovery.run --subtopic "React useEffect" --level beginner --stop-after rerank
    python -m discovery.run --subtopic "React useEffect" --level beginner --reranker none
    python -m discovery.run --subtopic "React useEffect" --level beginner --gap-fill-rounds 0
    python -m discovery.run --subtopic "React useEffect" --level beginner --no-query-translation
    python -m discovery.run --subtopic "React useEffect" --level beginner --no-judge
    python -m discovery.run --subtopic "IAM roles" --certification-slug aws-saa-c03 --level beginner

    # an exam domain from the local DB (.env.test), the way the tutor will call it; near-dup
    # also checks the active resources already stored. A full run reuses a fresh library or
    # discovers, ingests and stores a new one, and is logged in discovery_runs (--no-save to
    # skip all DB writes, --refresh to skip the library lookup)
    python -m discovery.run --exam-domain-id 2 --level beginner
    python -m discovery.run --exam-domain-id 2 --level beginner --refresh
    python -m discovery.run --exam-domain-id 2 --level beginner --log-json --max-cost 0.50

Every run is held to RUN_COST_CAP_USD of LLM spend (--max-cost, 0 = no cap), and `--log-json`
writes structured logs (discovery/logs.py) to stderr. Background runs for enrollments go
through the queue and worker (discovery/worker.py), not this CLI.

Query plans and search responses are cached on disk (config.QUERY_CACHE_DIR,
config.SEARCH_CACHE_DIR), so a rerun of the same input costs nothing; --no-cache bypasses both.
"""

import argparse
import asyncio
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from discovery import config, judge, logs, query_gen, rerank, select, vetting
from discovery.cost import llm_cost_usd
from discovery.models import (
    Candidate,
    DiscoveryInput,
    Level,
    RejectionReason,
    RunLog,
    RunStatus,
    SelectedResource,
    Stage,
    Volatility,
)
from discovery.retrievers import default_retrievers, retrieve
from discovery.retrievers.base import RetrievalError, Retriever
from discovery.retrievers.official_docs import OfficialDocsRetriever
from discovery.retrievers.web_search import WebSearchRetriever

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from supabase import AsyncClient

    from discovery.ingest import Embedder, IngestSummary
    from discovery.store import LibraryEntry, StoredResource

STAGES = (
    "queries",
    "retrieve",
    "cheap_vet",
    "rerank",
    "fetch",
    "extract",
    "near_dup",
    "judge",
    "select",
)


@dataclass
class RunResult:
    run: RunLog
    candidates: list[Candidate] = field(default_factory=list)  # all of them, rejected included
    passed: list[Candidate] = field(default_factory=list)  # survivors of the last stage run
    retrieval_errors: list[str] = field(default_factory=list)
    # MinHash signature per passed url_canonical, for store.upsert_resources() (Phase 6)
    minhashes: dict[str, list[int]] = field(default_factory=dict)
    selected: list[SelectedResource] = field(default_factory=list)  # rank 1 first
    gaps: list[select.Gap] = field(default_factory=list)  # constraints the selection misses
    save_error: str | None = None  # discover_and_log() couldn't write the finished run
    # Phase 6: what ingest did per selected resource, or the stored library on a library hit
    ingest: "IngestSummary | None" = None
    library: list["LibraryEntry"] = field(default_factory=list)


async def discover(input: DiscoveryInput, *, run: RunLog | None = None, **kwargs) -> RunResult:
    """Run the pipeline for one (exam domain, level): `_discover` (below, which documents the
    keyword arguments) with the run's id, domain and level bound to every log record, and a
    run_started and a run_finished event (Phase 8.2)."""
    if run is not None and run.input != input:
        raise ValueError("run.input must be the input being run")
    run = run or RunLog(input=input)
    with logs.bind(
        run_id=str(run.id), exam_domain_id=input.exam_domain_id, level=input.level.value
    ):
        log.info(
            "run started: %s",
            input.exam_domain_name,
            extra={"event": "run_started", "subtopic": input.exam_domain_name},
        )
        result = await _discover(input, run=run, **kwargs)
        log.info(
            "run finished: %s",
            run.status,
            extra={
                "event": "run_finished",
                "status": run.status.value,
                "error": run.error,
                "latency_s": run.latency_s,
                "cost_usd": round(run.cost_usd, 6),
                "llm_input_tokens": run.llm_input_tokens,
                "llm_output_tokens": run.llm_output_tokens,
                "search_calls": run.search_calls,
                "rerank_calls": run.rerank_calls,
                "rerank_backend": run.rerank_backend,
                "gap_fill_rounds": run.gap_fill_rounds,
                "selected": len(run.selected_urls),
                "unmet_constraints": run.unmet_constraints,
            },
        )
        return result


async def _discover(
    input: DiscoveryInput,
    *,
    stop_after: str = "select",
    retrievers: list[Retriever] | None = None,
    use_cache: bool = True,
    existing: list["StoredResource"] | None = None,
    reranker: str = config.RERANKER,
    gap_fill_rounds: int = config.MAX_GAP_FILL_ROUNDS,
    query_translation: bool = True,
    use_judge: bool = True,
    judge_model: str = config.JUDGE_MODEL,
    cost_cap: float | None = config.RUN_COST_CAP_USD,
    run: RunLog,
) -> RunResult:
    """Run the pipeline for one (exam domain, level) up to `stop_after`.

    `existing` are stored resources the near-dup check compares against
    (store.get_near_dup_index()); None checks the batch only. `reranker` is the first
    backend to try (rerank.BACKENDS); "none" is the no-rerank ablation.

    When selection leaves constraints unmet, up to `gap_fill_rounds` gap-fill rounds run:
    the LLM writes queries for the gaps, and the new results go through steps 2–6 and join
    the pool for a fresh selection. Gaps left after that → UNDER_RESOURCED.

    Ablations (Phase 7.4): `query_translation=False` searches for the domain's own name
    (query_gen.template_queries) instead of LLM-written queries; `use_judge=False` gives
    every vetted candidate a neutral judgement (judge.skip_all) instead of calling the judge.
    Either one turns gap-fill off: its queries are LLM-written, and without the judge the
    gaps it would chase (objectives, exercises) can't be checked.

    `cost_cap` (Phase 8.2) bounds the run's LLM spend in USD (None = no cap): a judge call
    that would go over it isn't made (the page is judge_failed), and no gap-fill round starts
    once it's reached; run.error then says so.

    Never raises for an expected failure (LLM gave no queries, every search failed): the run
    is finished as FAILED with the error, so the caller can still log it."""
    if stop_after not in STAGES:
        raise ValueError(f"stop_after must be one of {STAGES}")
    result = RunResult(run=run)
    capped: str | None = None  # why the cost cap ended the run early

    if not (query_translation and use_judge):
        gap_fill_rounds = 0
    try:
        if query_translation:
            q = await query_gen.generate_queries(input, use_cache=use_cache)
        else:
            q = query_gen.template_queries(input)
    except query_gen.QueryGenError as e:
        run.finish(RunStatus.FAILED, f"query generation: {e}")
        return result
    run.queries = q.queries
    run.llm_input_tokens += q.input_tokens
    run.llm_output_tokens += q.output_tokens
    run.cost_usd += llm_cost_usd(config.QUERY_GEN_MODEL, q.input_tokens, q.output_tokens)
    if stop_after == "queries":
        run.finish(RunStatus.COMPLETED)
        return result

    # the same retrievers run the gap-fill queries, so their search caches carry over
    retrievers = retrievers or default_retrievers(input, use_cache=use_cache)
    try:
        r = await retrieve(run.queries, retrievers)
    except RetrievalError as e:
        run.finish(RunStatus.FAILED, f"retrieval: {e}")
        return result
    result.candidates = result.passed = r.candidates
    result.retrieval_errors = r.errors
    run.search_calls += r.search_calls
    run.stage_counts["retrieved"] = len(r.candidates)
    if stop_after == "retrieve":
        run.finish(RunStatus.COMPLETED)
        return result

    def done(status: RunStatus = RunStatus.COMPLETED) -> RunResult:
        run.record_rejections(result.candidates)
        run.finish(status, capped)
        return result

    judge_tokens = 0  # JUDGE_TOKEN_BUDGET is per subtopic, so gap-fill rounds share it

    async def vet_and_judge(
        batch: list[Candidate],
        *,
        label: str = "",
        prior: Sequence[Candidate] = (),
        seen: dict[str, Candidate] | None = None,
        top_n: int = config.RERANK_TOP_N,
        focus: str = "",
    ) -> list[Candidate] | None:
        """Steps 3–6 on a batch of new candidates: the first retrieval, or one gap-fill
        round's. `prior` are the judged survivors of earlier rounds, which near-dup compares
        the batch with; `seen` the URLs earlier rounds already handled. Stage counts are
        prefixed with `label`. Returns the batch's judged survivors, or None when
        `stop_after` ended the run (result.passed then holds that stage's survivors)."""
        nonlocal judge_tokens

        def count(stage: str, cs: list[Candidate]) -> None:
            run.stage_counts[f"{label}{stage}"] = len(cs)
            log.info(
                "%s%s: %d",
                label,
                stage,
                len(cs),
                extra={"event": "stage", "stage": f"{label}{stage}", "count": len(cs)},
            )

        passed = vetting.cheap_vet(batch, input.topic_volatility, seen=seen)
        count("after_cheap_vetting", passed)
        if stop_after == "cheap_vet":
            result.passed = passed
            return None

        rr = await rerank.rerank_candidates(
            input, passed, top_n=top_n, backend=reranker, focus=focus
        )
        passed = rr.kept
        backends = run.rerank_backend.split(",") if run.rerank_backend else []
        if rr.backend not in backends:  # a fallback in a later round mixes score scales
            run.rerank_backend = ",".join([*backends, rr.backend])
        run.rerank_calls += rr.api_calls
        count("after_rerank", passed)
        if stop_after == "rerank":
            result.passed = passed
            return None

        passed = await vetting.fetch_all(passed)
        count("after_fetch", passed)
        if stop_after == "fetch":
            result.passed = passed
            return None

        # CPU-bound (lxml): off the event loop, so concurrent runs (8.1) keep fetching
        passed = await asyncio.to_thread(vetting.extract_all, passed, input.topic_volatility)
        count("after_extract", passed)
        if stop_after == "extract":
            result.passed = passed
            return None

        # prior survivors go first, so a new page that copies one of them is the one dropped
        kept, signatures = vetting.near_dedup([*prior, *passed], existing or [])
        result.minhashes.update(signatures)
        new = {id(c) for c in passed}
        passed = [c for c in kept if id(c) in new]
        count("after_near_dup", passed)
        if stop_after == "near_dup":
            result.passed = passed
            return None

        if use_judge:
            j = await judge.judge_all(
                input,
                passed,
                token_budget=config.JUDGE_TOKEN_BUDGET - judge_tokens,
                cost_budget=None if cost_cap is None else cost_cap - run.cost_usd,
                model=judge_model,
            )
        else:
            j = judge.skip_all(passed)
        judge_tokens += j.usage.total_tokens
        run.llm_input_tokens += j.usage.input_tokens
        run.llm_output_tokens += j.usage.output_tokens
        run.cost_usd += j.usage.cost_usd
        count("after_judge", j.passed)
        if stop_after == "judge":
            result.passed = j.passed
            return None
        return j.passed

    pool = await vet_and_judge(result.candidates)
    if pool is None:
        return done()

    sel = select.select(input, pool, result.minhashes)
    while sel.gaps and run.gap_fill_rounds < gap_fill_rounds:
        if cost_cap is not None and run.cost_usd >= cost_cap:
            capped = (
                f"cost cap ${cost_cap:.2f} reached (${run.cost_usd:.4f}): "
                f"gap-fill stopped after {run.gap_fill_rounds} of {gap_fill_rounds} rounds"
            )
            log.warning(capped, extra={"event": "cost_cap", "cost_usd": run.cost_usd})
            break
        run.gap_fill_rounds += 1
        label = f"gap_fill_{run.gap_fill_rounds}/"
        try:
            g = await query_gen.generate_gap_queries(
                input, sel.gaps, run.queries, use_cache=use_cache
            )
            run.llm_input_tokens += g.input_tokens
            run.llm_output_tokens += g.output_tokens
            run.cost_usd += llm_cost_usd(config.QUERY_GEN_MODEL, g.input_tokens, g.output_tokens)
            run.queries = [*run.queries, *g.queries]  # a new list: never extend one we were given
            r = await retrieve(g.queries, retrievers)
        except (query_gen.QueryGenError, RetrievalError) as e:
            # the set from the earlier rounds still stands; another round would fail the same way
            log.warning("gap-fill round %d stopped: %s", run.gap_fill_rounds, e)
            result.retrieval_errors.append(f"{label} {type(e).__name__}: {e}")
            break
        result.retrieval_errors += r.errors
        run.search_calls += r.search_calls
        run.stage_counts[f"{label}retrieved"] = len(r.candidates)

        # URLs earlier rounds handled are duplicates, except ones only cut at rerank: ranked
        # for the gap, a lab that lost to articles in the general ranking can get in now
        seen: dict[str, Candidate] = {}
        for c in result.candidates:
            rej = c.rejection
            cut = rej is not None and (
                rej.stage == Stage.RERANK or rej.reason == RejectionReason.DUPLICATE_URL
            )
            if c.url_canonical and not cut:
                seen.setdefault(c.url_canonical, c)
        result.candidates += r.candidates
        new = await vet_and_judge(
            r.candidates,
            label=label,
            prior=pool,
            seen=seen,
            top_n=config.GAP_FILL_RERANK_TOP_N,
            focus="; ".join(g.wanted for g in sel.gaps),
        )
        pool = [*pool, *(new or [])]
        sel = select.select(input, pool, result.minhashes)

    # rejected only now: a page left out in one round can still make it in a later one
    for c, why in sel.unselected:
        c.reject(Stage.SELECT, RejectionReason.NOT_SELECTED, why)
    result.selected, result.gaps = sel.selected, sel.gaps
    result.passed = [s.candidate for s in sel.selected]
    run.selected_urls = [c.url for c in result.passed]
    run.unmet_constraints = [str(g) for g in sel.gaps]
    run.stage_counts["selected"] = len(result.passed)
    return done(RunStatus.UNDER_RESOURCED if sel.gaps else RunStatus.COMPLETED)


async def store_selection(client: "AsyncClient", embedder: "Embedder", result: RunResult) -> None:
    """Phase 6.1–6.2: upsert the selected resources, ingest each into the tutor's KB, then
    make the ones that ingested the library for the run's (exam_domain_id, level).

    Only ingested resources join the library: a library hit skips discovery, so a resource
    in the library the tutor can't search would stay unsearchable until the library goes
    stale. A failed ingest leaves the library smaller, and a library under
    LIBRARY_MIN_RESOURCES is rediscovered on the next run. Nothing ingested → the old library
    stays as it was.

    Never raises: the run is paid for. Problems go in run.error (the status stays what
    selection decided), and ingest results in result.ingest."""
    from discovery import ingest, store

    run = result.run
    candidates = [s.candidate for s in result.selected]
    try:
        ids = await store.upsert_resources(client, candidates, result.minhashes)
        summary = await ingest.ingest_all(client, embedder, run.input, candidates, ids)
        result.ingest = summary
        ok = {r.url_canonical for r in summary.ok}
        kept = [s for s in result.selected if s.candidate.url_canonical in ok]
        if kept:
            await store.set_library(
                client, run.input.exam_domain_id, run.input.level, kept, ids, run.id
            )
    except Exception as e:
        log.exception("could not store the selection of run %s", run.id)
        _add_error(run, f"store: {type(e).__name__}: {e}")
        return
    run.stage_counts["ingested"] = len(summary.ok)
    run.stage_counts["chunks_embedded"] = summary.embedded
    if summary.failed:
        failed = "; ".join(f"{r.url_canonical}: {r.error}" for r in summary.failed)
        _add_error(
            run, f"ingest failed for {len(summary.failed)} of {len(summary.results)}: {failed}"
        )


def _add_error(run: RunLog, error: str) -> None:
    """Keep an earlier error (e.g. the cost cap's) rather than overwrite it."""
    run.error = f"{run.error}; {error}" if run.error else error


async def discover_and_log(
    client: "AsyncClient",
    input: DiscoveryInput,
    *,
    embedder: "Embedder | None" = None,
    **kwargs,
) -> RunResult:
    """discover() plus its discovery_runs row (Phase 5.4). `kwargs` go to discover().

    The row is written as running before any API call, so a run that crashes or is killed
    still leaves a row (a "running" row that never finishes), then again when the run ends.
    The first write raises: nothing has been spent yet, and subtopic_resources.run_id needs
    the row. A failed last write doesn't throw away a paid-for run: it's logged and kept in
    RunResult.save_error, and the caller can retry store.save_run().

    With an `embedder`, a run that selected resources stores them (store_selection) before
    the last write, so the row's stage_counts and error include ingest."""
    from discovery import store  # needs the local stack; keep it off the --subtopic path

    run = RunLog(input=input)
    await store.save_run(client, run)
    try:
        result = await discover(input, run=run, **kwargs)
    except Exception as e:  # a bug: record it on the row, then let it surface
        run.finish(RunStatus.FAILED, f"crashed: {type(e).__name__}: {e}")
        try:
            await store.save_run(client, run)
        except Exception:
            log.exception("could not save crashed run %s", run.id)
        raise
    if embedder is not None and result.selected:
        await store_selection(client, embedder, result)
        run.finished_at = datetime.now(UTC)  # latency_s includes ingest (embedding is slow)
    try:
        await store.save_run(client, result.run)
    except Exception as e:
        log.exception("could not save run %s", run.id)
        result.save_error = f"{type(e).__name__}: {e}"
    return result


async def discover_and_store(
    client: "AsyncClient",
    input: DiscoveryInput,
    *,
    embedder: "Embedder",
    refresh: bool = False,
    **kwargs,
) -> RunResult:
    """The full run for an exam domain and level (Phase 6). `kwargs` go to discover().

    Step 0 (6.3): when the library holds at least LIBRARY_MIN_RESOURCES fresh resources
    (active, checked within LIBRARY_MAX_AGE_DAYS), they are the answer: the run is logged as
    library_hit with no API calls, and RunResult.library holds them. `refresh` skips the
    lookup. Otherwise discover_and_log() runs and stores its selection."""
    from discovery import store

    if not refresh:
        library = await store.get_library(client, input.exam_domain_id, input.level)
        if len(library) >= config.LIBRARY_MIN_RESOURCES:
            run = RunLog(input=input)
            run.selected_urls = [e.resource.url for e in library]
            run.stage_counts["library"] = len(library)
            run.finish(RunStatus.LIBRARY_HIT)
            result = RunResult(run=run, library=library)
            try:
                await store.save_run(client, run)
            except Exception as e:
                log.exception("could not save run %s", run.id)
                result.save_error = f"{type(e).__name__}: {e}"
            return result
    return await discover_and_log(client, input, embedder=embedder, **kwargs)


# --- CLI --------------------------------------------------------------------------------------


async def _load_input(
    args: argparse.Namespace,
) -> tuple[DiscoveryInput, list["StoredResource"] | None, "AsyncClient | None"]:
    """The run's input, the stored resources for near-dup and the DB client (DB inputs only)."""
    if args.exam_domain_id is not None:
        from discovery import store  # needs the local stack; keep it off the --subtopic path

        client = await store.get_client()
        input = await store.get_discovery_input(
            client, args.exam_domain_id, args.level, learning_objectives=args.objective
        )
        return input, await store.get_near_dup_index(client), client
    input = DiscoveryInput(
        certification_id=0,
        certification_slug=args.certification_slug or "",
        certification_name=args.certification_name or "",
        exam_domain_id=0,
        exam_domain_name=args.subtopic,
        learning_objectives=args.objective,
        level=args.level,
        topic_volatility=args.volatility,
    )
    return input, None, None


def _print_result(result: RunResult) -> None:
    run = result.run
    print(f"Run {run.id}: {run.status} in {run.latency_s:.1f}s")
    if run.error:
        print(f"Error: {run.error}")
    if result.library:
        print(f"\nLibrary hit: {len(result.library)} fresh resources, no search")
        for e in result.library:
            r = e.resource
            print(f"{e.rank:3}. {e.final_score:.3f}  {r.resource_type:11} {r.title[:60]}")
            print(f"     {r.url}")
        return
    print(f"LLM tokens: {run.llm_input_tokens} in / {run.llm_output_tokens} out")
    print(f"LLM cost: ${run.cost_usd:.4f}")
    if run.rerank_backend:
        print(f"Reranker: {run.rerank_backend} ({run.rerank_calls} API calls)")
    if run.gap_fill_rounds:
        print(f"Gap-fill rounds: {run.gap_fill_rounds}")
    print(f"\nQueries ({len(run.queries)}):")
    for q in run.queries:
        print(f"  [{q.intent}] {q.text}")
    if not result.candidates:
        return

    cands = result.candidates
    by_source = Counter(c.source.value for c in cands)
    unique = len({c.url for c in cands})
    print(
        f"\nCandidates: {len(cands)} ({unique} unique URLs) "
        f"from {run.search_calls} search calls (cache hits not counted)"
    )
    print("  by source: " + ", ".join(f"{s} {n}" for s, n in by_source.items()))
    for e in result.retrieval_errors:
        print(f"  error: {e}")
    print()
    for i, c in enumerate(cands, 1):
        kind = c.resource_type.value if c.resource_type else "?"
        title = c.title if len(c.title) <= 60 else c.title[:57] + "..."
        print(f"{i:3}. {c.source.value:13} {c.query.intent.value:15} {kind:11} {title}")
        print(f"     {c.url}")
        if c.rejection:
            r = c.rejection
            print(f"     REJECTED {r.stage}/{r.reason}: {r.detail}")
        elif c.word_count is not None:
            print(f"     {c.word_count} words, {c.language}, published {c.published_at or '?'}")
        if c.rerank_score is not None:
            print(f"     rerank {c.rerank_score:.3f}")
        if j := c.judgement:
            print(
                f"     judge: relevance {j.relevance}, quality {j.quality}, "
                f"level {j.level_fit}, objectives {len(j.covers_objectives)}"
                + (", has exercises" if j.has_exercises else "")
            )
            print(f"     reason: {j.reason}")

    if result.selected:
        print(f"\nSelected ({len(result.selected)}):")
        for s in result.selected:
            c = s.candidate
            kind = c.resource_type.value if c.resource_type else "?"
            parts = ", ".join(f"{k} {v:+.3f}" for k, v in s.score_parts.items() if v)
            print(f"{s.rank:3}. {s.final_score:.3f}  {kind:11} {c.title[:60]}")
            print(f"     {c.url}")
            print(f"     {parts}")
    for g in result.gaps:
        print(f"  GAP: {g}")
    if result.ingest:
        print(f"\nIngested {len(result.ingest.ok)} of {len(result.ingest.results)}:")
        for r in result.ingest.results:
            what = (
                f"document {r.document_id}, {r.chunks} chunks, {r.embedded} embedded"
                + (f", {r.deleted} deleted" if r.deleted else "")
                if r.ok
                else f"FAILED {r.error}"
            )
            print(f"  {what}  {r.url_canonical}")

    if len(run.stage_counts) > 1:
        print("\nStage counts: " + " → ".join(f"{k} {n}" for k, n in run.stage_counts.items()))
        dropped = Counter(f"{c.rejection.stage}/{c.rejection.reason}" for c in cands if c.rejection)
        for reason, n in dropped.most_common():
            print(f"  {reason}: {n}")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m discovery.run", description=__doc__.split("\n")[0])
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--subtopic", help="free-text topic to search for")
    target.add_argument("--exam-domain-id", type=int, help="exam_domains.id in the local DB")
    p.add_argument("--level", type=Level, choices=list(Level), required=True)
    p.add_argument("--stop-after", choices=STAGES, default="select")
    p.add_argument(
        "--reranker",
        choices=rerank.BACKENDS,
        default=config.RERANKER,
        help="first reranker to try; falls back cohere → local → none",
    )
    p.add_argument(
        "--volatility",
        type=Volatility,
        choices=list(Volatility),
        default=Volatility.MEDIUM,
        help="freshness cutoff, --subtopic only (DB inputs use the default for now)",
    )
    p.add_argument("--certification-slug", help="e.g. aws-saa-c03; picks the docs domains")
    p.add_argument("--certification-name", help="shown to the query-generation LLM")
    p.add_argument(
        "--objective", action="append", default=[], help="learning objective (repeatable)"
    )
    p.add_argument(
        "--docs-domain",
        action="append",
        default=[],
        help="search official docs on this domain instead of the certification's (repeatable)",
    )
    p.add_argument(
        "--gap-fill-rounds",
        type=int,
        default=config.MAX_GAP_FILL_ROUNDS,
        help="extra search rounds for unmet selection constraints (0 = off)",
    )
    p.add_argument(
        "--no-query-translation",
        action="store_true",
        help="ablation: search for the domain name, no LLM-written queries (no gap-fill)",
    )
    p.add_argument(
        "--no-judge",
        action="store_true",
        help="ablation: no LLM judge; selection by rerank and authority only (no gap-fill)",
    )
    p.add_argument(
        "--max-cost",
        type=float,
        default=config.RUN_COST_CAP_USD,
        help="LLM spend cap for the run in USD (default %(default)s; 0 = no cap)",
    )
    p.add_argument("--log-json", action="store_true", help="structured JSON logs on stderr")
    p.add_argument("--no-cache", action="store_true", help="bypass the query and search caches")
    p.add_argument(
        "--no-save",
        action="store_true",
        help="no DB writes: no discovery_runs row, resources, library or ingest "
        "(--exam-domain-id runs only)",
    )
    p.add_argument(
        "--refresh",
        action="store_true",
        help="skip the library lookup and discover again (--exam-domain-id runs only)",
    )
    return p.parse_args(argv)


async def _main(args: argparse.Namespace) -> int:
    input, existing, client = await _load_input(args)
    use_cache = not args.no_cache
    if args.docs_domain:
        retrievers = [
            WebSearchRetriever(use_cache=use_cache),
            OfficialDocsRetriever(args.docs_domain, use_cache=use_cache),
        ]
    else:
        retrievers = default_retrievers(input, use_cache=use_cache)
    kwargs = dict(
        stop_after=args.stop_after,
        retrievers=retrievers,
        use_cache=use_cache,
        existing=existing,
        reranker=args.reranker,
        gap_fill_rounds=args.gap_fill_rounds,
        query_translation=not args.no_query_translation,
        use_judge=not args.no_judge,
        cost_cap=args.max_cost or None,
    )
    # Only full runs of a real exam domain are logged and stored: discovery_runs.exam_domain_id
    # is a foreign key (so not --subtopic), and a run stopped early isn't a finished discovery.
    ablated = args.no_query_translation or args.no_judge or args.reranker == "none"
    save = client is not None and args.stop_after == "select" and not args.no_save
    if save and ablated:
        # an ablated selection is for comparing, not for learners: never store it
        print("Ablation run: not saved or stored (as with --no-save)")
        save = False
    if save:
        from discovery.ingest import TutorEmbedder

        embedder = TutorEmbedder()  # fails here, before any API call, if the tutor isn't there
        result = await discover_and_store(
            client, input, embedder=embedder, refresh=args.refresh, **kwargs
        )
    else:
        result = await discover(input, **kwargs)
    _print_result(result)
    if save:
        if result.save_error:
            print(f"\nNOT saved to discovery_runs: {result.save_error}")
        else:
            print(f"\nSaved to discovery_runs (local stack): id {result.run.id}")
    return 1 if result.run.status == RunStatus.FAILED else 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    # JSON logs include the INFO events (stages, run_finished); plain logs stay quiet
    logs.configure(
        json_output=args.log_json, level=logging.INFO if args.log_json else logging.WARNING
    )
    return asyncio.run(_main(args))


if __name__ == "__main__":
    sys.exit(main())
