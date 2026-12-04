"""Phase 7: golden set, metrics, judge calibration, snapshots, reports and the label pool.
All offline: snapshots are built from hand-made RunResults."""

import json
from types import SimpleNamespace

import pytest

from discovery import config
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
from discovery.vetting import canonicalize_url
from evals import compare_judges, data, label, metrics, run_eval
from evals.data import GoldenCase

# --- Golden set (7.1) ---------------------------------------------------------------------------


def test_golden_set_loads():
    cases = data.load_golden()
    assert 20 <= len(cases) <= 30
    assert len({c.id for c in cases}) == len(cases)
    assert {c.level for c in cases} == set(Level)
    assert len({c.volatility for c in cases}) == 3  # volatile and stable topics
    for c in cases:
        assert c.objectives and c.must_find, c.id
        for urls in c.must_find:
            assert all(u == canonicalize_url(u) for u in urls)


def test_must_find_alternatives_are_canonicalized():
    case = GoldenCase.model_validate(
        {
            "id": "x",
            "exam_domain_id": 1,
            "level": "beginner",
            "must_find": ["https://www.a.com/p/", ["https://b.com/q?utm_source=x", "http://c.com"]],
        }
    )
    assert case.must_find == [("https://a.com/p",), ("https://b.com/q", "https://c.com")]


def test_labels_round_trip_last_wins(tmp_path):
    path = tmp_path / "labels.jsonl"
    data.append_label("c1", "https://a.com", 2, "me", path=path)
    data.append_label("c1", "https://b.com", 0, "me", note="paywall", path=path)
    data.append_label("c1", "https://a.com", 1, "me", path=path)
    assert data.load_labels(path) == {("c1", "https://a.com"): 1, ("c1", "https://b.com"): 0}
    assert json.loads(path.read_text().splitlines()[1])["note"] == "paywall"
    assert data.load_labels(tmp_path / "missing.jsonl") == {}


def test_load_labels_human_only_goes_by_the_last_labeler(tmp_path):
    path = tmp_path / "labels.jsonl"
    data.append_label("c1", "https://a.com", 0, "auto:rule", path=path)
    data.append_label("c1", "https://b.com", 0, "auto:rule", path=path)
    data.append_label("c1", "https://b.com", 2, "me", path=path)  # a person overrode the rule
    assert data.load_labels(path) == {("c1", "https://a.com"): 0, ("c1", "https://b.com"): 2}
    assert data.load_labels(path, human_only=True) == {("c1", "https://b.com"): 2}


# --- Ranking metrics ----------------------------------------------------------------------------


def test_precision_counts_labeled_items_only():
    labels = {"a": 2, "b": 0, "c": 1}
    assert metrics.precision_at_k(["a", "b", "x", "c"], labels, 3) == 0.5  # x unlabeled
    assert metrics.precision_at_k(["x", "y"], labels, 2) is None
    assert metrics.labeled_at_k(["a", "b", "x", "c"], labels, 4) == 0.75


def test_ndcg():
    labels = {"a": 2, "b": 1, "c": 0}
    assert metrics.ndcg_at_k(["a", "b", "c"], labels, 3) == pytest.approx(1.0)
    # gains 2^l − 1: reversed order puts the 3 at rank 3 and the 1 at rank 2
    ideal = 3 + 1 / 1.5849625007
    got = 0 + 1 / 1.5849625007 + 3 / 2
    assert metrics.ndcg_at_k(["c", "b", "a"], labels, 3) == pytest.approx(got / ideal)
    # unlabeled counts as 0, and the ideal comes from every known label, not just the list
    assert metrics.ndcg_at_k(["x"], labels, 1) == 0.0
    assert metrics.ndcg_at_k(["c"], {"c": 0}, 1) is None


def test_spearman():
    assert metrics.spearman([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)
    assert metrics.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert metrics.spearman([1, 1, 1], [1, 2, 3]) is None
    scipy_stats = pytest.importorskip("scipy.stats")
    xs, ys = [5, 4, 4, 3, 2, 5, 1], [2, 2, 1, 1, 0, 2, 0]
    assert metrics.spearman(xs, ys) == pytest.approx(scipy_stats.spearmanr(xs, ys).statistic)


def test_cohen_kappa():
    assert metrics.cohen_kappa([0, 0, 1, 1], [0, 1, 1, 1], (0, 1)) == pytest.approx(0.5)
    assert metrics.cohen_kappa([0, 1, 2], [0, 1, 2], (0, 1, 2), "quadratic") == 1.0
    # an off-by-one disagreement costs less with quadratic weights than unweighted
    a, b = [0, 1, 2, 2, 1, 0], [0, 2, 2, 1, 1, 0]
    assert metrics.cohen_kappa(a, b, (0, 1, 2), "quadratic") > metrics.cohen_kappa(a, b, (0, 1, 2))
    assert metrics.cohen_kappa([], [], (0, 1)) is None


def test_judge_to_label_splits_at_the_pass_line():
    assert config.JUDGE_MIN_RELEVANCE == 3
    assert [metrics.judge_to_label(r) for r in (1, 2, 3, 4, 5)] == [0, 0, 1, 2, 2]


# --- Snapshots and case metrics -----------------------------------------------------------------

INPUT = DiscoveryInput(
    certification_id=1,
    certification_slug="aws-saa-c03",
    certification_name="AWS SAA",
    exam_domain_id=2,
    exam_domain_name="Secure access",
    learning_objectives=["least privilege", "SCPs"],
    level=Level.BEGINNER,
)
CASE = GoldenCase(
    id="case",
    exam_domain_id=2,
    level=Level.BEGINNER,
    objectives=["least privilege", "SCPs"],
    must_find=[("https://docs.aws.amazon.com/iam",), ("https://lost.com/a",), ("https://no.com",)],
)
Q = SearchQuery(text="q", intent=QueryIntent.EXPLAINED)


def judged(url: str, relevance: int, objectives=()) -> Candidate:
    c = Candidate(url=url, title=url, source=Source.WEB_SEARCH, query=Q, url_canonical=url)
    c.judgement = Judgement(
        relevance=relevance,
        level_fit="ok",
        quality=4,
        resource_type=ResourceType.TEXT,
        has_exercises=False,
        covers_objectives=list(objectives),
        reason="r",
    )
    return c


def rejected(url: str, stage: Stage, reason: RejectionReason, **kw) -> Candidate:
    c = Candidate(url=url, title=url, source=Source.WEB_SEARCH, query=Q, url_canonical=url, **kw)
    c.reject(stage, reason)
    return c


def result(status=RunStatus.COMPLETED, gaps=()):
    """A finished run: 2 selected, 1 not selected, rejections at each stage."""
    sel1 = judged("https://docs.aws.amazon.com/iam", 5, ["least privilege"])
    sel1.rerank_score = 0.9
    sel2 = judged("https://blog.com/a", 4)
    sel2.rerank_score = 0.5
    left = judged("https://c.com/a", 3)
    left.rerank_score = 0.7
    left.reject(Stage.SELECT, RejectionReason.NOT_SELECTED)
    low = judged("https://d.com/a", 2)
    low.rerank_score = 0.6
    low.reject(Stage.JUDGE, RejectionReason.LOW_RELEVANCE)
    dead = rejected("https://dead.com", Stage.FETCH, RejectionReason.HTTP_ERROR, rerank_score=0.8)
    cut = rejected("https://lost.com/a", Stage.RERANK, RejectionReason.BELOW_RERANK_CUTOFF)
    stale = rejected("https://old.com", Stage.CHEAP_VETTING, RejectionReason.STALE)
    dup = rejected("https://blog.com/a", Stage.CHEAP_VETTING, RejectionReason.DUPLICATE_URL)
    gap = judged("https://gap.com", 4)
    gap.query = SearchQuery(text="lab", intent=QueryIntent.GAP_FILL)
    gap.reject(Stage.SELECT, RejectionReason.NOT_SELECTED)

    run = RunLog(input=INPUT, search_calls=6, rerank_calls=1, cost_usd=0.2, gap_fill_rounds=1)
    run.finish(status)
    return SimpleNamespace(
        run=run,
        candidates=[sel1, sel2, left, low, dead, cut, stale, dup, gap],
        selected=[
            SelectedResource(candidate=sel1, rank=1, final_score=0.9),
            SelectedResource(candidate=sel2, rank=2, final_score=0.7),
        ],
        gaps=list(gaps),
        retrieval_errors=[],
    )


def test_snapshot_records_how_far_each_candidate_got():
    snap = run_eval.snapshot(CASE, "baseline", result())
    reached = {r["url"]: r["reached"] for r in snap.candidates if r["intent"] != "gap_fill"}
    assert reached == {
        "https://docs.aws.amazon.com/iam": "selected",
        "https://blog.com/a": "retrieved",  # the duplicate copy; the selected one comes first
        "https://c.com/a": "judge",
        "https://d.com/a": "vetted",
        "https://dead.com": "rerank",
        "https://lost.com/a": "cheap_vet",
        "https://old.com": "retrieved",
    }
    # the selected blog row is the first one with that URL
    assert snap.candidates[1]["reached"] == "selected"
    # shortlist: first round only, past rerank, by rerank score
    assert [r["url"] for r in snap.shortlist()] == [
        "https://docs.aws.amazon.com/iam",
        "https://dead.com",
        "https://c.com/a",
        "https://d.com/a",
        "https://blog.com/a",
    ]
    assert snap.pipeline["judge_model"] == config.JUDGE_MODEL


def test_snapshot_save_load(tmp_path):
    snap = run_eval.snapshot(CASE, "baseline", result())
    snap.save(tmp_path / "x" / "baseline" / "case.json")
    loaded = data.load_run("x", tmp_path)
    assert loaded["baseline"]["case"].__dict__ == json.loads(json.dumps(snap.__dict__))


def test_case_metrics():
    snap = run_eval.snapshot(CASE, "baseline", result())
    labels = {("case", "https://blog.com/a"): 1, ("case", "https://c.com/a"): 0}
    m = metrics.case_metrics(CASE, snap, labels)

    # final = [iam (must-find → 2), blog (1)]
    assert m["p@5"] == 1.0 and m["labeled@5"] == 1.0
    # the ideal holds all 3 must-finds (gain 3 each) and the blog (1): the two that weren't
    # selected count against the run
    dcg = 3 + 1 / 1.5849625007
    ideal = 3 + 3 / 1.5849625007 + 3 / 2 + 1 / 2.3219280949
    assert m["ndcg@5"] == pytest.approx(dcg / ideal)
    assert m["ndcg@8"] == pytest.approx(dcg / ideal)
    assert m["must_find_reached"] == [
        ("https://docs.aws.amazon.com/iam", "selected"),
        ("https://lost.com/a", "cheap_vet"),
        ("https://no.com", "missed"),
    ]
    assert m["must_find_recall"] == pytest.approx(1 / 3)
    assert m["must_find_retrieved"] == pytest.approx(2 / 3)
    # shortlist [iam 2, dead ?, c 0, d ?, blog 1]: 2 of 3 labeled are useful
    assert m["shortlist_p@15"] == pytest.approx(2 / 3)
    assert m["shortlist_labeled@15"] == pytest.approx(3 / 5)
    # rows that reached rerank or further: 6 (incl. the gap-fill page); 1 dead link
    assert m["dead_link_rate"] == pytest.approx(1 / 6)
    assert m["dup_rate"] == pytest.approx(1 / 9)
    assert m["stale_rate"] == pytest.approx(1 / 9)
    assert m["objective_coverage"] == 0.5
    assert m["constraints_met"] == 1.0 and m["diversity_met"] == 1.0
    assert (m["cost_usd"], m["search_calls"], m["selected"]) == (0.2, 6, 2)


def test_case_metrics_gaps():
    res = result(RunStatus.UNDER_RESOURCED, gaps=["need 1 more interactive"])
    m = metrics.case_metrics(CASE, run_eval.snapshot(CASE, "v", res), {})
    assert (m["constraints_met"], m["diversity_met"]) == (0.0, 0.0)


def test_summarize_skips_missing_values():
    s = metrics.summarize(
        {
            "a": {"p@5": 1.0, "cost_usd": 0.2, "status": "completed"},
            "b": {"p@5": None, "cost_usd": 0.3, "status": "failed"},
        }
    )
    assert s["p@5"] == 1.0 and s["p@5_n"] == 1
    assert s["total_cost_usd"] == pytest.approx(0.5) and s["failed"] == 1


# --- Calibration (7.5) and the report (7.7) -----------------------------------------------------


def test_calibration_pairs_skip_unlabeled_and_unjudged():
    base = run_eval.snapshot(CASE, "baseline", result())
    nojudge = run_eval.snapshot(CASE, "no_judge", result())
    for r in nojudge.candidates:
        if r["judgement"]:
            r["judgement"]["reason"] = "not judged (no-judge ablation)"
    labels = {
        ("case", "https://blog.com/a"): 1,
        ("case", "https://c.com/a"): 0,
        ("case", "https://d.com/a"): 0,
        ("case", "https://dead.com"): 0,  # never judged
    }
    pairs = metrics.calibration_pairs({"case": CASE}, [nojudge, base], labels)
    # iam is a must-find (assumed 2, not labeled) and is left out
    assert sorted(pairs) == [
        ("case", "https://blog.com/a", 4, 1),
        ("case", "https://c.com/a", 3, 0),
        ("case", "https://d.com/a", 2, 0),
    ]
    cal = metrics.calibration(pairs)
    assert cal["n"] == 3
    assert cal["judge_false_pass"] == 1  # c.com: judge 3 (pass), human 0
    assert cal["judge_false_reject"] == 0
    assert cal["confusion"]["0,1"] == 1 and cal["confusion"]["1,2"] == 1


def test_report_renders_and_compares_with_baseline(tmp_path, monkeypatch):
    snaps = {
        "baseline": {"case": run_eval.snapshot(CASE, "baseline", result())},
        "no_rerank": {"case": run_eval.snapshot(CASE, "no_rerank", result())},
    }
    labels = {("case", "https://blog.com/a"): 1}
    results = run_eval.evaluate([CASE], snaps, labels)
    old = json.loads(json.dumps({"name": "old", "pipeline": {}, "results": results}))
    old["results"]["variants"]["baseline"]["summary"]["p@5"] = 0.5
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(old))
    baseline = run_eval._load_baseline(path)

    md = run_eval.render_report("new", results, baseline, 1, run_eval.pipeline_fingerprint())
    assert "| p@5 | 1.000 (+0.500) | 1.000 (=) |" in md
    assert "## Ablations: what each step buys" in md
    assert "- **no_rerank**: the step adds ndcg@8 +0.000" in md
    assert "`case` https://lost.com/a: cheap_vet" in md
    assert "Changed since the baseline" in md  # the old report's pipeline was {}


def test_other_judge_variant_is_opt_in_and_left_out_of_calibration():
    assert "haiku_judge" in run_eval.VARIANTS
    assert "haiku_judge" not in run_eval._parse_args(["run"]).variants.split(",")
    labels = {("case", "https://blog.com/a"): 1}
    haiku = {"haiku_judge": {"case": run_eval.snapshot(CASE, "haiku_judge", result())}}
    assert run_eval.evaluate([CASE], haiku, labels)["calibration"]["n"] == 0
    both = haiku | {"baseline": {"case": run_eval.snapshot(CASE, "baseline", result())}}
    assert run_eval.evaluate([CASE], both, labels)["calibration"]["n"] == 1


def test_compare_judges_pairs_pages_and_lists_gate_flips(tmp_path):
    a = run_eval.snapshot(CASE, "baseline", result())
    b = run_eval.snapshot(CASE, "haiku_judge", result())
    flipped = next(r for r in b.candidates if r["url_canonical"] == "https://d.com/a")
    flipped["judgement"] = flipped["judgement"] | {"relevance": 4, "reason": "looks fine"}
    a.save(tmp_path / "r" / "baseline" / "case.json")
    b.save(tmp_path / "r" / "haiku_judge" / "case.json")

    md = compare_judges.compare(tmp_path / "r", "baseline", "haiku_judge")
    assert "pages judged by both" in md
    assert "baseline 2 (text) / haiku_judge 4 (text): https://d.com/a" in md
    assert "  - haiku_judge: looks fine" in md


def test_label_pool_dedups_and_orders_by_votes(tmp_path):
    snaps = {
        "baseline": run_eval.snapshot(CASE, "baseline", result()),
        "no_rerank": run_eval.snapshot(CASE, "no_rerank", result()),
    }
    # only the no_rerank run surfaced an extra page
    snaps["no_rerank"].candidates.append(
        snaps["no_rerank"].candidates[4] | {"url_canonical": "https://only.com", "index": 99}
    )
    for v, s in snaps.items():
        s.save(tmp_path / "r" / v / "case.json")

    pools = label.pool("r", [CASE], tmp_path)
    urls = [r["url_canonical"] for r in pools["case"]]
    assert urls[-1] == "https://only.com"  # one vote, the rest have two
    assert len(urls) == len(set(urls))
    assert "https://lost.com/a" not in urls  # cut at rerank: not in the pool
    assert "https://gap.com" in urls  # gap-fill pages are selected-pool candidates too
    # the selected copy of the blog is kept, not its duplicate_url twin
    blog = next(r for r in pools["case"] if r["url_canonical"] == "https://blog.com/a")
    assert blog["reached"] == "selected"


def test_auto_label_writes_rule_zeros_only(tmp_path):
    res = result()
    for url, reason, detail in [
        ("https://gone.com", RejectionReason.HTTP_ERROR, "HTTP 404"),
        ("https://medium.com/x", RejectionReason.HTTP_ERROR, "HTTP 403"),  # bot blocking
        ("https://paid.com", RejectionReason.PAYWALL, "isAccessibleForFree: false"),
    ]:
        c = Candidate(url=url, title=url, source=Source.WEB_SEARCH, query=Q, url_canonical=url)
        c.reject(Stage.FETCH, reason, detail)
        res.candidates.append(c)
    run_eval.snapshot(CASE, "baseline", res).save(tmp_path / "r" / "baseline" / "case.json")
    path = tmp_path / "labels.jsonl"
    data.append_label("case", "https://paid.com", 1, "me", path=path)  # already labeled: kept

    assert label.auto_label("r", [CASE], tmp_path, path) == 1
    assert data.load_labels(path) == {
        ("case", "https://gone.com"): 0,
        ("case", "https://paid.com"): 1,
    }
    row = json.loads(path.read_text().splitlines()[-1])
    assert row["labeler"] == "auto:rule" and row["note"] == "HTTP 404"
    assert label.auto_label("r", [CASE], tmp_path, path) == 0  # idempotent


def test_calibration_leaves_out_auto_labels():
    snaps = {"baseline": {"case": run_eval.snapshot(CASE, "baseline", result())}}
    labels = {("case", "https://blog.com/a"): 1, ("case", "https://d.com/a"): 0}
    human = {("case", "https://blog.com/a"): 1}  # d.com's 0 came from a rule
    results = run_eval.evaluate([CASE], snaps, labels, human)
    assert results["calibration"]["n"] == 1
    assert run_eval.evaluate([CASE], snaps, labels)["calibration"]["n"] == 2


def test_label_case_judged_only_and_per_case_limit(monkeypatch, tmp_path):
    snap = run_eval.snapshot(CASE, "baseline", result())
    snap.save(tmp_path / "r" / "baseline" / "case.json")
    pool = label.pool("r", [CASE], tmp_path)["case"]
    shown = []
    monkeypatch.setattr(label, "show", lambda r, **kw: shown.append(r["url_canonical"]))
    monkeypatch.setattr("builtins.input", lambda _: "s")
    label.label_case(
        CASE, pool, {}, labeler="me", show_judge=False, relabel=False, judged_only=True
    )
    assert "https://dead.com" in [r["url_canonical"] for r in pool]
    assert "https://dead.com" not in shown  # never judged
    assert len(shown) == len(set(shown)) == 5
    shown.clear()
    label.label_case(
        CASE, pool, {}, labeler="me", show_judge=False, relabel=False, judged_only=True, limit=2
    )
    assert len(shown) == 2
