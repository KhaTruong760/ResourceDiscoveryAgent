"""Discovery eval harness (Phase 7.3, 7.4, 7.5, 7.7).

Two steps, so metrics can be recomputed for free as labels come in:

1. `run`: run pipeline variants over the golden set and save one snapshot per (variant,
   case) in evals/runs/<name>/<variant>/<case>.json. This is the step that costs money.
2. `report`: metrics from the snapshots and evals/labels.jsonl, written to
   evals/reports/<name>.md and .json, compared with the baseline report.

Runs call `discover()` directly, the way `--no-save` does: nothing is written to the DB (no
discovery_runs row, no resources, library or ingest), the library lookup is skipped, and
near-dup compares within the run only, so a case's result doesn't depend on what earlier
runs stored. Inputs are loaded from the local DB (.env.test) by exam_domain_id, with the
case's objectives and volatility.

Variants (7.4); each is the full pipeline with one step switched off:
    baseline              everything on, gap-fill included
    no_query_translation  search for "<certification> <domain> <level modifier>" (no LLM)
    no_rerank             keep retrieval order; the first RERANK_TOP_N are fetched
    no_judge              neutral judgement for every vetted page; select on rerank+authority
Opt-in variants (run only when named in --variants):
    haiku_judge           the judge on claude-haiku-4-5 (no effort setting). Kept for re-checking
                          the judge model; Opus stays the judge, see
                          evals/reports/judge-compare-2026-12-02.md
The no-query-translation and no-judge variants also run without gap-fill (see discover()).

Query plans, search and rerank responses are cached on disk for 7 days, so variants that
share queries (baseline, no_rerank, no_judge) pay for search and rerank once. The judge is
not cached: every run of a variant with the judge pays for it (~$0.15–0.25 per case), and
its scores vary a little from run to run (Phase 5 saw a page move from relevance 3 to 2).

Usage (from the project root):

    python -m evals.run_eval run --dry-run                       # what would run, and cost
    python -m evals.run_eval run --variants baseline --cases aws-saa-secure-access-beginner
    python -m evals.run_eval run                                 # every variant, every case
    python -m evals.run_eval report --name 2026-12-01
    python -m evals.run_eval report --name 2026-12-01 --save-baseline
"""

import argparse
import asyncio
import json
import logging
import shutil
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from discovery import config
from discovery.models import DiscoveryInput
from evals import metrics
from evals.data import (
    REPORTS_DIR,
    RUNS_DIR,
    GoldenCase,
    Snapshot,
    candidate_row,
    load_golden,
    load_labels,
    load_run,
)

log = logging.getLogger(__name__)

VARIANTS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "no_query_translation": {"query_translation": False},
    "no_rerank": {"reranker": "none"},
    "no_judge": {"use_judge": False},
    "haiku_judge": {"judge_model": "claude-haiku-4-5"},
}
# Not in the default --variants: alternatives to compare against, not ablations.
OPT_IN_VARIANTS = {"haiku_judge"}
DEFAULT_VARIANTS = [v for v in VARIANTS if v not in OPT_IN_VARIANTS]
BASELINE_REPORT = REPORTS_DIR / "baseline.json"

# Rough per-case cost of a variant, for --dry-run and the --max-cost guard: LLM $ (query gen
# + judge, from the Phase 4–6 runs) and Tavily credits on a cold cache.
EST_COST_USD = {
    "baseline": 0.25,
    "no_query_translation": 0.20,
    "no_rerank": 0.25,
    "no_judge": 0.0,
    "haiku_judge": 0.08,
}
EST_SEARCH_CREDITS = {
    "baseline": 6,
    "no_query_translation": 2,
    "no_rerank": 0,
    "no_judge": 0,
    "haiku_judge": 0,
}


def pipeline_fingerprint() -> dict[str, Any]:
    """The settings that change results, saved with every snapshot and report, so a
    comparison with the baseline can say what changed."""
    return {
        "query_gen_model": config.QUERY_GEN_MODEL,
        "judge_model": config.JUDGE_MODEL,
        "judge_effort": config.JUDGE_EFFORT,
        "reranker": config.RERANKER,
        "rerank_top_n": config.RERANK_TOP_N,
        "judge_excerpt_words": config.JUDGE_EXCERPT_WORDS,
        "judge_min_relevance": config.JUDGE_MIN_RELEVANCE,
        "score_weights": config.SCORE_WEIGHTS,
        "level_misfit_penalty": config.LEVEL_MISFIT_PENALTY,
        "select": [config.SELECT_MIN, config.SELECT_MAX, config.MAX_PER_DOMAIN],
        "mmr_lambda": config.MMR_LAMBDA,
        "coverage_weight": config.COVERAGE_WEIGHT,
        "gap_fill_rounds": config.MAX_GAP_FILL_ROUNDS,
    }


# --- run ---------------------------------------------------------------------------------------


async def load_input(client: Any, case: GoldenCase) -> DiscoveryInput:
    from discovery import store

    return await store.get_discovery_input(
        client,
        case.exam_domain_id,
        case.level,
        learning_objectives=case.objectives,
        topic_volatility=case.volatility,
    )


def snapshot(case: GoldenCase, variant: str, result: Any) -> Snapshot:
    """A finished RunResult as a Snapshot."""
    selected = {s.candidate.url_canonical or s.candidate.url for s in result.selected}
    return Snapshot(
        case=case.id,
        variant=variant,
        pipeline=pipeline_fingerprint(),
        run=result.run.model_dump(mode="json"),
        candidates=[candidate_row(c, selected, i) for i, c in enumerate(result.candidates)],
        selected=[
            {
                "url_canonical": s.candidate.url_canonical,
                "url": s.candidate.url,
                "rank": s.rank,
                "final_score": s.final_score,
                "score_parts": s.score_parts,
            }
            for s in result.selected
        ],
        gaps=[str(g) for g in result.gaps],
        retrieval_errors=result.retrieval_errors,
    )


async def run_variants(
    name: str,
    cases: list[GoldenCase],
    variants: list[str],
    *,
    max_cost: float,
    overwrite: bool,
    runs_dir: Path = RUNS_DIR,
) -> int:
    """Run each variant on each case, saving snapshots as they finish. Cases already saved
    are skipped unless `overwrite`, so an interrupted run resumes. Returns failures."""
    from discovery import store
    from discovery.run import discover

    client = await store.get_client()
    spent, failures = 0.0, 0
    for variant in variants:
        for case in cases:
            path = runs_dir / name / variant / f"{case.id}.json"
            if path.exists() and not overwrite:
                print(f"  skip {variant}/{case.id} (saved)")
                continue
            if spent >= max_cost:
                print(f"\nStopped: ${spent:.2f} spent, --max-cost is ${max_cost:.2f}")
                return failures + 1
            input = await load_input(client, case)
            result = await discover(input, use_cache=True, **VARIANTS[variant])
            snap = snapshot(case, variant, result)
            snap.save(path)
            run = result.run
            spent += run.cost_usd
            failures += run.status == "failed"
            print(
                f"  {variant:21} {case.id:42} {run.status:15} "
                f"{len(result.selected)} selected  ${run.cost_usd:.3f}  {run.latency_s:.0f}s"
                + (f"  ERROR {run.error}" if run.error else "")
            )
    print(f"\nLLM cost of this run: ${spent:.2f}")
    return failures


# --- report ------------------------------------------------------------------------------------


def evaluate(
    cases: list[GoldenCase],
    snapshots: dict[str, dict[str, Snapshot]],
    labels: metrics.Labels,
    human_labels: metrics.Labels | None = None,
) -> dict[str, Any]:
    """Per-case metrics and summaries per variant, plus judge calibration. The metrics use
    every label; calibration uses `human_labels` only (all of `labels` when not given)."""
    by_id = {c.id: c for c in cases}
    out: dict[str, Any] = {"variants": {}}
    for variant, snaps in snapshots.items():
        per_case = {
            cid: metrics.case_metrics(by_id[cid], snap, labels)
            for cid, snap in snaps.items()
            if cid in by_id
        }
        out["variants"][variant] = {"summary": metrics.summarize(per_case), "cases": per_case}
    # baseline first: its judgements are the ones the pipeline actually uses; a variant on
    # another judge model would mix that model's scores into the pipeline judge's calibration
    ordered = sorted(
        (v for v in snapshots if "judge_model" not in VARIANTS.get(v, {})),
        key=lambda v: v != "baseline",
    )
    pairs = metrics.calibration_pairs(
        by_id,
        (s for v in ordered for s in snapshots[v].values()),
        labels if human_labels is None else human_labels,
    )
    out["calibration"] = metrics.calibration(pairs)
    return out


def _fmt(v: Any, key: str = "") -> str:
    if v is None:
        return "–"
    if key == "cost_usd" or key == "total_cost_usd":
        return f"${v:.3f}"
    if key in ("latency_s", "search_calls", "rerank_calls", "selected"):
        return f"{v:.1f}"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _delta(new: Any, old: Any, key: str) -> str:
    if not isinstance(new, int | float) or not isinstance(old, int | float):
        return ""
    d = new - old
    if abs(d) < 1e-9:
        return " (=)"
    return f" ({'+' if d > 0 else ''}{_fmt(d, key)})"


def render_report(
    name: str,
    results: dict[str, Any],
    baseline: dict[str, Any] | None,
    labels_count: int,
    pipeline: dict[str, Any],
    human_count: int | None = None,
) -> str:
    variants = list(results["variants"])
    lines = [
        f"# Discovery eval: {name}",
        "",
        f"Labels: {labels_count} in evals/labels.jsonl"
        + (f" ({human_count} human). " if human_count is not None else ". ")
        + (
            f"Compared with baseline report `{baseline['name']}` (deltas in brackets)."
            if baseline
            else "No baseline report to compare with yet (`report --save-baseline`)."
        ),
        "",
        "## Summary (mean over cases)",
        "",
        "| metric | " + " | ".join(variants) + " |",
        "|---|" + "---|" * len(variants),
    ]
    old_variants = baseline["results"]["variants"] if baseline else {}
    for key in ("cases", *metrics.SUMMARY_KEYS, "total_cost_usd", "failed"):
        cells = []
        for v in variants:
            s = results["variants"][v]["summary"]
            cell = _fmt(s.get(key), key)
            if f"{key}_n" in s:
                cell += f" [n={s[f'{key}_n']}]"
            if v in old_variants:
                cell += _delta(s.get(key), old_variants[v]["summary"].get(key), key)
            cells.append(cell)
        lines.append(f"| {key} | " + " | ".join(cells) + " |")

    lines += ["", "`[n=…]`: cases with a value (the rest had no labels, objectives or pages).", ""]
    low = [v for v in variants if (results["variants"][v]["summary"].get("labeled@8") or 0) < 0.9]
    if low:
        lines += [
            f"**Label coverage is under 90% for {', '.join(low)}:** precision and nDCG there "
            "rest on few labels. Run `python -m evals.label --name " + name + "` first.",
            "",
        ]

    if "baseline" in results["variants"] and len(variants) > 1:
        lines += ["## Ablations: what each step buys", ""]
        base = results["variants"]["baseline"]["summary"]
        for v in variants:
            if v == "baseline":
                continue
            s = results["variants"][v]["summary"]
            parts = []
            for key in ("ndcg@8", f"shortlist_ndcg@{metrics.SHORTLIST_K}", "must_find_recall"):
                if base.get(key) is not None and s.get(key) is not None:
                    parts.append(f"{key} {base[key] - s[key]:+.3f}")
            cost = base["total_cost_usd"] - s["total_cost_usd"]
            lines.append(
                f"- **{v}**: {'Opus over Haiku' if v == 'haiku_judge' else 'the step'} adds "
                + (", ".join(parts) if parts else "no measurable quality yet (needs labels)")
                + f", for ${cost:+.2f} over {s['cases']} cases "
                f"(search calls {base['search_calls'] or 0:.1f} vs {s['search_calls'] or 0:.1f})."
            )
        lines.append("")

    cal = results["calibration"]
    lines += [
        "## Judge calibration",
        "",
        f"{cal['n']} pages with both a judge score and a human label "
        "(target ~100 before trusting the judge for regression tests; auto labels are left "
        "out).",
        "",
        f"- Spearman ρ (judge 1–5 vs label 0–2): {_fmt(cal['spearman'])}",
        f"- Cohen's κ, quadratic (judge mapped to 0–2): {_fmt(cal['kappa_quadratic'])}",
        f"- Gate (judge ≥ {config.JUDGE_MIN_RELEVANCE} vs label ≥ 1): accuracy "
        f"{_fmt(cal['gate_accuracy'])}, κ {_fmt(cal['kappa_gate'])}; "
        f"{cal['judge_false_pass']} useless pages passed, "
        f"{cal['judge_false_reject']} useful pages rejected",
        "",
    ]
    if cal["n"]:
        lines += ["| human \\ judge | 0 | 1 | 2 |", "|---|---|---|---|"]
        for h in (0, 1, 2):
            row = [str(cal["confusion"][f"{h},{m}"]) for m in (0, 1, 2)]
            lines.append(f"| {h} | " + " | ".join(row) + " |")
        lines.append("")

    for v in variants:
        per_case = results["variants"][v]["cases"]
        lines += [
            f"## Cases: {v}",
            "",
            "| case | status | sel | p@8 | ndcg@8 | labeled@8 | must-find | obj cov | $ |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for cid, m in per_case.items():
            lines.append(
                f"| {cid} | {m['status']} | {m['selected']} | {_fmt(m['p@8'])} | "
                f"{_fmt(m['ndcg@8'])} | {_fmt(m['labeled@8'])} | {_fmt(m['must_find_recall'])} "
                f"| {_fmt(m['objective_coverage'])} | {_fmt(m['cost_usd'], 'cost_usd')} |"
            )
        missed = [
            (cid, url, stage)
            for cid, m in per_case.items()
            for url, stage in m["must_find_reached"]
            if stage != "selected"
        ]
        if missed:
            stages = Counter(stage for _, _, stage in missed)
            lines += [
                "",
                "Must-finds not selected, by the furthest stage they reached: "
                + ", ".join(f"{s} {n}" for s, n in stages.most_common()),
                "",
            ]
            lines += [f"- `{cid}` {url}: {stage}" for cid, url, stage in missed]
        lines.append("")

    lines += ["## Pipeline settings", "", "```json", json.dumps(pipeline, indent=1), "```", ""]
    if baseline and baseline.get("pipeline") != pipeline:
        changed = [k for k in pipeline if baseline.get("pipeline", {}).get(k) != pipeline[k]]
        lines += [f"Changed since the baseline: {', '.join(changed) or 'new keys'}.", ""]
    return "\n".join(lines)


def _load_baseline(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.is_file() else None


def report(
    name: str, *, compare: Path | None, save_baseline: bool, reports_dir: Path = REPORTS_DIR
) -> Path:
    cases = load_golden()
    labels = load_labels()
    human = load_labels(human_only=True)
    snapshots = load_run(name)
    results = evaluate(cases, snapshots, labels, human)
    pipelines = [s.pipeline for snaps in snapshots.values() for s in snaps.values()]
    pipeline = pipelines[0] if pipelines else pipeline_fingerprint()

    compare = compare or BASELINE_REPORT
    baseline = _load_baseline(compare)
    if baseline and baseline.get("name") == name:
        baseline = None  # don't compare a run with itself

    reports_dir.mkdir(parents=True, exist_ok=True)
    md = reports_dir / f"{name}.md"
    md.write_text(render_report(name, results, baseline, len(labels), pipeline, len(human)))
    data = {"name": name, "pipeline": pipeline, "results": results}
    (reports_dir / f"{name}.json").write_text(json.dumps(data, indent=1))
    if save_baseline:
        shutil.copyfile(reports_dir / f"{name}.json", BASELINE_REPORT)
        print(f"Saved as the baseline: {BASELINE_REPORT}")
    return md


# --- CLI ---------------------------------------------------------------------------------------


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m evals.run_eval", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run pipeline variants over the golden set")
    r.add_argument("--name", default=date.today().isoformat(), help="run name (default: today)")
    r.add_argument(
        "--variants",
        default=",".join(DEFAULT_VARIANTS),
        help=f"comma-separated (opt-in: {', '.join(sorted(OPT_IN_VARIANTS))})",
    )
    r.add_argument("--cases", help="comma-separated case ids (default: all)")
    r.add_argument("--max-cost", type=float, default=15.0, help="stop starting cases after this $")
    r.add_argument("--overwrite", action="store_true", help="rerun cases already saved")
    r.add_argument("--dry-run", action="store_true", help="list what would run and its cost")

    s = sub.add_parser("report", help="metrics for a run, compared with the baseline")
    s.add_argument("--name", default=date.today().isoformat())
    s.add_argument("--compare", type=Path, help=f"report .json to compare with ({BASELINE_REPORT})")
    s.add_argument("--save-baseline", action="store_true", help="make this report the baseline")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    if args.command == "report":
        path = report(args.name, compare=args.compare, save_baseline=args.save_baseline)
        print(f"Report: {path}")
        return 0

    cases = load_golden()
    if args.cases:
        wanted = args.cases.split(",")
        if unknown := set(wanted) - {c.id for c in cases}:
            print(f"unknown cases: {sorted(unknown)}", file=sys.stderr)
            return 2
        cases = [c for c in cases if c.id in wanted]
    variants = args.variants.split(",")
    if unknown := set(variants) - set(VARIANTS):
        print(f"unknown variants: {sorted(unknown)}; choose from {list(VARIANTS)}", file=sys.stderr)
        return 2

    todo = [
        (v, c)
        for v in variants
        for c in cases
        if args.overwrite or not (RUNS_DIR / args.name / v / f"{c.id}.json").exists()
    ]
    est = sum(EST_COST_USD[v] for v, _ in todo)
    credits = sum(EST_SEARCH_CREDITS[v] for v, _ in todo)
    print(
        f"Run {args.name}: {len(todo)} of {len(variants) * len(cases)} (variant, case) to run, "
        f"~${est:.2f} LLM and up to ~{credits} Tavily credits on a cold cache "
        f"(cache hits are free), ~{sum(v != 'no_rerank' for v, _ in todo)} Cohere calls"
    )
    if args.dry_run:
        for v, c in todo:
            print(f"  {v}/{c.id}")
        return 0
    failures = asyncio.run(
        run_variants(args.name, cases, variants, max_cost=args.max_cost, overwrite=args.overwrite)
    )
    print(f"Next: python -m evals.label --name {args.name}, then report --name {args.name}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
