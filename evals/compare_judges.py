"""Compare two judge variants page by page (offline, free).

For every case both variants ran, pairs the judgements on pages both judged and reports
how often they agree (relevance, quality, the relevance gate, level fit, type, exercises,
covered objectives), how much the selected sets overlap, and the biggest disagreements.
No labels needed: this says where the judges differ, not which one is right.

    python -m evals.compare_judges --name judge-compare-2026-12-02
    python -m evals.compare_judges --name <run> --a baseline --b haiku_judge
"""

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from scipy.stats import spearmanr

from discovery import config
from evals.data import RUNS_DIR


def _judged(snap: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """{canonical URL: judgement} for the first copy of each page that was really judged."""
    out: dict[str, dict[str, Any]] = {}
    for c in snap["candidates"]:
        j = c.get("judgement")
        if j and c["url_canonical"] not in out:
            out[c["url_canonical"]] = j
    return out


def _jaccard(x: list[str], y: list[str]) -> float:
    a, b = set(x), set(y)
    return len(a & b) / len(a | b) if a | b else 1.0


def compare(run_dir: Path, a: str, b: str) -> str:
    pairs: list[tuple[str, str, dict, dict]] = []
    lines_cases = []
    for fa in sorted((run_dir / a).glob("*.json")):
        fb = run_dir / b / fa.name
        if not fb.exists():
            continue
        sa, sb = json.loads(fa.read_text()), json.loads(fb.read_text())
        ja, jb = _judged(sa), _judged(sb)
        pairs += [(fa.stem, u, ja[u], jb[u]) for u in sorted(ja.keys() & jb.keys())]
        sel_a = {s["url_canonical"] for s in sa["selected"]}
        sel_b = {s["url_canonical"] for s in sb["selected"]}
        lines_cases.append(
            f"| {fa.stem} | {len(sel_a & sel_b)} / {len(sel_a)} / {len(sel_b)} "
            f"| {sa['run']['cost_usd']:.3f} / {sb['run']['cost_usd']:.3f} "
            f"| {'; '.join(sa['gaps']) or '–'} | {'; '.join(sb['gaps']) or '–'} |"
        )
    if not pairs:
        return f"No pages judged by both {a} and {b} in {run_dir}."

    n = len(pairs)
    ra, rb = [p[2]["relevance"] for p in pairs], [p[3]["relevance"] for p in pairs]
    qa, qb = [p[2]["quality"] for p in pairs], [p[3]["quality"] for p in pairs]
    gate = config.JUDGE_MIN_RELEVANCE
    objectives = mean(_jaccard(p[2]["covers_objectives"], p[3]["covers_objectives"]) for p in pairs)

    def share(pred) -> str:
        return f"{sum(map(pred, pairs)) / n:.0%}"

    out = [
        f"# Judge comparison: {a} vs {b} ({run_dir.name})",
        "",
        f"{n} pages judged by both.",
        "",
        f"| | {a} | {b} | agreement |",
        "|---|---|---|---|",
        f"| relevance, mean | {mean(ra):.2f} | {mean(rb):.2f} | exact "
        f"{share(lambda p: p[2]['relevance'] == p[3]['relevance'])}, within 1 "
        f"{share(lambda p: abs(p[2]['relevance'] - p[3]['relevance']) <= 1)}, "
        f"Spearman {spearmanr(ra, rb)[0]:.2f} |",
        f"| quality, mean | {mean(qa):.2f} | {mean(qb):.2f} | exact "
        f"{share(lambda p: p[2]['quality'] == p[3]['quality'])}, "
        f"Spearman {spearmanr(qa, qb)[0]:.2f} |",
        f"| passes the gate (relevance ≥ {gate}) | {sum(r >= gate for r in ra)} "
        f"| {sum(r >= gate for r in rb)} "
        f"| {share(lambda p: (p[2]['relevance'] >= gate) == (p[3]['relevance'] >= gate))} |",
        f"| objectives credited per page | "
        f"{mean(len(p[2]['covers_objectives']) for p in pairs):.2f} | "
        f"{mean(len(p[3]['covers_objectives']) for p in pairs):.2f} | mean Jaccard "
        f"{objectives:.2f} |",
    ]
    for k in ("level_fit", "resource_type", "has_exercises"):
        out.append(f"| {k} | | | {share(lambda p, k=k: p[2][k] == p[3][k])} |")
    out += [
        "",
        f"| case | selected: shared / {a} / {b} | $ {a} / {b} | gaps {a} | gaps {b} |",
        "|---|---|---|---|---|",
        *lines_cases,
        "",
        "## Gate disagreements",
        "",
    ]
    flips = [p for p in pairs if (p[2]["relevance"] >= gate) != (p[3]["relevance"] >= gate)]
    for case, url, x, y in flips:
        out += [
            f"- [{case}] {a} {x['relevance']} ({x['resource_type']}) / "
            f"{b} {y['relevance']} ({y['resource_type']}): {url}",
            f"  - {a}: {x['reason']}",
            f"  - {b}: {y['reason']}",
        ]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.compare_judges", description=__doc__)
    p.add_argument("--name", required=True, help="run name under evals/runs/")
    p.add_argument("--a", default="baseline")
    p.add_argument("--b", default="haiku_judge")
    args = p.parse_args(argv)
    print(compare(RUNS_DIR / args.name, args.a, args.b), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
