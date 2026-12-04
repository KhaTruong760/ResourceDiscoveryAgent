"""Eval metrics (Phase 7.3, 7.5). Pure functions over snapshots and labels; no I/O.

Ranking quality, against the human labels (0/1/2), on two lists per case:
- `final`: the selected set in rank order (what the learner and the tutor get), k = 5 and 8.
- `shortlist`: the first round's rerank top-N in rerank order (what gets fetched and
  judged), k = 15. This is where the no-rerank and no-query-translation ablations differ
  before the judge and selection can hide it.

    precision@k  share of the top k labeled ≥ 1, counting labeled items only
    nDCG@k       gain 2^label − 1 (0, 1, 3), ideal = the best k labels known for the case
                 (across every variant), so variants are scored against the same ideal;
                 unlabeled items count as gain 0 here
    labeled@k    share of the top k that has a label. Precision ignores unlabeled items and
                 nDCG counts them as 0, so a low labeled@k makes both unreliable: label first

Must-finds count as label 2 unless labels.jsonl says otherwise. Must-find recall is the
share of must-finds selected; `must_find_reached` also says how far each one got (retrieved,
passed rerank, judged, ...), which shows which stage loses it.

Pipeline health (no labels needed), per case:
    dead_link_rate  http_error among the pages fetched
    dup_rate        duplicate_url + near_duplicate among everything retrieved
    stale_rate      stale among everything retrieved
    objective_coverage  objectives covered by the selected set (judge's covers_objectives)
    constraints_met     status completed: no gaps left (diversity, count, objectives)

Judge calibration (7.5): judge relevance (1–5) against human labels (0–2) on the pairs that
have both. Spearman ρ on the raw scores; quadratic-weighted Cohen's κ after mapping the judge
to the label scale at its own threshold (1–2 → 0, 3 → 1, 4–5 → 2, with
JUDGE_MIN_RELEVANCE = 3 the pass line); and the gate: does the judge pass (≥ 3) the pages
humans call useful (≥ 1)?
"""

import math
from collections.abc import Iterable, Sequence
from datetime import datetime
from statistics import mean
from typing import Any

from discovery import config
from discovery.models import RejectionReason
from evals.data import REACHED, GoldenCase, Label, Snapshot

Labels = dict[tuple[str, str], Label]

FINAL_KS = (5, 8)
SHORTLIST_K = config.RERANK_TOP_N


def case_labels(case: GoldenCase, labels: Labels) -> dict[str, Label]:
    """{canonical URL: label} for one case: human labels, must-finds as 2 where unlabeled."""
    mine: dict[str, Label] = {url: 2 for urls in case.must_find for url in urls}
    mine.update({url: lab for (c, url), lab in labels.items() if c == case.id})
    return mine


# --- Ranking metrics ---------------------------------------------------------------------------


def precision_at_k(urls: Sequence[str], labels: dict[str, Label], k: int) -> float | None:
    """Share of the labeled items in the top k with label ≥ 1; None if none are labeled."""
    got = [labels[u] for u in urls[:k] if u in labels]
    return sum(lab >= 1 for lab in got) / len(got) if got else None


def labeled_at_k(urls: Sequence[str], labels: dict[str, Label], k: int) -> float | None:
    top = urls[:k]
    return sum(u in labels for u in top) / len(top) if top else None


def _dcg(gains: Iterable[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(urls: Sequence[str], labels: dict[str, Label], k: int) -> float | None:
    """nDCG@k with gain 2^label − 1; None when no known item is relevant (no ideal)."""
    ideal = _dcg(sorted((2**lab - 1 for lab in labels.values()), reverse=True)[:k])
    if ideal == 0:
        return None
    return _dcg(2 ** labels.get(u, 0) - 1 for u in urls[:k]) / ideal


def _dedup(urls: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(urls))


# --- Per case ----------------------------------------------------------------------------------


def must_find_reached(case: GoldenCase, snap: Snapshot) -> list[tuple[str, str]]:
    """(must-find URL, furthest stage any copy of it reached, or "missed")."""
    stage_of: dict[str, int] = {}
    for r in snap.candidates:
        i = REACHED.index(r["reached"])
        stage_of[r["url_canonical"]] = max(stage_of.get(r["url_canonical"], -1), i)
    out = []
    for urls in case.must_find:
        best = max((stage_of.get(u, -1) for u in urls), default=-1)
        out.append((urls[0], REACHED[best] if best >= 0 else "missed"))
    return out


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def case_metrics(case: GoldenCase, snap: Snapshot, labels: Labels) -> dict[str, Any]:
    lab = case_labels(case, labels)
    final = _dedup(s["url_canonical"] for s in snap.selected)
    shortlist = _dedup(r["url_canonical"] for r in snap.shortlist())

    m: dict[str, Any] = {"status": snap.status}
    for k in FINAL_KS:
        m[f"p@{k}"] = precision_at_k(final, lab, k)
        m[f"ndcg@{k}"] = ndcg_at_k(final, lab, k)
        m[f"labeled@{k}"] = labeled_at_k(final, lab, k)
    k = SHORTLIST_K
    m[f"shortlist_p@{k}"] = precision_at_k(shortlist, lab, k)
    m[f"shortlist_ndcg@{k}"] = ndcg_at_k(shortlist, lab, k)
    m[f"shortlist_labeled@{k}"] = labeled_at_k(shortlist, lab, k)

    reached = must_find_reached(case, snap)
    m["must_find_reached"] = reached
    m["must_find_recall"] = _rate(sum(s == "selected" for _, s in reached), len(reached))
    m["must_find_retrieved"] = _rate(sum(s != "missed" for _, s in reached), len(reached))

    rows = snap.candidates
    fetched = [r for r in rows if REACHED.index(r["reached"]) >= REACHED.index("rerank")]
    m["dead_link_rate"] = _rate(len(snap.rejected(RejectionReason.HTTP_ERROR)), len(fetched))
    dups = snap.rejected(RejectionReason.DUPLICATE_URL, RejectionReason.NEAR_DUPLICATE)
    m["dup_rate"] = _rate(len(dups), len(rows))
    m["stale_rate"] = _rate(len(snap.rejected(RejectionReason.STALE)), len(rows))

    by_url = {r["url_canonical"]: r for r in rows}
    covered = {
        o
        for url in final
        if (j := by_url.get(url, {}).get("judgement"))
        for o in j["covers_objectives"]
    }
    m["objective_coverage"] = _rate(len(covered & set(case.objectives)), len(case.objectives))
    m["constraints_met"] = float(snap.status == "completed")
    m["diversity_met"] = float(not any(g.startswith("need ") for g in snap.gaps))
    m["selected"] = len(final)

    run = snap.run
    m["cost_usd"] = float(run["cost_usd"])
    started, finished = run["started_at"], run["finished_at"]
    m["latency_s"] = _seconds(started, finished)
    m["search_calls"] = run["search_calls"]
    m["rerank_calls"] = run["rerank_calls"]
    m["gap_fill_rounds"] = run["gap_fill_rounds"]
    return m


def _seconds(start: str, end: str | None) -> float | None:
    if not end:
        return None
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


# --- Aggregation -------------------------------------------------------------------------------

# Metrics averaged over cases in the summary, in report order.
SUMMARY_KEYS = (
    "p@5",
    "ndcg@5",
    "p@8",
    "ndcg@8",
    "labeled@8",
    f"shortlist_p@{SHORTLIST_K}",
    f"shortlist_ndcg@{SHORTLIST_K}",
    f"shortlist_labeled@{SHORTLIST_K}",
    "must_find_recall",
    "must_find_retrieved",
    "objective_coverage",
    "constraints_met",
    "diversity_met",
    "dead_link_rate",
    "dup_rate",
    "stale_rate",
    "selected",
    "cost_usd",
    "latency_s",
    "search_calls",
    "rerank_calls",
)


def summarize(per_case: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Mean of each SUMMARY_KEYS metric over the cases that have a value, plus counts."""
    out: dict[str, Any] = {"cases": len(per_case)}
    for key in SUMMARY_KEYS:
        values = [m[key] for m in per_case.values() if m.get(key) is not None]
        out[key] = mean(values) if values else None
        if len(values) < len(per_case):
            out[f"{key}_n"] = len(values)
    out["total_cost_usd"] = sum(m["cost_usd"] for m in per_case.values())
    out["failed"] = sum(m["status"] == "failed" for m in per_case.values())
    return out


# --- Judge calibration (7.5) -------------------------------------------------------------------


def judge_to_label(relevance: int) -> Label:
    """The judge's 1–5 on the 0–2 label scale, split at its own pass line."""
    if relevance < config.JUDGE_MIN_RELEVANCE:
        return 0
    return 1 if relevance == config.JUDGE_MIN_RELEVANCE else 2


def _ranks(xs: Sequence[float]) -> list[float]:
    """1-based ranks, ties averaged."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Spearman ρ (Pearson on tie-averaged ranks); None if either side is constant."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = mean(rx), mean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / math.sqrt(vx * vy) if vx and vy else None


def cohen_kappa(
    a: Sequence[int], b: Sequence[int], categories: Sequence[int], weights: str | None = None
) -> float | None:
    """Cohen's κ; weights None (nominal), "linear" or "quadratic" (ordinal categories)."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)

    def w(i: int, j: int) -> float:  # disagreement weight
        if weights is None:
            return float(i != j)
        d = abs(i - j) / (k - 1)
        return d if weights == "linear" else d * d

    observed = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b, strict=True):
        observed[idx[x]][idx[y]] += 1 / n
    pa = [sum(row) for row in observed]
    pb = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    do = sum(w(i, j) * observed[i][j] for i in range(k) for j in range(k))
    de = sum(w(i, j) * pa[i] * pb[j] for i in range(k) for j in range(k))
    return 1 - do / de if de else None


def calibration_pairs(
    cases: dict[str, GoldenCase], snapshots: Iterable[Snapshot], labels: Labels
) -> list[tuple[str, str, int, Label]]:
    """(case, URL, judge relevance, human label) for every labeled page the real judge saw.
    Must-finds without a human label are left out: their 2 is an assumption, not a label.
    A page judged in several variants is taken once, from the first snapshot given."""
    pairs: dict[tuple[str, str], tuple[str, str, int, Label]] = {}
    for snap in snapshots:
        if snap.case not in cases:
            continue
        for r in snap.candidates:
            j = r["judgement"]
            key = (snap.case, r["url_canonical"])
            if j is None or key in pairs or key not in labels:
                continue
            if j["reason"].startswith("not judged"):  # judge.skip_all's placeholder
                continue
            pairs[key] = (snap.case, r["url_canonical"], j["relevance"], labels[key])
    return list(pairs.values())


def calibration(pairs: Sequence[tuple[str, str, int, Label]]) -> dict[str, Any]:
    judge = [p[2] for p in pairs]
    human = [p[3] for p in pairs]
    mapped = [judge_to_label(r) for r in judge]
    gate_judge = [int(r >= config.JUDGE_MIN_RELEVANCE) for r in judge]
    gate_human = [int(h >= 1) for h in human]
    confusion = {f"{h},{m}": 0 for h in (0, 1, 2) for m in (0, 1, 2)}
    for h, m in zip(human, mapped, strict=True):
        confusion[f"{h},{m}"] += 1
    n = len(pairs)
    return {
        "n": n,
        "spearman": spearman(judge, human),
        "kappa_quadratic": cohen_kappa(human, mapped, (0, 1, 2), "quadratic"),
        "kappa_gate": cohen_kappa(gate_human, gate_judge, (0, 1)),
        "gate_accuracy": _rate(sum(a == b for a, b in zip(gate_human, gate_judge, strict=True)), n),
        # pages humans call useless that the judge passes, and useful ones it rejects
        "judge_false_pass": sum(h == 0 and g == 1 for h, g in zip(human, gate_judge, strict=True)),
        "judge_false_reject": sum(
            h >= 1 and g == 0 for h, g in zip(human, gate_judge, strict=True)
        ),
        "confusion": confusion,  # "human,judge mapped to 0–2" → count
    }
