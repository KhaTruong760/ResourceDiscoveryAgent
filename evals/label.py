"""Labeling helper (Phase 7.2): show each candidate of an eval run, record relevance 0/1/2.

The pool to label for a case is every page any variant of the run selected or sent on from
rerank (TREC-style pooling): what the metrics look at. Pages surfaced by more variants come
first. Already-labeled pages are skipped (--relabel to see them again), and each answer is
appended to evals/labels.jsonl as it's given, so quitting loses nothing.

The judge's scores are hidden unless --show-judge: labels are also what the judge is
calibrated against (7.5), and seeing its verdict first would pull the labels toward it.

Rubric (also in golden.yaml), for this case's domain AND level:
    2  would assign it: teaches the domain at this level, accurate, free and readable
    1  partly useful: on topic but partial, off-level, thin, or mostly background
    0  not useful: off-topic, broken, paywalled or login-walled, marketing, exam dump

Rule-based labels (--auto): pages that can't be useful whatever they say get 0 without a
person looking, recorded with labeler "auto:rule" and the reason as the note: HTTP 404/410
(gone), a paywall, the wrong language. Not HTTP 403/429 or timeouts: most of those are sites
blocking our fetcher (medium.com, stackoverflow.com, ...) and load fine in a browser.

Judge calibration uses human labels only (auto labels are left out), and only pages the judge
scored count for it. For a calibration set spread across cases, label those first:
--judged --per-case 5 shows up to 5 judged pages per case, then moves on.

Usage:
    python -m evals.label --name 2026-12-01 --auto                  # rule-based 0s first
    python -m evals.label --name 2026-12-01 --judged --per-case 5   # calibration set
    python -m evals.label --name 2026-12-01
    python -m evals.label --name 2026-12-01 --case tf-modules-intermediate --relabel
    python -m evals.label --name 2026-12-01 --status
"""

import argparse
import getpass
import sys
import textwrap
import webbrowser
from collections import defaultdict
from pathlib import Path
from typing import Any

from evals.data import (
    AUTO_LABELER_PREFIX,
    LABELS_PATH,
    REACHED,
    RUNS_DIR,
    GoldenCase,
    append_label,
    is_auto_labeler,
    load_golden,
    load_labels,
    load_run,
)

RULE_LABELER = AUTO_LABELER_PREFIX + "rule"
GONE_STATUSES = ("HTTP 404", "HTTP 410")
HELP = "0/1/2 label · o open in browser · m more text · s skip · b back to previous · q quit"


def pool(
    name: str, cases: list[GoldenCase], runs_dir: Path = RUNS_DIR
) -> dict[str, list[dict[str, Any]]]:
    """{case id: candidate rows to label, most-surfaced first}; one row per canonical URL."""
    by_case: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    votes: dict[tuple[str, str], int] = defaultdict(int)
    best: dict[tuple[str, str], int] = {}
    wanted = {c.id for c in cases}
    for snaps in load_run(name, runs_dir).values():
        for cid, snap in snaps.items():
            if cid not in wanted:
                continue
            for r in snap.candidates:
                if REACHED.index(r["reached"]) < REACHED.index("rerank"):
                    continue
                key = (cid, r["url_canonical"])
                votes[key] += 1
                stage = REACHED.index(r["reached"])
                # keep the row that got furthest: it has the extracted text and the judgement
                if stage > best.get(key, -1):
                    best[key] = stage
                    by_case[cid][r["url_canonical"]] = r
    return {
        cid: sorted(rows.values(), key=lambda r: (-votes[(cid, r["url_canonical"])], r["index"]))
        for cid, rows in by_case.items()
    }


def rule_label(r: dict[str, Any]) -> str | None:
    """Why this page is a 0 without looking at it, or None if a person has to look."""
    rej = r["rejection"]
    if not rej:
        return None
    if rej["reason"] == "http_error" and rej["detail"] in GONE_STATUSES:
        return rej["detail"]
    if rej["reason"] in ("paywall", "wrong_language"):
        return f"{rej['reason']}: {rej['detail']}"
    return None


def auto_label(
    name: str, cases: list[GoldenCase], runs_dir: Path = RUNS_DIR, labels_path: Path = LABELS_PATH
) -> int:
    """Append rule-based 0s for unlabeled pages in the pool; returns how many."""
    labels = load_labels(labels_path)
    pools = pool(name, cases, runs_dir)
    n = 0
    for c in cases:
        for r in pools.get(c.id, []):
            key = (c.id, r["url_canonical"])
            if key in labels or (why := rule_label(r)) is None:
                continue
            append_label(c.id, r["url_canonical"], 0, RULE_LABELER, note=why, path=labels_path)
            labels[key] = 0
            n += 1
    return n


def is_judged(r: dict[str, Any]) -> bool:
    """The judge scored it (a no-judge placeholder doesn't count): usable for calibration."""
    j = r["judgement"]
    return j is not None and not j["reason"].startswith("not judged")


def _wrap(text: str, indent: str = "    ") -> str:
    return textwrap.fill(text, width=100, initial_indent=indent, subsequent_indent=indent)


def show(r: dict[str, Any], *, show_judge: bool, more: bool = False) -> None:
    print(f"\n  {r['title']}")
    print(f"  {r['url']}")
    facts = [r["domain"], r["resource_type"] or "?"]
    if r["word_count"]:
        facts.append(f"{r['word_count']} words")
    if r["published_at"]:
        facts.append(f"published {r['published_at'][:10]}")
    if r["rejection"]:
        rej = r["rejection"]
        facts.append(f"rejected {rej['stage']}/{rej['reason']}")
    print("  " + " · ".join(facts))
    if r["snippet"]:
        print(_wrap(r["snippet"][:400]))
    if r["outline"]:
        heads = r["outline"] if more else r["outline"][:12]
        print("    outline: " + " | ".join(heads))
    if r["excerpt"]:
        words = r["excerpt"].split()
        print(_wrap(" ".join(words if more else words[:90]) + (" …" if not more else "")))
    elif not r["snippet"]:
        print("    (no text: open it in the browser)")
    if show_judge and (j := r["judgement"]):
        print(
            f"    judge: relevance {j['relevance']}, quality {j['quality']}, "
            f"{j['level_fit']}: {j['reason']}"
        )


def label_case(
    case: GoldenCase,
    rows: list[dict[str, Any]],
    labels: dict[tuple[str, str], int],
    *,
    labeler: str,
    show_judge: bool,
    relabel: bool,
    judged_only: bool = False,
    limit: int | None = None,
) -> bool:
    """Label one case's pool; False when the user quit."""
    todo = [
        r
        for r in rows
        if (relabel or (case.id, r["url_canonical"]) not in labels)
        and (not judged_only or is_judged(r))
    ][:limit]
    if not todo:
        return True
    print(f"\n=== {case.id}: {len(todo)} to label ({len(rows)} in pool)")
    print(f"    level {case.level.value}; objectives:")
    for o in case.objectives:
        print(f"    - {o}")
    print(f"    {HELP}")

    i = 0
    while i < len(todo):
        r = todo[i]
        key = (case.id, r["url_canonical"])
        show(r, show_judge=show_judge)
        if key in labels:
            print(f"    current label: {labels[key]}")
        while True:
            answer = input(f"  [{i + 1}/{len(todo)}] label> ").strip().lower()
            if answer in ("0", "1", "2"):
                append_label(case.id, r["url_canonical"], int(answer), labeler)
                labels[key] = int(answer)
                i += 1
                break
            if answer == "o":
                webbrowser.open(r["url"])
            elif answer == "m":
                show(r, show_judge=show_judge, more=True)
            elif answer == "s":
                i += 1
                break
            elif answer == "b":
                i = max(i - 1, 0)
                break
            elif answer == "q":
                return False
            else:
                print(f"    {HELP}")
    return True


def status(name: str, cases: list[GoldenCase]) -> None:
    labels = load_labels()
    human = load_labels(human_only=True)
    pools = pool(name, cases)
    total = done = done_human = calib = 0
    print(f"  {'case':42} labeled / pool   human   human & judged")
    for c in cases:
        rows = pools.get(c.id, [])
        n = sum((c.id, r["url_canonical"]) in labels for r in rows)
        h = sum((c.id, r["url_canonical"]) in human for r in rows)
        j = sum((c.id, r["url_canonical"]) in human and is_judged(r) for r in rows)
        total, done, done_human, calib = total + len(rows), done + n, done_human + h, calib + j
        print(f"  {c.id:42} {n:4} / {len(rows):4}   {h:5}   {j:5}")
    print(f"  {'all':42} {done:4} / {total:4}   {done_human:5}   {calib:5}")
    print("  human & judged: what judge calibration can use (target ~100, spread over cases)")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.label", description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True, help="eval run name (evals/runs/<name>)")
    p.add_argument("--case", action="append", help="only this case (repeatable)")
    p.add_argument("--labeler", default=getpass.getuser(), help="recorded with each label")
    p.add_argument("--show-judge", action="store_true", help="show the judge's scores (biasing)")
    p.add_argument("--relabel", action="store_true", help="also show pages already labeled")
    p.add_argument("--status", action="store_true", help="print labeled / pool per case")
    p.add_argument("--auto", action="store_true", help="write the rule-based 0s, then stop")
    p.add_argument("--judged", action="store_true", help="only pages the judge scored")
    p.add_argument("--per-case", type=int, help="label at most this many pages per case")
    args = p.parse_args(argv)
    if is_auto_labeler(args.labeler):
        p.error(f"--labeler can't start with {AUTO_LABELER_PREFIX!r}: that marks machine labels")

    cases = load_golden()
    if args.case:
        cases = [c for c in cases if c.id in args.case]
    if args.status:
        status(args.name, cases)
        return 0
    if args.auto:
        n = auto_label(args.name, cases)
        print(f"Wrote {n} rule-based labels ({RULE_LABELER}) to evals/labels.jsonl")
        return 0
    labels = load_labels()
    pools = pool(args.name, cases)
    try:
        for c in cases:
            if not label_case(
                c,
                pools.get(c.id, []),
                labels,
                labeler=args.labeler,
                show_judge=args.show_judge,
                relabel=args.relabel,
                judged_only=args.judged,
                limit=args.per_case,
            ):
                break
    except (EOFError, KeyboardInterrupt):
        print()
    print("Labels saved in evals/labels.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
