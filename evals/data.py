"""Files the eval reads and writes (Phase 7): the golden set, human labels, run snapshots.

    evals/golden.yaml                     cases: (exam domain, level, objectives, must_find)
    evals/labels.jsonl                    human relevance labels, one JSON object per line
    evals/runs/<name>/<variant>/<case>.json   what one pipeline variant did on one case
    evals/reports/<name>.md / .json       metrics over a run (run_eval.py report)

A snapshot holds every candidate the run saw, how far each got (`reached`), its judgement
and rejection, and the final selection, so metrics, labeling and judge calibration all work
offline from the files: no API calls and no DB after the run.

Labels are keyed by (case id, canonical URL): relevance depends on the case's domain and
level, and canonical URLs make copies of a page share a label. The file is append-only and
the last line for a key wins, so relabeling never loses history.
"""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from discovery.models import Candidate, Level, RejectionReason, Stage, Volatility
from discovery.vetting import canonicalize_url

EVALS_DIR = Path(__file__).resolve().parent
GOLDEN_PATH = EVALS_DIR / "golden.yaml"
LABELS_PATH = EVALS_DIR / "labels.jsonl"
RUNS_DIR = EVALS_DIR / "runs"
REPORTS_DIR = EVALS_DIR / "reports"

Label = Literal[0, 1, 2]

# --- Golden set (7.1) --------------------------------------------------------------------------


class GoldenCase(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    exam_domain_id: int
    level: Level
    volatility: Volatility = Volatility.MEDIUM
    objectives: list[str] = []
    # each entry: the canonical URLs one must-find resource may appear under
    must_find: list[tuple[str, ...]] = []

    @field_validator("must_find", mode="before")
    @classmethod
    def _canonical(cls, v: list[str | list[str]]) -> list[tuple[str, ...]]:
        return [tuple(canonicalize_url(u) for u in ([e] if isinstance(e, str) else e)) for e in v]


def load_golden(path: Path = GOLDEN_PATH) -> list[GoldenCase]:
    cases = [GoldenCase.model_validate(c) for c in yaml.safe_load(path.read_text())["cases"]]
    ids = [c.id for c in cases]
    if dupes := {i for i in ids if ids.count(i) > 1}:
        raise ValueError(f"duplicate case ids in {path.name}: {sorted(dupes)}")
    return cases


# --- Labels (7.2) ------------------------------------------------------------------------------


# Labels not given by a person carry a labeler starting with this, e.g. "auto:rule" for the
# rule-based 0s (label.py --auto). They count in the ranking metrics, but judge calibration
# uses human labels only: a machine label would measure agreement between machines.
AUTO_LABELER_PREFIX = "auto:"


def is_auto_labeler(labeler: str) -> bool:
    return labeler.startswith(AUTO_LABELER_PREFIX)


def load_labels(
    path: Path = LABELS_PATH, *, human_only: bool = False
) -> dict[tuple[str, str], Label]:
    """{(case id, canonical URL): 0/1/2}; the last line for a key wins. With human_only, keys
    whose last label came from an auto labeler are left out."""
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    if not path.is_file():
        return {}
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row["label"] not in (0, 1, 2):
            raise ValueError(f"{path.name}:{n}: label must be 0, 1 or 2")
        rows[(row["case"], row["url"])] = row
    return {
        key: row["label"]
        for key, row in rows.items()
        if not (human_only and is_auto_labeler(row.get("labeler", "")))
    }


def append_label(
    case: str, url: str, label: Label, labeler: str, note: str = "", path: Path = LABELS_PATH
) -> None:
    row = {
        "case": case,
        "url": url,
        "label": label,
        "labeler": labeler,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if note:
        row["note"] = note
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


# --- Snapshots ---------------------------------------------------------------------------------

# How far a candidate got. A rejection at a stage means it passed the stage before.
REACHED = ("retrieved", "cheap_vet", "rerank", "vetted", "judge", "selected")
_REACHED_BY_REJECTION = {
    Stage.CHEAP_VETTING: "retrieved",
    Stage.RERANK: "cheap_vet",
    Stage.FETCH: "rerank",  # fetch, extraction and near-dup all log stage fetch
    Stage.JUDGE: "vetted",
    Stage.SELECT: "judge",
}
EXCERPT_WORDS = 250  # of the extracted text, kept for labeling


def reached(c: Candidate, selected: set[str]) -> str:
    if c.rejection is not None:
        return _REACHED_BY_REJECTION[c.rejection.stage]
    if (c.url_canonical or c.url) in selected:
        return "selected"
    return "judge" if c.judgement else "retrieved"


def candidate_row(c: Candidate, selected: set[str], index: int) -> dict[str, Any]:
    j = c.judgement
    return {
        "index": index,  # retrieval order across the run, gap-fill rounds last
        "url": c.url,
        "url_canonical": c.url_canonical or canonicalize_url(c.url),
        "title": c.title,
        "snippet": c.snippet,
        "domain": c.domain,
        "source": c.source.value,
        "query": c.query.text,
        "intent": c.query.intent.value,
        "resource_type": c.resource_type.value if c.resource_type else None,
        "published_at": c.published_at.isoformat() if c.published_at else None,
        "word_count": c.word_count,
        "rerank_score": c.rerank_score,
        "judgement": j.model_dump(mode="json") if j else None,
        "rejection": c.rejection.model_dump(mode="json") if c.rejection else None,
        "reached": reached(c, selected),
        "outline": c.outline[:30],
        "excerpt": " ".join((c.extracted_text or "").split()[:EXCERPT_WORDS]),
    }


@dataclass
class Snapshot:
    """One variant's run on one case, as saved in evals/runs/<name>/<variant>/<case>.json."""

    case: str
    variant: str
    pipeline: dict[str, Any]  # config fingerprint (run_eval.pipeline_fingerprint)
    run: dict[str, Any]  # RunLog.model_dump(mode="json")
    candidates: list[dict[str, Any]]
    selected: list[dict[str, Any]]  # url_canonical, rank, final_score, score_parts
    gaps: list[str]
    retrieval_errors: list[str]

    @property
    def status(self) -> str:
        return self.run["status"]

    def shortlist(self) -> list[dict[str, Any]]:
        """First-round candidates that passed rerank, best first: what rerank sent on to be
        fetched and judged (the design's "top ~15 output"). Gap-fill rounds are left out, so
        variants with and without gap-fill compare on the same footing."""
        rows = [
            r
            for r in self.candidates
            if r["intent"] != "gap_fill" and REACHED.index(r["reached"]) >= REACHED.index("rerank")
        ]
        # rerank order; with no reranker (scores None) the stable sort keeps retrieval order
        return sorted(rows, key=lambda r: -(r["rerank_score"] or 0.0))

    def rejected(self, *reasons: RejectionReason) -> list[dict[str, Any]]:
        wanted = {r.value for r in reasons}
        return [r for r in self.candidates if r["rejection"] and r["rejection"]["reason"] in wanted]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__, indent=1))

    @classmethod
    def load(cls, path: Path) -> "Snapshot":
        return cls(**json.loads(path.read_text()))


def load_run(name: str, runs_dir: Path = RUNS_DIR) -> dict[str, dict[str, Snapshot]]:
    """{variant: {case id: Snapshot}} for evals/runs/<name>/."""
    root = runs_dir / name
    if not root.is_dir():
        raise FileNotFoundError(f"no eval run {root}")
    return {
        d.name: {p.stem: Snapshot.load(p) for p in sorted(d.glob("*.json"))}
        for d in sorted(root.iterdir())
        if d.is_dir()
    }
