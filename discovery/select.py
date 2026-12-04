"""Selection (pipeline step 7, Phase 5.1–5.2): pick the final 5–8 resources from the judged
candidates, and say which constraints the pick couldn't meet.

Everything here is deterministic code; no LLM. Three parts:

1. `score()`: one number per candidate, so candidates can be compared.

       final_score = 0.30·rerank + 0.30·relevance + 0.20·quality + 0.20·authority − penalty

   Every component is 0–1 before weighting (SCORE_WEIGHTS): the rerank score as the
   reranker returned it (0 when no reranker ran), the judge's 1–5 scores as (s − 1) / 4, and
   authority from AUTHORITY_PRIOR (official vendor docs > allowlisted educators > unknown).
   "Official" means the certification vendor's docs domains plus any domain the official-docs
   retriever returned (it only searches official sites), so a docs page found by web search
   scores the same as one found by the docs search.
   The penalty is LEVEL_MISFIT_PENALTY when the judge said too_easy / too_hard.

2. `select()`: a greedy pick, one resource at a time, in two passes:
   a. Constraints first: for each DIVERSITY_MINIMUMS rule still short (≥2 text/docs,
      ≥1 interactive), take the best candidate that fits it (`fits()`: of a fitting type,
      or, for interactive, any page the judge found exercises on). Doing these first means a
      lone interactive page can't be crowded out by eight good articles.
   b. Then fill up to SELECT_MAX with the best of the rest.
   "Best" is the MMR gain (maximal marginal relevance):

       gain = λ·final_score − (1 − λ)·max similarity to what's already picked
              + COVERAGE_WEIGHT · share of the objectives it newly covers

   so a slightly lower-scored page that teaches something the set lacks beats a near-copy of
   one already in it. Similarity is the larger of the objective overlap (Jaccard of
   covers_objectives) and the text overlap (MinHash Jaccard estimate from near-dup). A
   domain that already has MAX_PER_DOMAIN picks is skipped.

3. `find_gaps()` (5.2): the constraints the final set misses, as `Gap`s: too few of a type,
   fewer than SELECT_MIN, or learning objectives nothing covers. The gap-fill loop (5.3,
   run.py) turns these into targeted queries (`Gap.wanted` says what to look for); with
   gaps left after the last round, the run is under_resourced.

`select()` doesn't change the candidates; the caller rejects the unselected ones (with the
reason `select()` gives) once it's done, since gap-fill may give them another chance.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from discovery import config
from discovery.models import Candidate, DiscoveryInput, ResourceType, SelectedResource, Source
from discovery.retrievers.base import host_matches
from discovery.retrievers.official_docs import docs_domains_for

# --- Scoring (5.1) -----------------------------------------------------------------------------


def official_domains(input: DiscoveryInput, candidates: list[Candidate]) -> set[str]:
    """The vendor's docs domains, plus the domains the official-docs retriever found pages on
    (e.g. react.dev from --docs-domain, where there's no certification to map)."""
    found = {c.domain for c in candidates if c.source == Source.OFFICIAL_DOCS}
    return set(docs_domains_for(input.certification_slug)) | found


def authority(c: Candidate, official: set[str]) -> str:
    """Which AUTHORITY_PRIOR tier a candidate falls in."""
    if host_matches(c.domain, official):
        return "official"
    if host_matches(c.domain, config.DOMAIN_ALLOWLIST):
        return "allowlisted"
    return "unknown"


def _unit(score: int) -> float:
    """A 1–5 judge score as 0–1."""
    return (score - 1) / 4


def score(c: Candidate, official: set[str]) -> tuple[float, dict[str, float]]:
    """(final_score, weighted parts). The parts add up to final_score; "penalty" is ≤ 0.
    `official` is official_domains() for the run."""
    j = c.judgement
    if j is None:
        raise ValueError(f"{c.url} has no judgement; only judged candidates can be scored")
    w = config.SCORE_WEIGHTS
    parts = {
        # None when the reranker was "none": the same 0 for everyone, so it can't change the order
        "rerank": w["rerank"] * (c.rerank_score or 0.0),
        "relevance": w["relevance"] * _unit(j.relevance),
        "quality": w["quality"] * _unit(j.quality),
        "authority": w["authority"] * config.AUTHORITY_PRIOR[authority(c, official)],
        "penalty": -config.LEVEL_MISFIT_PENALTY if j.level_fit != "ok" else 0.0,
    }
    return sum(parts.values()), parts


# --- Similarity for MMR ------------------------------------------------------------------------


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def minhash_similarity(a: Sequence[int], b: Sequence[int]) -> float:
    """Estimated Jaccard of two texts: the share of MinHash positions where they agree."""
    if not a or len(a) != len(b):
        return 0.0
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def similarity(a: Candidate, b: Candidate, signatures: dict[str, list[int]]) -> float:
    """0–1: how much picking both would repeat the same material."""
    objectives = _jaccard(set(_objectives(a)), set(_objectives(b)))
    text = minhash_similarity(
        signatures.get(a.url_canonical or "", []), signatures.get(b.url_canonical or "", [])
    )
    return max(objectives, text)


def _objectives(c: Candidate) -> list[str]:
    return c.judgement.covers_objectives if c.judgement else []


# --- Gaps (5.2) --------------------------------------------------------------------------------

# What each type means in search terms, for gap-fill queries and the gap-fill rerank focus.
TYPE_WANTED: dict[ResourceType, str] = {
    ResourceType.TEXT: "a tutorial, article or guide",
    ResourceType.DOCS: "official reference documentation",
    ResourceType.INTERACTIVE: "a hands-on lab, sandbox or playground, or a tutorial with "
    "practice exercises or challenges",
    ResourceType.VIDEO: "a video lesson",
}


@dataclass(frozen=True)
class Gap:
    """One constraint the selected set doesn't meet, with what's needed to meet it."""

    kind: Literal["type", "count", "objective"]
    needed: int  # how many more resources (type, count) or uncovered objectives (objective)
    types: frozenset[ResourceType] = frozenset()  # kind "type": any of these would do
    objectives: tuple[str, ...] = ()  # kind "objective": the ones nothing covers

    def __str__(self) -> str:
        if self.kind == "type":
            names = " or ".join(sorted(t.value for t in self.types))
            return f"need {self.needed} more {names}"
        if self.kind == "count":
            return f"need {self.needed} more resources (minimum {config.SELECT_MIN})"
        return "objectives not covered: " + "; ".join(self.objectives)

    @property
    def wanted(self) -> str:
        """What would close the gap, in words a search query or reranker can use."""
        if self.kind == "type":
            return " or ".join(TYPE_WANTED[t] for t in sorted(self.types))
        if self.kind == "count":
            return f"{self.needed} more good free resources of any kind"
        return "resources that teach: " + "; ".join(self.objectives)


def fits(c: Candidate, types: frozenset[ResourceType]) -> bool:
    """Whether `c` counts toward a DIVERSITY_MINIMUMS rule for `types`. A page with
    exercises counts as interactive whatever its type, so one tutorial with challenges can
    meet both the text and the interactive rule: the learner gets reading and practice."""
    if c.resource_type in types:
        return True
    return ResourceType.INTERACTIVE in types and bool(c.judgement and c.judgement.has_exercises)


def find_gaps(input: DiscoveryInput, chosen: list[Candidate]) -> list[Gap]:
    """The constraints `chosen` misses; [] when the set is good to go."""
    gaps = []
    for types, minimum in config.DIVERSITY_MINIMUMS:
        have = sum(fits(c, types) for c in chosen)
        if have < minimum:
            gaps.append(Gap("type", minimum - have, types=types))
    if len(chosen) < config.SELECT_MIN:
        gaps.append(Gap("count", config.SELECT_MIN - len(chosen)))
    covered = {o for c in chosen for o in _objectives(c)}
    uncovered = tuple(o for o in input.learning_objectives if o not in covered)
    if uncovered:
        gaps.append(Gap("objective", len(uncovered), objectives=uncovered))
    return gaps


# --- Selection (5.1) ---------------------------------------------------------------------------


@dataclass
class Selection:
    selected: list[SelectedResource]  # rank 1 first
    unselected: list[tuple[Candidate, str]] = field(default_factory=list)  # with the reason
    gaps: list[Gap] = field(default_factory=list)


def select(
    input: DiscoveryInput,
    candidates: list[Candidate],
    signatures: dict[str, list[int]] | None = None,
) -> Selection:
    """Pick up to SELECT_MAX of the judged `candidates` (see the module docstring).

    `signatures` are the MinHash signatures by url_canonical from vetting.near_dedup(), for
    text similarity; without them, similarity is objective overlap only."""
    signatures = signatures or {}
    official = official_domains(input, candidates)
    scored = {id(c): score(c, official) for c in candidates}
    n_objectives = len(input.learning_objectives)

    chosen: list[Candidate] = []
    picked: set[int] = set()  # id()s; pydantic models compare by value, not identity
    per_domain: Counter[str] = Counter()
    covered: set[str] = set()

    def gain(c: Candidate) -> float:
        redundancy = max((similarity(c, s, signatures) for s in chosen), default=0.0)
        new = len(set(_objectives(c)) - covered) / n_objectives if n_objectives else 0.0
        return (
            config.MMR_LAMBDA * scored[id(c)][0]
            - (1 - config.MMR_LAMBDA) * redundancy
            + config.COVERAGE_WEIGHT * new
        )

    def pick_best(types: frozenset[ResourceType] | None = None) -> bool:
        pool = [
            c
            for c in candidates
            if id(c) not in picked
            and per_domain[c.domain] < config.MAX_PER_DOMAIN
            and (types is None or fits(c, types))
        ]
        if not pool:
            return False
        # max() keeps the first of equal gains, i.e. the better rerank rank
        best = max(pool, key=gain)
        chosen.append(best)
        picked.add(id(best))
        per_domain[best.domain] += 1
        covered.update(_objectives(best))
        return True

    # a. the diversity minimums, while there's room
    for types, minimum in config.DIVERSITY_MINIMUMS:
        while sum(fits(c, types) for c in chosen) < minimum:
            if len(chosen) >= config.SELECT_MAX or not pick_best(types):
                break
    # b. fill up with the best of the rest
    while len(chosen) < config.SELECT_MAX and pick_best():
        pass

    # Rank by score, not pick order: a constraint pick isn't necessarily the best resource.
    ranked = sorted(chosen, key=lambda c: scored[id(c)][0], reverse=True)
    selected = [
        SelectedResource(
            candidate=c,
            rank=i,
            final_score=round(scored[id(c)][0], 4),
            score_parts={k: round(v, 4) for k, v in scored[id(c)][1].items()},
        )
        for i, c in enumerate(ranked, 1)
    ]

    unselected = []
    for c in candidates:
        if id(c) in picked:
            continue
        s = scored[id(c)][0]
        if per_domain[c.domain] >= config.MAX_PER_DOMAIN:
            why = f"score {s:.3f}; already {config.MAX_PER_DOMAIN} from {c.domain}"
        else:
            why = f"score {s:.3f}; set full at {config.SELECT_MAX}"
        unselected.append((c, why))

    return Selection(selected=selected, unselected=unselected, gaps=find_gaps(input, chosen))
