import pytest

from discovery import config
from discovery.models import (
    Candidate,
    DiscoveryInput,
    Judgement,
    Level,
    QueryIntent,
    ResourceType,
    SearchQuery,
    Source,
)
from discovery.select import (
    Gap,
    authority,
    find_gaps,
    minhash_similarity,
    official_domains,
    score,
    select,
)

OBJ = ["Apply IAM policies", "Use SCPs in AWS Organizations", "Configure MFA"]
INPUT = DiscoveryInput(
    certification_id=1,
    certification_slug="aws-saa-c03",
    certification_name="AWS Certified Solutions Architect – Associate",
    exam_domain_id=2,
    exam_domain_name="Design secure access to AWS resources",
    learning_objectives=OBJ,
    level=Level.BEGINNER,
)
NO_OBJ = INPUT.model_copy(update={"learning_objectives": []})
AWS = official_domains(INPUT, [])
Q = SearchQuery(text="q", intent=QueryIntent.EXPLAINED)
T, D, LAB = ResourceType.TEXT, ResourceType.DOCS, ResourceType.INTERACTIVE


def cand(
    name,
    type=T,
    *,
    domain=None,
    rerank=0.5,
    relevance=4,
    quality=4,
    level_fit="ok",
    objectives=(),
    source=Source.WEB_SEARCH,
    has_exercises=False,
):
    """A judged candidate. Each gets its own domain unless one is given."""
    url = f"https://{domain or name + '.com'}/{name}"
    return Candidate(
        url=url,
        url_canonical=url,
        title=name,
        source=source,
        query=Q,
        resource_type=type,
        rerank_score=rerank,
        judgement=Judgement(
            relevance=relevance,
            level_fit=level_fit,
            quality=quality,
            resource_type=type,
            has_exercises=has_exercises,
            covers_objectives=list(objectives),
            reason="r",
        ),
    )


def urls(selection):
    return [s.candidate.title for s in selection.selected]


# --- score ----------------------------------------------------------------------------------


def test_score_formula_and_parts():
    c = cand("a", rerank=0.8, relevance=5, quality=3)  # unknown domain
    final, parts = score(c, AWS)
    assert parts == pytest.approx(
        {
            "rerank": 0.30 * 0.8,
            "relevance": 0.30 * 1.0,
            "quality": 0.20 * 0.5,
            "authority": 0.20 * config.AUTHORITY_PRIOR["unknown"],
            "penalty": 0.0,
        }
    )
    assert final == pytest.approx(sum(parts.values()))


def test_level_misfit_is_a_penalty_not_a_rejection():
    ok = score(cand("a"), AWS)[0]
    hard, parts = score(cand("a", level_fit="too_hard"), AWS)
    assert parts["penalty"] == -config.LEVEL_MISFIT_PENALTY
    assert hard == pytest.approx(ok - config.LEVEL_MISFIT_PENALTY)


def test_no_reranker_scores_rerank_as_zero():
    assert score(cand("a", rerank=None), AWS)[1]["rerank"] == 0.0


def test_unjudged_candidate_cannot_be_scored():
    c = cand("a")
    c.judgement = None
    with pytest.raises(ValueError, match="no judgement"):
        score(c, AWS)


@pytest.mark.parametrize(
    ("domain", "tier"),
    [
        ("docs.aws.amazon.com", "official"),  # the certification vendor's docs
        ("www.freecodecamp.org", "allowlisted"),
        ("blog.example.com", "unknown"),
        ("cloud.google.com", "unknown"),  # another vendor's docs
    ],
)
def test_authority_tiers(domain, tier):
    assert authority(cand("a", domain=domain), AWS) == tier


def test_docs_retriever_domains_count_as_official_for_every_candidate():
    """--docs-domain react.dev: no certification to map, but the docs search only returns
    official pages, so a react.dev page found by web search is official too."""
    no_cert = NO_OBJ.model_copy(update={"certification_slug": ""})
    from_docs = cand("learn", D, domain="react.dev", source=Source.OFFICIAL_DOCS)
    from_web = cand("reference", D, domain="react.dev")
    official = official_domains(no_cert, [from_docs, from_web])
    assert official == {"react.dev"}
    assert authority(from_web, official) == "official"
    sel = select(no_cert, [from_docs, from_web])
    assert [s.score_parts["authority"] for s in sel.selected] == [0.2, 0.2]


# --- select: constraints met ----------------------------------------------------------------


def test_meets_every_constraint_and_ranks_by_score():
    pool = [
        cand("t1", rerank=0.9, objectives=OBJ[:1]),
        cand("t2", rerank=0.8, objectives=OBJ[1:2]),
        cand("d1", D, domain="docs.aws.amazon.com", objectives=OBJ[2:]),
        cand("lab", LAB, rerank=0.2, relevance=3, quality=3),
        cand("t3", rerank=0.7),
        cand("t4", rerank=0.6),
    ]
    sel = select(INPUT, pool)
    assert sel.gaps == []
    assert len(sel.selected) == 6
    assert [s.rank for s in sel.selected] == [1, 2, 3, 4, 5, 6]
    scores = [s.final_score for s in sel.selected]
    assert scores == sorted(scores, reverse=True)
    assert sel.unselected == []


def test_interactive_slot_is_filled_even_when_it_scores_lowest():
    """Constraint picks come first, so eight better articles can't crowd out the only lab."""
    pool = [cand(f"t{i}", rerank=0.9) for i in range(10)]
    pool.append(cand("lab", LAB, rerank=0.0, relevance=3, quality=3))
    sel = select(NO_OBJ, pool)
    assert len(sel.selected) == config.SELECT_MAX
    assert "lab" in urls(sel)
    assert sel.selected[-1].candidate.title == "lab"  # ranked by score, so it's last
    assert sel.gaps == []
    reasons = {c.title: why for c, why in sel.unselected}
    assert len(reasons) == 3 and all("set full at 8" in why for why in reasons.values())


def test_at_most_two_per_domain():
    pool = [cand(f"t{i}", domain="medium.com", rerank=0.9) for i in range(4)]
    pool += [cand("x"), cand("y"), cand("lab", LAB)]
    sel = select(NO_OBJ, pool)
    picked = [s.candidate.domain for s in sel.selected]
    assert picked.count("medium.com") == config.MAX_PER_DOMAIN
    for _c, why in sel.unselected:
        assert why.endswith("already 2 from medium.com")


def test_mmr_prefers_new_material_over_a_better_scored_repeat(monkeypatch):
    """With room for one more, a page covering a new objective beats a slightly better one
    that repeats what's already picked."""
    monkeypatch.setattr(config, "SELECT_MAX", 2)
    first = cand("first", rerank=0.9, objectives=OBJ[:2])
    repeat = cand("repeat", rerank=0.85, objectives=OBJ[:2])
    fresh = cand("fresh", rerank=0.75, objectives=OBJ[2:])
    assert score(repeat, AWS)[0] > score(fresh, AWS)[0]
    sel = select(INPUT, [first, repeat, fresh])
    assert urls(sel) == ["first", "fresh"]
    assert sel.unselected[0][0].title == "repeat"


def test_text_similarity_from_minhash_signatures(monkeypatch):
    """Two pages with near-identical text (MinHash agreement) count as redundant even with no
    objectives to compare."""
    monkeypatch.setattr(config, "SELECT_MAX", 2)
    a, b, c = cand("a", rerank=0.9), cand("b", rerank=0.88), cand("c", rerank=0.8)
    sigs = {
        a.url_canonical: [1] * 128,
        b.url_canonical: [1] * 120 + [2] * 8,
        c.url_canonical: [3] * 128,
    }
    assert minhash_similarity(sigs[a.url_canonical], sigs[b.url_canonical]) == 120 / 128
    sel = select(NO_OBJ, [a, b, c], signatures=sigs)
    assert urls(sel) == ["a", "c"]


def test_score_parts_add_up_to_final_score():
    sel = select(INPUT, [cand("a", level_fit="too_easy"), cand("lab", LAB)])
    for s in sel.selected:
        assert sum(s.score_parts.values()) == pytest.approx(s.final_score, abs=1e-3)


def test_select_does_not_reject_candidates():
    pool = [cand(f"t{i}", domain="same.com") for i in range(3)]
    select(NO_OBJ, pool)
    assert not any(c.rejected for c in pool)


# --- select: constraints unmet / partial ----------------------------------------------------


def test_nothing_to_select():
    sel = select(INPUT, [])
    assert sel.selected == []
    assert [g.kind for g in sel.gaps] == ["type", "type", "count", "objective"]


def test_partial_set_reports_each_gap():
    pool = [cand("t1", objectives=OBJ[:1]), cand("t2"), cand("t3")]
    sel = select(INPUT, pool)
    assert len(sel.selected) == 3
    assert sel.gaps == [
        Gap("type", 1, types=frozenset({LAB})),
        Gap("count", 2),
        Gap("objective", 2, objectives=tuple(OBJ[1:])),
    ]
    assert [str(g) for g in sel.gaps] == [
        "need 1 more interactive",
        "need 2 more resources (minimum 5)",
        "objectives not covered: Use SCPs in AWS Organizations; Configure MFA",
    ]


def test_text_gap_counts_docs_as_text():
    gaps = find_gaps(NO_OBJ, [cand("d", D), cand("lab", LAB)])
    assert str(gaps[0]) == "need 1 more docs or text"
    assert [g.kind for g in gaps] == ["type", "count"]


def test_no_objectives_means_no_objective_gap():
    pool = [cand("t1"), cand("t2"), cand("t3"), cand("t4"), cand("lab", LAB)]
    assert select(NO_OBJ, pool).gaps == []


# --- exercises count as interactive (option c, 2026-11-23) ----------------------------------


def test_tutorial_with_exercises_fills_the_interactive_slot():
    """react.dev's "Synchronizing with Effects" is docs with challenges at the end: it counts
    for both rules, so no interactive gap."""
    pool = [
        cand("d1", D, domain="react.dev", has_exercises=True),
        cand("t1"),
        cand("t2"),
        cand("t3"),
        cand("t4"),
    ]
    sel = select(NO_OBJ, pool)
    assert sel.gaps == []
    assert len(sel.selected) == 5


def test_exercise_page_is_picked_for_the_slot_over_better_plain_articles():
    pool = [cand(f"t{i}", rerank=0.9) for i in range(10)]
    pool.append(cand("practice", rerank=0.1, has_exercises=True))
    sel = select(NO_OBJ, pool)
    assert "practice" in urls(sel)
    assert sel.gaps == []


def test_without_exercises_the_gap_stays():
    pool = [cand(f"t{i}") for i in range(5)]
    assert [str(g) for g in select(NO_OBJ, pool).gaps] == ["need 1 more interactive"]
