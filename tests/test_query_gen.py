from types import SimpleNamespace

import pytest

from discovery import config, query_gen
from discovery.models import DiscoveryInput, Level, QueryIntent, ResourceType, SearchQuery
from discovery.select import Gap

INPUT = DiscoveryInput(
    certification_id=1,
    certification_slug="aws-saa-c03",
    certification_name="AWS Certified Solutions Architect – Associate",
    exam_domain_id=10,
    exam_domain_name="Design secure access to AWS resources",
    learning_objectives=["IAM policies and roles", "Cross-account access"],
    level=Level.BEGINNER,
    preferred_types=[ResourceType.INTERACTIVE],
)


def plan(*queries: tuple[str, str], docs: str = "IAM roles user guide") -> query_gen._QueryPlan:
    return query_gen._QueryPlan(
        queries=[query_gen._TopicQuery(text=t, intent=i) for t, i in queries],
        official_docs_query=docs,
    )


THREE = (
    ("IAM policy evaluation logic", "explained"),
    ("create IAM role cross account", "how_to"),
    ("IAM role vs resource policy", "common_mistakes"),
)


class FakeMessages:
    def __init__(self, parsed, stop_reason="end_turn"):
        self.parsed = parsed
        self.stop_reason = stop_reason
        self.kwargs = None
        self.calls = 0

    async def parse(self, **kwargs):
        self.kwargs = kwargs
        self.calls += 1
        return SimpleNamespace(
            parsed_output=self.parsed,
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=400, output_tokens=120),
        )


@pytest.fixture(autouse=True)
def tmp_cache(monkeypatch, tmp_path):
    """Keep tests off the real query-plan cache in .cache/query_gen."""
    monkeypatch.setattr(config, "QUERY_CACHE_DIR", tmp_path / "query_gen")


@pytest.fixture
def fake(monkeypatch):
    def install(parsed, stop_reason="end_turn"):
        messages = FakeMessages(parsed, stop_reason)
        monkeypatch.setattr(query_gen, "_get_client", lambda: SimpleNamespace(messages=messages))
        return messages

    return install


async def test_level_modifier_and_docs_query(fake):
    messages = fake(plan(*THREE))
    res = await query_gen.generate_queries(INPUT)

    assert [q.intent for q in res.queries] == [
        QueryIntent.EXPLAINED,
        QueryIntent.HOW_TO,
        QueryIntent.COMMON_MISTAKES,
        QueryIntent.OFFICIAL_DOCS,
    ]
    assert all(q.text.endswith(" for beginners") for q in res.queries[:-1])
    assert res.queries[-1].text == "IAM roles user guide"
    assert (res.input_tokens, res.output_tokens) == (400, 120)
    assert messages.kwargs["model"] == config.QUERY_GEN_MODEL


async def test_dedup_and_clamp_to_max(fake):
    many = [*THREE, ("iam  policy evaluation LOGIC", "explained")]
    many += [(f"topic {i}", "walkthrough") for i in range(5)]
    fake(plan(*many))
    res = await query_gen.generate_queries(INPUT)

    topic = res.queries[:-1]
    assert len(topic) == config.QUERIES_MAX
    assert len({q.text.lower() for q in topic}) == len(topic)


async def test_too_few_queries_raises(fake):
    fake(plan(THREE[0], THREE[0], THREE[1]))
    with pytest.raises(query_gen.QueryGenError, match="2 distinct"):
        await query_gen.generate_queries(INPUT)


async def test_refusal_raises(fake):
    fake(None, stop_reason="refusal")
    with pytest.raises(query_gen.QueryGenError, match="refusal"):
        await query_gen.generate_queries(INPUT)


def test_user_prompt_lists_objectives_and_prefs():
    prompt = query_gen.build_user_prompt(INPUT)
    assert "- IAM policies and roles" in prompt
    assert "- Cross-account access" in prompt
    assert "Preferred resource types: interactive" in prompt


async def test_cached_plan_is_reused_with_zero_tokens(fake):
    messages = fake(plan(*THREE))
    first = await query_gen.generate_queries(INPUT)
    second = await query_gen.generate_queries(INPUT)

    assert messages.calls == 1
    assert second.queries == first.queries
    assert (second.input_tokens, second.output_tokens) == (0, 0)


async def test_cache_key_includes_prompt(fake):
    messages = fake(plan(*THREE))
    await query_gen.generate_queries(INPUT)
    await query_gen.generate_queries(INPUT.model_copy(update={"exam_domain_name": "Other"}))
    assert messages.calls == 2


async def test_cache_off_always_calls(fake):
    messages = fake(plan(*THREE))
    for _ in range(2):
        await query_gen.generate_queries(INPUT, use_cache=False)
    assert messages.calls == 2


async def test_unusable_plan_is_not_cached(fake):
    messages = fake(plan(THREE[0], THREE[0], THREE[1]))
    with pytest.raises(query_gen.QueryGenError):
        await query_gen.generate_queries(INPUT)
    messages.parsed = plan(*THREE)
    res = await query_gen.generate_queries(INPUT)
    assert len(res.queries) == 4 and messages.calls == 2


# --- Gap-fill queries (Phase 5.3) -----------------------------------------------------------

GAPS = [
    Gap("type", 1, types=frozenset({ResourceType.INTERACTIVE})),
    Gap("objective", 1, objectives=("Cross-account access",)),
]
TRIED = [
    SearchQuery(text="IAM policy evaluation logic for beginners", intent=QueryIntent.EXPLAINED),
    SearchQuery(text="IAM roles user guide", intent=QueryIntent.OFFICIAL_DOCS),
]


def gap_plan(*texts):
    return query_gen._GapPlan(queries=list(texts))


async def test_gap_queries_get_level_modifier_and_gap_fill_intent(fake):
    messages = fake(gap_plan("IAM policy hands-on lab", "  cross account   role exercise "))
    res = await query_gen.generate_gap_queries(INPUT, GAPS, TRIED)
    assert [q.text for q in res.queries] == [
        "IAM policy hands-on lab for beginners",
        "cross account role exercise for beginners",
    ]
    assert {q.intent for q in res.queries} == {QueryIntent.GAP_FILL}
    assert messages.kwargs["system"] == query_gen.GAP_SYSTEM_PROMPT


async def test_gap_queries_drop_repeats_and_clamp(fake):
    fake(gap_plan("IAM policy evaluation LOGIC", "a", "A", "b", "c", "d"))
    res = await query_gen.generate_gap_queries(INPUT, GAPS, TRIED)
    assert [q.text for q in res.queries] == [
        "a for beginners",
        "b for beginners",
        "c for beginners",
    ][: config.GAP_FILL_QUERIES_MAX]


async def test_gap_queries_all_repeats_raise(fake):
    fake(gap_plan("IAM policy evaluation logic", " "))
    with pytest.raises(query_gen.QueryGenError, match="no new gap-fill queries"):
        await query_gen.generate_gap_queries(INPUT, GAPS, TRIED)


def test_gap_prompt_says_what_is_missing_and_what_was_tried():
    prompt = query_gen.build_gap_prompt(INPUT, GAPS, TRIED)
    assert "- a hands-on lab, sandbox or playground, or a tutorial with practice" in prompt
    assert "- resources that teach: Cross-account access" in prompt
    assert "- IAM roles user guide" in prompt
    assert "Exam domain: Design secure access to AWS resources" in prompt


async def test_gap_plan_cache_is_separate_from_the_query_plan(fake):
    messages = fake(gap_plan("IAM lab"))
    await query_gen.generate_gap_queries(INPUT, GAPS, TRIED)
    again = await query_gen.generate_gap_queries(INPUT, GAPS, TRIED)
    assert messages.calls == 1 and again.input_tokens == 0
    await query_gen.generate_gap_queries(INPUT, GAPS[:1], TRIED)  # other gaps → new call
    assert messages.calls == 2
