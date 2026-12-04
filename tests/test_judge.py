import asyncio
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from discovery import config, judge
from discovery.cost import llm_cost_usd
from discovery.models import (
    Candidate,
    DiscoveryInput,
    Judgement,
    Level,
    QueryIntent,
    RejectionReason,
    ResourceType,
    SearchQuery,
    Source,
    Stage,
)

INPUT = DiscoveryInput(
    certification_id=1,
    certification_slug="aws-saa-c03",
    certification_name="AWS Certified Solutions Architect – Associate",
    exam_domain_id=2,
    exam_domain_name="Design secure access to AWS resources",
    learning_objectives=["Apply IAM policies", "Use SCPs in AWS Organizations"],
    level=Level.BEGINNER,
)
Q = SearchQuery(text="q", intent=QueryIntent.EXPLAINED)


def cand(i, words=400):
    return Candidate(
        url=f"https://x.com/{i}",
        title=f"Page {i}",
        source=Source.WEB_SEARCH,
        query=Q,
        resource_type=ResourceType.TEXT,
        extracted_text=" ".join(["word"] * words),
        word_count=words,
    )


def judgement(relevance=4, **kw):
    fields = dict(
        relevance=relevance,
        level_fit="ok",
        quality=4,
        resource_type=ResourceType.TEXT,
        has_exercises=False,
        covers_objectives=["Apply IAM policies"],
        reason="Explains policy evaluation with examples.",
    )
    return Judgement(**(fields | kw))


def response(parsed, stop_reason="end_turn", model=config.JUDGE_MODEL, cache_read=0):
    return SimpleNamespace(
        model=model,
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category="cyber") if stop_reason == "refusal" else None,
        parsed_output=parsed,
        usage=SimpleNamespace(
            input_tokens=1000,
            output_tokens=200,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=cache_read,
        ),
    )


class FakeClient:
    """Answers per URL from `replies`: a response, an exception, or a default good one."""

    def __init__(self, replies=None, delay=0.0):
        self.replies = replies or {}
        self.delay = delay
        self.requests = []
        self.active = self.max_active = 0
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self.parse))

    async def parse(self, **kw):
        self.requests.append(kw)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(self.delay)
            url = kw["messages"][0]["content"].split("\n")[0].removeprefix("URL: ")
            reply = self.replies.get(url, response(judgement()))
            if isinstance(reply, Exception):
                raise reply
            return reply
        finally:
            self.active -= 1


@pytest.fixture
def client(monkeypatch):
    c = FakeClient()
    monkeypatch.setattr(judge, "_get_client", lambda: c)
    return c


def test_excerpt_cuts_to_word_limit():
    assert judge.excerpt("a b c", max_words=5) == "a b c"
    assert judge.excerpt("a b c d", max_words=2) == "a b [...]"


def test_match_objectives_keeps_only_given_ones_in_our_spelling():
    objectives = ["Apply IAM policies", "Use SCPs"]
    claimed = ["apply iam policies ", "Something invented", "Apply IAM policies"]
    assert judge.match_objectives(claimed, objectives) == ["Apply IAM policies"]
    assert judge.match_objectives(["x"], []) == []


def test_context_lists_objectives_or_says_none():
    assert "- Use SCPs in AWS Organizations" in judge.build_context(INPUT)
    no_obj = INPUT.model_copy(update={"learning_objectives": []})
    assert "Learning objectives: none given" in judge.build_context(no_obj)


def test_page_text_is_fenced_as_data():
    prompt = judge.build_candidate_prompt(cand(0, words=5))
    assert prompt.startswith("URL: https://x.com/0\n")
    assert prompt.endswith("<page>\nword word word word word\n</page>")


async def test_request_caches_shared_prefix_and_sets_effort(client):
    await judge.judge_all(INPUT, [cand(0)])
    req = client.requests[0]
    assert req["model"] == config.JUDGE_MODEL
    assert req["output_format"] is Judgement
    assert req["output_config"] == {"effort": config.JUDGE_EFFORT}
    assert req["fallbacks"] == "default"
    assert "cache_control" not in req["system"][0]
    assert req["system"][1]["cache_control"] == {"type": "ephemeral"}
    assert req["system"][1]["text"] == judge.build_context(INPUT)


async def test_model_without_effort_support_gets_no_effort(client):
    await judge.judge_all(INPUT, [cand(0)], model="claude-haiku-4-5")
    req = client.requests[0]
    assert req["model"] == "claude-haiku-4-5"
    assert "output_config" not in req
    assert req["fallbacks"] == "default"


def test_dated_model_id_is_priced_as_its_alias():
    assert llm_cost_usd("claude-haiku-4-5-20251001", 1_000_000, 0) == pytest.approx(1.00)


async def test_judge_all_applies_judgements_and_rejects_low_relevance(client):
    cs = [cand(0), cand(1)]
    client.replies["https://x.com/1"] = response(judgement(relevance=2, reason="Off-topic."))
    client.replies["https://x.com/0"] = response(
        judgement(
            resource_type=ResourceType.INTERACTIVE,
            covers_objectives=["apply iam policies", "made up"],
        )
    )

    res = await judge.judge_all(INPUT, cs)

    assert res.passed == [cs[0]]
    assert cs[0].judgement.covers_objectives == ["Apply IAM policies"]
    assert cs[0].resource_type == ResourceType.INTERACTIVE
    assert cs[0].raw_meta["guessed_type"] == "text"
    r = cs[1].rejection
    assert (r.stage, r.reason) == (Stage.JUDGE, RejectionReason.LOW_RELEVANCE)
    assert r.detail == "relevance 2: Off-topic."
    assert cs[1].judgement is not None  # kept for debugging and judge calibration


async def test_usage_and_cost_add_up_including_cache_reads(client):
    client.replies["https://x.com/1"] = response(judgement(), cache_read=800)
    res = await judge.judge_all(INPUT, [cand(0), cand(1)])
    u = res.usage
    assert u.calls == 2
    assert (u.input_tokens, u.output_tokens, u.cache_read_tokens) == (2800, 400, 800)
    expected = llm_cost_usd(config.JUDGE_MODEL, 1000, 200) + llm_cost_usd(
        config.JUDGE_MODEL, 1000, 200, cache_read_tokens=800
    )
    assert u.cost_usd == pytest.approx(expected)


async def test_refusal_and_api_error_reject_only_that_candidate(client):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    client.replies["https://x.com/1"] = response(None, stop_reason="refusal")
    client.replies["https://x.com/2"] = anthropic.APIConnectionError(request=req)
    cs = [cand(0), cand(1), cand(2)]

    res = await judge.judge_all(INPUT, cs)

    assert res.passed == [cs[0]]
    assert cs[1].rejection.reason == RejectionReason.JUDGE_FAILED
    assert cs[1].rejection.detail == "stop_reason=refusal (cyber)"
    assert cs[2].rejection.reason == RejectionReason.JUDGE_FAILED
    assert cs[2].rejection.detail.startswith("APIConnectionError")
    assert res.usage.calls == 2  # the refused call was billed; the failed one never answered


async def test_token_budget_rejects_the_worst_ranked_without_a_call(client):
    cs = [cand(i) for i in range(4)]
    one_call = judge._estimate_tokens(INPUT, cs[0])
    # room for two estimates; each call actually uses 1,200 tokens (< estimate)
    res = await judge.judge_all(INPUT, cs, token_budget=2 * one_call, concurrency=1)

    assert len(client.requests) == 2
    assert res.passed == cs[:2]
    for c in cs[2:]:
        assert c.rejection.reason == RejectionReason.JUDGE_FAILED
        assert c.rejection.detail.startswith("token budget: 2400 of")


async def test_concurrency_is_capped_and_first_call_runs_alone(monkeypatch):
    client = FakeClient(delay=0.01)
    monkeypatch.setattr(judge, "_get_client", lambda: client)
    order = []
    real_parse = client.parse

    async def parse(**kw):
        order.append(client.active)  # calls already running when this one starts
        return await real_parse(**kw)

    client.beta.messages.parse = parse
    await judge.judge_all(INPUT, [cand(i) for i in range(8)], concurrency=3)

    assert order[0] == 0 and order[1] == 0  # the second call waits for the first to finish
    assert client.max_active == 3


async def test_no_candidates_no_calls(client):
    res = await judge.judge_all(INPUT, [])
    assert res.passed == [] and client.requests == []


def test_candidate_prompt_shows_the_outline_before_the_excerpt():
    c = cand(0)
    c.outline = ["Synchronizing with Effects", "Recap", "Challenge 1 of 4: Focus a field on mount"]
    prompt = judge.build_candidate_prompt(c)
    assert "<outline>\n- Synchronizing with Effects\n- Recap\n- Challenge 1 of 4" in prompt
    assert prompt.index("<outline>") < prompt.index("<page>")


def test_outline_is_capped_and_empty_outline_says_so():
    assert judge.outline_text([]) == "(no section headings)"
    text = judge.outline_text([f"h{i}" for i in range(5)], max_headings=3)
    assert text == "- h0\n- h1\n- h2\n[... 2 more]"


def test_has_exercises_is_required_in_the_schema():
    """Required, so structured output makes the judge answer it on every call."""
    assert "has_exercises" in Judgement.model_json_schema()["required"]


async def test_a_call_past_the_deadline_is_judge_failed(monkeypatch):
    """Phase 8.2: SDK retries could keep one call waiting for minutes."""
    client = FakeClient(delay=0.2)
    monkeypatch.setattr(judge, "_get_client", lambda: client)
    monkeypatch.setattr(config, "JUDGE_CALL_DEADLINE_S", 0.01)
    c = cand(0)
    res = await judge.judge_all(INPUT, [c])

    assert res.passed == []
    assert c.rejection.reason == RejectionReason.JUDGE_FAILED
    assert c.rejection.detail == "no answer within 0.01s"


async def test_cost_budget_rejects_without_a_call(client):
    cs = [cand(i) for i in range(3)]
    one_call = judge._estimate_cost(INPUT, cs[0], config.JUDGE_MODEL)
    # room for one estimate (~$0.025); the call actually costs $0.008 (1,000 in / 200 out),
    # which leaves less than another estimate
    res = await judge.judge_all(INPUT, cs, cost_budget=one_call + 0.001, concurrency=1)

    assert len(client.requests) == 1 and res.passed == cs[:1]
    for c in cs[1:]:
        assert c.rejection.reason == RejectionReason.JUDGE_FAILED
        assert c.rejection.detail.startswith("run cost cap: $0.0080 spent of the $")


async def test_no_cost_budget_means_no_cost_limit(client):
    res = await judge.judge_all(INPUT, [cand(i) for i in range(3)], cost_budget=None)
    assert len(res.passed) == 3
