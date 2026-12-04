"""Query translation (pipeline step 1): turn one exam domain into web search queries.

The LLM writes 3-5 topic queries, each tagged with a search intent, plus one query for the
official docs. Code then does the parts that must be reliable rather than left to the model:

- Dedup and clamp to QUERIES_MIN..QUERIES_MAX (structured outputs can't enforce list length).
- Add the level modifier ("for beginners", ...) to every topic query, so the level is
  always present and worded the same way. The LLM is told to leave level words out.
- Tag the docs query OFFICIAL_DOCS and leave it without a level modifier: vendor docs aren't
  written per level, and the official-docs retriever restricts it to the vendor's domains.

Intents the LLM may pick exclude OFFICIAL_DOCS (its own field) and GAP_FILL (gap-fill loop).

Gap-fill (Phase 5.3), `generate_gap_queries`: when selection leaves constraints unmet, the
LLM gets the gaps ("a hands-on lab, sandbox, playground or practice exercise") and the
queries already run, and writes 1–GAP_FILL_QUERIES_MAX new GAP_FILL queries aimed at them.
Code again adds the level modifier and drops any query already run.

The LLM's plan is cached on disk (QUERY_CACHE_DIR) for QUERY_CACHE_TTL_S. Without it Haiku
writes different queries on every run, so the search cache keys never match and reruns pay
for every search again. A cache hit reports 0 tokens. Only usable plans are cached.

Calls take a process-wide llm_slots slot (8.2). The SDK retries 429/5xx/connection errors
QUERY_GEN_MAX_RETRIES times; an API error left after that is a QueryGenError, so the run
fails cleanly (status failed) instead of crashing.
"""

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from discovery import config
from discovery.cache import ResponseCache
from discovery.limits import llm_slots
from discovery.models import DiscoveryInput, Level, QueryIntent, SearchQuery

if TYPE_CHECKING:
    from discovery.select import Gap

load_dotenv()

LEVEL_MODIFIERS: dict[Level, str] = {
    Level.BEGINNER: "for beginners",
    Level.INTERMEDIATE: "tutorial",
    Level.ADVANCED: "advanced deep dive",
}

TopicIntent = Literal["how_to", "explained", "cheatsheet", "common_mistakes", "walkthrough"]


class _TopicQuery(BaseModel):
    text: str = Field(description="Search engine query, 3–10 words, no level words")
    intent: TopicIntent


class _QueryPlan(BaseModel):
    """Structured-output schema the LLM fills in."""

    queries: list[_TopicQuery] = Field(
        description=f"{config.QUERIES_MIN}–{config.QUERIES_MAX} queries, each a different intent"
    )
    official_docs_query: str = Field(
        description="Query for the vendor's own documentation; no site: operator"
    )


SYSTEM_PROMPT = f"""\
You write web search queries that find free learning resources for certification exam prep.

Given a certification, an exam domain and its learning objectives, write \
{config.QUERIES_MIN}–{config.QUERIES_MAX} search queries, each with a different intent:
- how_to: step-by-step instructions for a task in the domain
- explained: conceptual explanations of how something works and why
- cheatsheet: condensed summaries, comparison tables, quick references
- common_mistakes: pitfalls, misconceptions, frequently confused services or settings
- walkthrough: hands-on labs, workshops, demos that build something end to end

Also write one official_docs_query that would find the vendor's own documentation page.

Rules:
- Write queries the way a person types them into a search engine: 3–10 words, \
key service and concept names, no full sentences, no quotes or operators (site:, OR, -).
- Cover the learning objectives between the queries rather than repeating one aspect.
- Do not add level words (beginner, advanced, intro, ...); they are added afterwards.
- Do not ask for exam dumps, real exam questions or braindumps.
"""


class QueryGenError(RuntimeError):
    """The LLM returned no usable query plan (refusal, truncation, too few queries)."""


@dataclass
class QueryGenResult:
    queries: list[SearchQuery]  # topic queries first, official-docs query last
    input_tokens: int
    output_tokens: int


_client: anthropic.AsyncAnthropic | None = None


def _get_client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY"),
            max_retries=config.QUERY_GEN_MAX_RETRIES,
            timeout=config.QUERY_GEN_TIMEOUT_S,
        )
    return _client


def build_user_prompt(input: DiscoveryInput) -> str:
    lines = [
        f"Certification: {input.certification_name}",
        f"Exam domain: {input.exam_domain_name}",
    ]
    if input.learning_objectives:
        lines.append("Learning objectives:")
        lines += [f"- {o}" for o in input.learning_objectives]
    if input.goal:
        lines.append(f"Learner's goal: {input.goal}")
    if input.preferred_types:
        types = ", ".join(t.value for t in input.preferred_types)
        lines.append(f"Preferred resource types: {types}")
    return "\n".join(lines)


def _finalize(plan: _QueryPlan, level: Level) -> list[SearchQuery]:
    """Dedup, clamp, add the level modifier and append the official-docs query."""
    seen: set[str] = set()
    topic: list[SearchQuery] = []
    for q in plan.queries:
        text = " ".join(q.text.split())
        key = text.lower()
        if not text or key in seen:
            continue
        seen.add(key)
        topic.append(SearchQuery(text=f"{text} {LEVEL_MODIFIERS[level]}", intent=q.intent))

    if len(topic) < config.QUERIES_MIN:
        raise QueryGenError(f"{len(topic)} distinct queries, need {config.QUERIES_MIN}")
    topic = topic[: config.QUERIES_MAX]

    docs_text = " ".join(plan.official_docs_query.split())
    if not docs_text:
        raise QueryGenError("empty official_docs_query")
    return [*topic, SearchQuery(text=docs_text, intent=QueryIntent.OFFICIAL_DOCS)]


_MAX_TOKENS = 1024


async def _plan[Plan: BaseModel](
    name: str,
    system: str,
    user_prompt: str,
    schema: type[Plan],
    finalize: Callable[[Plan], list[SearchQuery]],
    use_cache: bool,
) -> QueryGenResult:
    """One structured-output call, cached on disk. `finalize` turns the plan into queries
    and raises QueryGenError for an unusable one, which then isn't cached."""
    cache = (
        ResponseCache(config.QUERY_CACHE_DIR, config.QUERY_CACHE_TTL_S)
        if use_cache and config.QUERY_CACHE_TTL_S
        else None
    )
    # Everything that changes the plan; the level isn't here because `finalize` applies it.
    schema_json = schema.model_json_schema()
    key = [name, config.QUERY_GEN_MODEL, _MAX_TOKENS, system, user_prompt, schema_json]
    if cache and (hit := cache.get(key)) is not None:
        plan = schema.model_validate(hit)
        return QueryGenResult(queries=finalize(plan), input_tokens=0, output_tokens=0)

    try:
        async with llm_slots:
            response = await _get_client().messages.parse(
                model=config.QUERY_GEN_MODEL,
                max_tokens=_MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": user_prompt}],
                output_format=schema,
            )
    except anthropic.APIError as e:  # the SDK's retries are used up
        raise QueryGenError(f"{type(e).__name__}: {e}") from e
    if response.stop_reason != "end_turn" or response.parsed_output is None:
        raise QueryGenError(f"no query plan (stop_reason={response.stop_reason})")

    queries = finalize(response.parsed_output)  # raises before caching
    if cache:
        cache.put(key, response.parsed_output.model_dump(mode="json"))
    return QueryGenResult(
        queries=queries,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
    )


async def generate_queries(input: DiscoveryInput, *, use_cache: bool = True) -> QueryGenResult:
    """Return the search queries for one (exam domain, level), plus LLM token usage."""
    return await _plan(
        "query_gen",
        SYSTEM_PROMPT,
        build_user_prompt(input),
        _QueryPlan,
        lambda plan: _finalize(plan, input.level),
        use_cache,
    )


def template_queries(input: DiscoveryInput) -> QueryGenResult:
    """The no-query-translation ablation (Phase 7.4): search for the exam domain's own name,
    the way a naive system would, with no LLM. One topic query (certification + domain +
    level modifier) and the domain name for the official-docs search."""
    topic = " ".join(f"{input.certification_name} {input.exam_domain_name}".split())
    return QueryGenResult(
        queries=[
            SearchQuery(
                text=f"{topic} {LEVEL_MODIFIERS[input.level]}", intent=QueryIntent.EXPLAINED
            ),
            SearchQuery(text=input.exam_domain_name, intent=QueryIntent.OFFICIAL_DOCS),
        ],
        input_tokens=0,
        output_tokens=0,
    )


# --- Gap-fill queries (Phase 5.3) -------------------------------------------------------------


class _GapPlan(BaseModel):
    """Structured-output schema for a gap-fill round."""

    queries: list[str] = Field(
        description=f"1–{config.GAP_FILL_QUERIES_MAX} search engine queries, 3–10 words each, "
        "no level words, none repeating a query already run"
    )


GAP_SYSTEM_PROMPT = """\
You write web search queries that find free learning resources for certification exam prep.

An earlier search found resources for this exam domain, but the set is missing something. \
Write search queries aimed only at what is missing, as specifically as you can: name the \
kind of resource (lab, sandbox, exercise, playground, tutorial, ...) and the concepts.

Rules:
- Write queries the way a person types them into a search engine: 3–10 words, \
key service and concept names, no full sentences, no quotes or operators (site:, OR, -).
- Do not repeat or lightly reword a query that was already run; try different words or \
angles, since those queries didn't find what is missing.
- Do not add level words (beginner, advanced, intro, ...); they are added afterwards.
- Do not ask for exam dumps, real exam questions or braindumps.
"""


def build_gap_prompt(input: DiscoveryInput, gaps: list["Gap"], tried: list[SearchQuery]) -> str:
    lines = [build_user_prompt(input), "", "Missing from the set:"]
    lines += [f"- {g.wanted}" for g in gaps]
    lines += ["", "Queries already run:"]
    lines += [f"- {q.text}" for q in tried]
    return "\n".join(lines)


def _finalize_gap(plan: _GapPlan, level: Level, tried: list[SearchQuery]) -> list[SearchQuery]:
    """Add the level modifier, drop repeats of each other and of queries already run, clamp."""
    seen = {" ".join(q.text.lower().split()) for q in tried}
    out: list[SearchQuery] = []
    for raw in plan.queries:
        core = " ".join(raw.split())
        if not core:
            continue
        text = f"{core} {LEVEL_MODIFIERS[level]}"
        if text.lower() in seen:
            continue
        seen.add(text.lower())
        out.append(SearchQuery(text=text, intent=QueryIntent.GAP_FILL))
    if not out:
        raise QueryGenError("no new gap-fill queries")
    return out[: config.GAP_FILL_QUERIES_MAX]


async def generate_gap_queries(
    input: DiscoveryInput,
    gaps: list["Gap"],
    tried: list[SearchQuery],
    *,
    use_cache: bool = True,
) -> QueryGenResult:
    """New GAP_FILL queries aimed at `gaps`, none of them in `tried` (the queries run so far)."""
    return await _plan(
        "gap_fill",
        GAP_SYSTEM_PROMPT,
        build_gap_prompt(input, gaps, tried),
        _GapPlan,
        lambda plan: _finalize_gap(plan, input.level, tried),
        use_cache,
    )
