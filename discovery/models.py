"""Data passed between pipeline stages.

One discovery run handles one (exam domain, level) pair:

    DiscoveryInput → [SearchQuery] → [Candidate] → vetting/rerank/judge fill in each
    Candidate (or reject it) → [SelectedResource] → written to the DB, logged in RunLog

The tutor's DB is organised as certifications → exam_domains → documents → document_chunks,
so the "subtopic" of the design doc is an exam domain, and the shared-library key is
(exam_domain_id, level).

Judgement is also sent to the LLM as a structured-output schema. Structured outputs do not
support numeric min/max (the SDK strips them and validates afterwards, which wastes the call
on a bad value), so 1–5 scores are Literal enums, which the API enforces while generating.
"""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


class Level(StrEnum):
    """Same values as learner_profiles.experience_level and document_chunks.metadata.level."""

    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class Volatility(StrEnum):
    """How fast the topic's content goes stale; sets the freshness cutoff in vetting."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ResourceType(StrEnum):
    TEXT = "text"  # articles, tutorials, blog posts
    DOCS = "docs"  # vendor reference documentation
    INTERACTIVE = "interactive"  # hands-on labs, sandboxes, practice exercises
    VIDEO = "video"


class Source(StrEnum):
    """Which retriever produced a candidate."""

    WEB_SEARCH = "web_search"
    OFFICIAL_DOCS = "official_docs"


class QueryIntent(StrEnum):
    HOW_TO = "how_to"
    EXPLAINED = "explained"
    CHEATSHEET = "cheatsheet"
    COMMON_MISTAKES = "common_mistakes"
    WALKTHROUGH = "walkthrough"
    OFFICIAL_DOCS = "official_docs"
    GAP_FILL = "gap_fill"  # written by the gap-fill loop for an unmet selection constraint


class Stage(StrEnum):
    CHEAP_VETTING = "cheap_vetting"
    RERANK = "rerank"
    FETCH = "fetch"  # expensive vetting: HTTP GET, robots.txt, extraction, near-dup
    JUDGE = "judge"
    SELECT = "select"


class RejectionReason(StrEnum):
    DUPLICATE_URL = "duplicate_url"
    DENYLISTED_DOMAIN = "denylisted_domain"
    OUT_OF_SCOPE = "out_of_scope"  # a source we can't use yet (config.OUT_OF_SCOPE_DOMAINS)
    STALE = "stale"
    BELOW_RERANK_CUTOFF = "below_rerank_cutoff"
    HTTP_ERROR = "http_error"
    ROBOTS_DISALLOWED = "robots_disallowed"
    LOGIN_WALL = "login_wall"
    PAYWALL = "paywall"
    UNSUPPORTED_TYPE = "unsupported_type"  # not HTML (PDF, image, ...); extraction is HTML only
    TOO_SHORT = "too_short"
    WRONG_LANGUAGE = "wrong_language"
    NEAR_DUPLICATE = "near_duplicate"  # of another candidate or of a resource already stored
    LOW_RELEVANCE = "low_relevance"
    # No judgement: API error after retries, refusal, or the run's judge token budget ran out
    JUDGE_FAILED = "judge_failed"
    WRONG_LEVEL = "wrong_level"
    NOT_SELECTED = "not_selected"  # passed every check but lost out in selection


class RunStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    LIBRARY_HIT = "library_hit"  # enough fresh resources already stored; no search
    UNDER_RESOURCED = "under_resourced"  # constraints still unmet after gap-fill rounds
    FAILED = "failed"


Score = Literal[1, 2, 3, 4, 5]
LevelFit = Literal["too_easy", "ok", "too_hard"]


class DiscoveryInput(BaseModel):
    """What to find resources for. Built from the DB rows of an exam domain and a learner."""

    model_config = ConfigDict(frozen=True)

    certification_id: int
    certification_slug: str  # e.g. "aws-saa-c03"; its prefix picks the official-docs domains
    certification_name: str
    exam_domain_id: int
    exam_domain_name: str  # e.g. "Design secure access to AWS resources"; the search topic
    learning_objectives: list[str] = []
    level: Level
    goal: str | None = None
    preferred_types: list[ResourceType] = []
    topic_volatility: Volatility = Volatility.MEDIUM
    user_id: int | None = None  # who triggered the run; None for backfills

    @property
    def library_key(self) -> tuple[int, Level]:
        """Key of the shared library (subtopic_resources) that other learners reuse."""
        return (self.exam_domain_id, self.level)


class SearchQuery(BaseModel):
    text: str
    intent: QueryIntent


class Judgement(BaseModel):
    """LLM judge output for one candidate, based on an excerpt of its extracted text."""

    relevance: Score = Field(description="How well it teaches the exam domain: 1 = off-topic")
    level_fit: LevelFit
    quality: Score = Field(description="Accuracy, clarity and depth: 1 = poor")
    resource_type: ResourceType
    # Required, not defaulted: the schema then makes the model answer it every time.
    has_exercises: bool = Field(
        description="The page itself has practice the learner does: exercises, challenges, "
        "quizzes, a guided lab"
    )
    covers_objectives: list[str] = Field(
        description="Learning objectives it covers, copied verbatim from the given list"
    )
    reason: str = Field(description="One or two sentences explaining the scores")


class Rejection(BaseModel):
    stage: Stage
    reason: RejectionReason
    detail: str = ""  # e.g. "HTTP 404", "212 words", "Jaccard 0.91 with <url>"


class Candidate(BaseModel):
    """A search result. Later stages fill in their fields, or reject it with a reason."""

    # From the retriever
    url: str
    title: str
    snippet: str = ""
    source: Source
    query: SearchQuery  # the query that found it
    resource_type: ResourceType | None = None  # retriever's guess; the judge has the final say
    published_at: datetime | None = None
    raw_meta: dict[str, Any] = {}

    # Vetting
    url_canonical: str | None = None
    # Raw page from expensive vetting, for extraction (3.3). Never serialized or stored.
    html: str | None = Field(default=None, exclude=True, repr=False)
    extracted_text: str | None = None
    word_count: int | None = None
    language: str | None = None
    content_hash: str | None = None
    # Section headings of the main text, in order. The judge sees only an excerpt, so this
    # tells it what comes later (e.g. "Challenge 1 of 4" at the end of a react.dev page).
    outline: list[str] = []

    # Rerank and judge
    rerank_score: float | None = None
    judgement: Judgement | None = None

    rejection: Rejection | None = None

    @property
    def domain(self) -> str:
        host = urlsplit(self.url_canonical or self.url).hostname or ""
        return host.removeprefix("www.")

    @property
    def rejected(self) -> bool:
        return self.rejection is not None

    def reject(self, stage: Stage, reason: RejectionReason, detail: str = "") -> None:
        self.rejection = Rejection(stage=stage, reason=reason, detail=detail)


class SelectedResource(BaseModel):
    """A candidate that made the final set, with the score breakdown that put it there."""

    candidate: Candidate
    rank: int  # 1 = best
    final_score: float
    score_parts: dict[str, float] = {}  # weighted rerank, relevance, quality, authority, penalty


class RunLog(BaseModel):
    """One discovery run; stored in discovery_runs for debugging and evals."""

    id: UUID = Field(default_factory=uuid4)
    input: DiscoveryInput
    status: RunStatus = RunStatus.RUNNING
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None

    queries: list[SearchQuery] = []
    gap_fill_rounds: int = 0
    stage_counts: dict[str, int] = {}  # e.g. {"retrieved": 52, "after_rerank": 15, ...}
    rejections: dict[str, Rejection] = {}  # keyed by URL
    selected_urls: list[str] = []
    unmet_constraints: list[str] = []

    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    search_calls: int = 0
    rerank_calls: int = 0
    # Which reranker ran: "cohere", "local" or "none" (fallbacks, see rerank.py). Not stored in
    # discovery_runs yet.
    rerank_backend: str | None = None
    cost_usd: float = 0.0
    error: str | None = None

    @property
    def latency_s(self) -> float | None:
        if self.finished_at is None:
            return None
        return (self.finished_at - self.started_at).total_seconds()

    def record_rejections(self, candidates: list[Candidate]) -> None:
        """Log rejected candidates by URL. A URL still in play is never logged as rejected:
        a gap-fill round can pick up a page an earlier round cut at rerank. A duplicate_url
        rejection never masks the reason of the copy it duplicates either (stage_counts
        still counts both)."""
        kept = {c.url for c in candidates if c.rejection is None}
        for c in candidates:
            if c.rejection is None or c.url in kept:
                continue
            if c.rejection.reason == RejectionReason.DUPLICATE_URL and c.url in self.rejections:
                continue
            self.rejections[c.url] = c.rejection

    def finish(self, status: RunStatus, error: str | None = None) -> None:
        self.status = status
        self.error = error
        self.finished_at = datetime.now(UTC)
