"""Pipeline configuration: models, thresholds, scoring weights, selection rules, domain lists.

Values here are starting points; Phase 7 evals and ablations are what should tune them.
"""

from pathlib import Path

from discovery.models import ResourceType, Volatility

# Local cache for API responses (rerank results, Cohere usage counter).
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"

# --- LLM models (Phase 0.3) ---
# Query generation and gap-fill queries: short structured output, high volume, low stakes.
QUERY_GEN_MODEL = "claude-haiku-4-5"
# Relevance / level-fit / quality judging on extracted excerpts: needs judgement. Haiku 4.5
# was tried (eval variant haiku_judge) and passes marketing pages, see
# evals/reports/judge-compare-2026-12-02.md.
JUDGE_MODEL = "claude-opus-5-5"
# Opus 5.5 defaults to "medium" effort; set it explicitly so behaviour is pinned.
JUDGE_EFFORT = "medium"
# Models the API rejects `effort` for (400); the judge leaves it out for them.
NO_EFFORT_MODELS = {"claude-haiku-4-5"}

# Anthropic list prices in USD per million tokens: (input, output). Used for RunLog.cost_usd.
# Cache writes (5-minute TTL) cost 1.25x input; cache reads cost CACHE_READ_PRICE_RATIO x input.
# The judge's refusal fallback can be served by another model, so it is listed too.
LLM_PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-haiku-4-5": (1.00, 5.00),
}
CACHE_WRITE_PRICE_RATIO = 1.25
CACHE_READ_PRICE_RATIO: dict[str, float] = {"claude-opus-5-5": 0.05}  # others: 0.1

# --- Reranker ---
# "cohere" (needs COHERE_API_KEY), "local" (bge-reranker-v2-m3, needs the [local] extra) or
# "none" (keep retrieval order; the --no-rerank ablation). Decided in the Phase 7 ablation.
# With "cohere", a used-up monthly budget or an API error falls back to "local", then "none".
RERANKER = "cohere"
COHERE_RERANK_MODEL = "rerank-v3.5"
LOCAL_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_TOP_N = 15
# Docs are title + snippet, so 512 tokens is plenty; keeps requests small.
RERANK_MAX_TOKENS_PER_DOC = 512
# Cohere recommends at most 1,000 documents per request; we send ~50.
RERANK_MAX_DOCS = 1000

# Cohere trial tier: 10 rerank calls/min, 1,000 API calls/month (shared across endpoints).
COHERE_CALLS_PER_MINUTE = 10
# Stop short of the hard cap so the smoke test and ad-hoc checks still work late in the month.
COHERE_MONTHLY_CALL_BUDGET = 900

# --- Query generation (Phase 2.1) ---
QUERIES_MIN = 3
QUERIES_MAX = 5
# The LLM's query plan is cached like search responses (see SEARCH_CACHE_*): same prompts →
# same queries → search cache hits. 0 turns it off.
QUERY_CACHE_DIR = CACHE_DIR / "query_gen"
QUERY_CACHE_TTL_S = 7 * 24 * 3600

# --- Retrieval (Phase 2) ---
TARGET_CANDIDATES = 50  # across all queries and retrievers, before vetting
RESULTS_PER_QUERY = 10
TAVILY_SEARCH_DEPTH = "basic"  # 1 credit per call; "advanced" costs 2
SEARCH_TIMEOUT_S = 30.0
# Raw search responses are cached on disk so development reruns cost no credits. Cache hits
# are not counted in RunLog.search_calls. 0 turns the cache off.
SEARCH_CACHE_DIR = CACHE_DIR / "search"
SEARCH_CACHE_TTL_S = 7 * 24 * 3600

# --- Cheap vetting (Phase 3.1) ---
# Maximum age by topic volatility; None = no cutoff. Cloud services change yearly, so even
# "medium" topics (most exam domains) get a cutoff. Undated candidates are not rejected.
MAX_AGE_DAYS: dict[Volatility, int | None] = {
    Volatility.HIGH: 2 * 365,
    Volatility.MEDIUM: 4 * 365,
    Volatility.LOW: None,
}
# Query-string parameters dropped when canonicalizing URLs.
TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "gclid",
    "fbclid",
    "ref",
    "ref_src",
    "mc_cid",
    "mc_eid",
}

# --- Expensive vetting (Phase 3.2–3.4) ---
FETCH_TIMEOUT_S = 10.0
FETCH_MAX_REDIRECTS = 5
FETCH_CONCURRENCY = 8
FETCH_PER_HOST = 2  # at most this many requests to one host at a time
# Pages larger than this are cut off; enough for any article, keeps a bad URL from hogging memory.
FETCH_MAX_BYTES = 5_000_000
USER_AGENT = "DiscoveryAgent/0.1 (learning-resource discovery; respects robots.txt)"
ROBOTS_USER_AGENT = "DiscoveryAgent"  # the product token robots.txt rules are matched against
ROBOTS_MAX_BYTES = 500_000  # RFC 9309: parse at least 500 KiB; we ignore the rest
MIN_WORDS = 300  # below this, the page is likely a paywall, login wall or JS shell
ALLOWED_LANGUAGES = {"en"}
LANGUAGE_SAMPLE_CHARS = 5000  # language ID on the start of the extracted text is enough
NEAR_DUP_JACCARD = 0.8
MINHASH_PERMUTATIONS = 128
# datasketch's hash scheme. Stored signatures (resources.minhash) are only comparable with ones
# made the same way, so changing it or MINHASH_PERMUTATIONS means recomputing them.
MINHASH_SCHEME = "affine32"
SHINGLE_SIZE = 5  # words per shingle for MinHash

# --- Judge (Phase 4) ---
JUDGE_EXCERPT_WORDS = 1500  # how much extracted text the judge sees per candidate
# Section headings sent with the excerpt (~10 tokens each); a longer outline is cut.
JUDGE_OUTLINE_MAX_HEADINGS = 60
JUDGE_CONCURRENCY = 5
JUDGE_MIN_RELEVANCE = 3  # judged relevance below this → rejected as low_relevance
# Opus 5.5 always thinks; thinking counts toward max_tokens. A judgement is ~200 tokens of JSON.
JUDGE_MAX_TOKENS = 8000
# The SDK retries 408/409/429/5xx and connection errors with exponential backoff.
JUDGE_MAX_RETRIES = 3
JUDGE_TIMEOUT_S = 120.0
# Input + output tokens one subtopic may spend on judging. 15 candidates at ~2.5k tokens each
# is ~40k; candidates that would go over it are rejected as judge_failed, worst-ranked first.
JUDGE_TOKEN_BUDGET = 80_000
# Output tokens assumed per call when checking the budget before the call (thinking + JSON).
JUDGE_OUTPUT_ESTIMATE = 1000

# --- Scoring (Phase 5.1) ---
# final_score = Σ weight · component − penalties. Every component is normalized to 0–1:
# rerank score as returned, judge 1–5 scores as (s − 1) / 4, authority from AUTHORITY_PRIOR.
SCORE_WEIGHTS = {
    "rerank": 0.30,
    "relevance": 0.30,
    "quality": 0.20,
    "authority": 0.20,
}
LEVEL_MISFIT_PENALTY = 0.15  # judge says too_easy / too_hard for the learner's level
AUTHORITY_PRIOR = {
    "official": 1.0,  # the certification vendor's own docs (OFFICIAL_DOCS_DOMAINS)
    "allowlisted": 0.7,  # known educators (DOMAIN_ALLOWLIST)
    "unknown": 0.3,
}

# --- Selection and gap-fill (Phase 5) ---
SELECT_MIN = 5
SELECT_MAX = 8
MAX_PER_DOMAIN = 2
# Each rule: at least `count` selected resources whose type is in `types`.
# Video is not required while YouTube is out of scope (see DEVELOPMENT_PLAN.md scope change).
DIVERSITY_MINIMUMS: list[tuple[frozenset[ResourceType], int]] = [
    (frozenset({ResourceType.TEXT, ResourceType.DOCS}), 2),
    (frozenset({ResourceType.INTERACTIVE}), 1),
]
MMR_LAMBDA = 0.7  # 1.0 = pure score, 0.0 = pure diversity
# Added to the MMR gain × the share of learning objectives a pick newly covers, so a page that
# teaches an objective nothing else covers wins over a slightly better-scored repeat.
COVERAGE_WEIGHT = 0.10
MAX_GAP_FILL_ROUNDS = 2
# Per gap-fill round: queries the LLM may write (each is one Tavily credit) and how many of
# the new candidates rerank lets through to fetching and judging (~$0.017 of judge each).
GAP_FILL_QUERIES_MAX = 3
GAP_FILL_RERANK_TOP_N = 8

# --- Library lookup (Phase 6.3) ---
LIBRARY_MIN_RESOURCES = SELECT_MIN  # fewer stored than this → run discovery
LIBRARY_MAX_AGE_DAYS = 90  # resources last checked longer ago count as not fresh

# --- Ingest (Phase 6.2) ---
# The tutor repo, whose build_input() and embed_documents() ingest calls, so discovered chunks
# are embedded exactly like the tutor's own. TUTOR_REPO in the environment overrides it.
TUTOR_REPO = Path.home() / "rag-test"
# Chunk size in words. The tutor's seeded chunks are 50–100 words and it sends retrieval_k (6)
# of them to the chat model; web pages run 1–6k words, so ~250 keeps a page at 4–25 chunks
# and 6 chunks at ~2k tokens of prompt. A section shorter than CHUNK_MIN_WORDS joins the next
# one; no chunk goes over CHUNK_MAX_WORDS (gemini-embedding-001 reads up to 2,048 tokens).
CHUNK_TARGET_WORDS = 250
CHUNK_MIN_WORDS = 80
CHUNK_MAX_WORDS = 400
# A page can extract to far more text than any article (FETCH_MAX_BYTES is 5 MB): only the
# first this-many chunks (~15k words) are ingested.
CHUNK_MAX_PER_RESOURCE = 60
DOCUMENT_TITLE_MAX = 255  # documents.title is varchar(255)

# --- Hardening (Phase 8.2) ---
# Retries with exponential backoff and full jitter (discovery/retry.py) for transient errors:
# timeouts, connection errors, HTTP 429 and 5xx. The Anthropic SDK retries its own calls
# (JUDGE_MAX_RETRIES, QUERY_GEN_MAX_RETRIES); these cover Tavily, page fetches and Cohere.
RETRY_BASE_DELAY_S = 1.0
RETRY_MAX_DELAY_S = 20.0
SEARCH_RETRIES = 3  # extra attempts per Tavily query
FETCH_RETRIES = 1  # extra attempts per page: a slow site shouldn't hold up the run
COHERE_RETRIES = 2  # before falling back to the local reranker
# A Retry-After longer than this isn't waited for: the attempt fails like the last one did.
RETRY_AFTER_MAX_S = 30.0
QUERY_GEN_MAX_RETRIES = 3
QUERY_GEN_TIMEOUT_S = 60.0
# One judge call, SDK retries included. JUDGE_TIMEOUT_S × (1 + JUDGE_MAX_RETRIES) let a call
# wait 8+ minutes (two eval cases took 9 and 17 min); past this the page is judge_failed.
JUDGE_CALL_DEADLINE_S = 180.0

# Process-wide rate limits, shared by every run in the process (the 8.1 worker runs several at
# once; per-run limits like JUDGE_CONCURRENCY would multiply). Tavily's dev keys allow 100
# requests/min; Anthropic's limits depend on the org tier, and the SDK backs off on 429.
SEARCH_CALLS_PER_MINUTE = 60
LLM_MAX_CONCURRENCY = 8  # Anthropic calls in flight at once, query gen and judge together

# LLM spend one run may make (query gen + judge, gap-fill rounds included). Baseline runs cost
# $0.12–0.29 (evals/reports/baseline-2026-12.md). A judge call that would go over the cap is
# rejected as judge_failed without a call, and no gap-fill round starts once the cap is reached.
RUN_COST_CAP_USD = 1.00

# --- Background jobs (Phase 8.1) ---
# discovery_jobs is filled by the enrollment trigger (migrations/20261203000000_...): one job
# per leaf exam domain of the enrolled certification, at the learner's experience_level.
WORKER_CONCURRENCY = 2  # jobs at once; never two of the same certification (see the claim)
WORKER_POLL_S = 10.0
JOB_MAX_ATTEMPTS = 3  # a failed run is retried this many times in total, with backoff
JOB_RETRY_BASE_S = 300.0  # 5 min, then 10 min, ...
# A running job whose worker died is requeued after this long. Runs take ~1–2 min (plus
# ingest); the judge deadline bounds the slowest step.
JOB_STALE_AFTER_S = 30 * 60
# The worker claims no new job once the day's discovery_runs (UTC) cost this much.
DAILY_COST_CAP_USD = 20.0

# --- Re-check (Phase 8.3) ---
# Active resources last checked longer ago are fetched again. Keeps libraries inside
# LIBRARY_MAX_AGE_DAYS without rediscovering them.
RECHECK_AFTER_DAYS = 30
RECHECK_BATCH = 200  # resources per pass, oldest check first
# HTTP 404/410, robots.txt disallow, login wall or paywall → broken at once. Anything else
# (timeouts, 5xx, 403/429, a page that no longer extracts) counts as a failed check, and this
# many in a row → broken. A failed check leaves last_checked_at as it was, so the next pass
# tries again.
RECHECK_MAX_FAILURES = 3
RECHECK_EVERY_HOURS = 24.0  # how often the worker runs a pass (0 = never)

# --- Domains ---
# Official docs per vendor; the vendor is the prefix of certifications.slug ("aws-saa-c03").
OFFICIAL_DOCS_DOMAINS: dict[str, list[str]] = {
    "aws": ["docs.aws.amazon.com", "aws.amazon.com"],
    "gcp": ["cloud.google.com"],
    "azure": ["learn.microsoft.com"],
    "terraform": ["developer.hashicorp.com"],
}

# Known educators that get the "allowlisted" authority prior. Not a filter.
DOMAIN_ALLOWLIST = {
    "tutorialsdojo.com",
    "digitalcloud.training",
    "freecodecamp.org",
    "github.com",
    "cloudskillsboost.google",
    "explore.skillbuilder.aws",
    "catalog.workshops.aws",
}

# Dropped in cheap vetting. Exam dump sites leak real exam questions (violates certification
# NDAs); the rest are paywalls, login walls or low-quality content farms.
DOMAIN_DENYLIST = {
    # exam dumps
    "examtopics.com",
    "exam-labs.com",
    "pass4sure.com",
    "braindumps.com",
    "dumpsbase.com",
    "itexams.com",
    "certkiller.com",
    # paywalls and login walls
    "coursehero.com",
    "chegg.com",
    "scribd.com",
    "studocu.com",
    "linkedin.com",
    # low-signal or not extractable
    "quora.com",
    "pinterest.com",
    "facebook.com",
    "instagram.com",
    "slideshare.net",
    # the search provider's own pages, e.g. tavily.com/knowledge/company/... profiles
    "tavily.com",
}

# Dropped in cheap vetting as out_of_scope: sources we can't use yet, not bad ones. YouTube
# pages don't extract (no transcripts until the YouTube retriever, see Later / post-MVP) and
# only used up rerank slots. Not sent to Tavily, so search cache keys stay the same; empty
# this set when the YouTube retriever lands.
OUT_OF_SCOPE_DOMAINS = {"youtube.com", "youtu.be"}

# Hints that a page is hands-on; the judge still decides resource_type.
INTERACTIVE_DOMAINS = {
    "catalog.workshops.aws",
    "explore.skillbuilder.aws",
    "cloudskillsboost.google",
    "killercoda.com",
}
