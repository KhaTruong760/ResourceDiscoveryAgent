"""Vetting  drop candidates that can't or shouldn't be used.

Cheap vetting  runs on every retrieved candidate, before rerank, and uses
only what the retriever returned, with no fetching:

1. Canonicalize the URL (sets Candidate.url_canonical; the resources table is keyed on it).
2. Domain denylist: exam dumps, paywalls, content farms (config.DOMAIN_DENYLIST). Web search
   already sends the list as exclude_domains, so this catches subdomains and other retrievers.
   Out-of-scope domains (config.OUT_OF_SCOPE_DOMAINS: YouTube for now) are rejected the same
   way as out_of_scope; they aren't sent to the search API.
3. Freshness: published_at older than MAX_AGE_DAYS[topic_volatility]. Undated candidates
   pass; Tavily often has no date, and missing isn't evidence of stale.
4. Exact dedup on url_canonical: the first copy in retrieval order stays, later ones are
   rejected as duplicate_url with the URL and query of the copy they duplicate.

Expensive vetting runs on the candidates that survive rerank. `fetch_all`:

1. robots.txt for the page's origin (RFC 9309: a 4xx means no rules, a 5xx or an unreachable
   file means disallow everything). Fetched once per origin per run.
2. GET with a timeout, following up to FETCH_MAX_REDIRECTS redirects; final status must be 200.
   If a redirect lands on another origin, that origin's robots.txt is checked too. Timeouts,
   network errors, 429 and 5xx get FETCH_RETRIES more tries with backoff (8.2).
3. Login walls: HTTP 401, a redirect to a sign-in URL, or a page whose title asks you to sign
   in and which has a password field.
4. Paywalls: schema.org `isAccessibleForFree: false` (the markup Google asks paywalled sites
   to add, which Medium's member-only stories carry) or `article:content_tier` = locked.
   Paywalls without markup usually serve a teaser, which 3.3's minimum word count catches.
5. Non-HTML responses (PDF, images) are rejected as unsupported_type without downloading them.

Passing candidates keep the page in Candidate.html for extraction, and the final URL,
status and content type in raw_meta.

 `extract_all`, turns the page into text:

1. trafilatura pulls the main text (no navigation, footers or comments). No text, or fewer
   than MIN_WORDS words, is too_short: paywall teasers, JS shells and video pages land here.
   The main text's section headings are kept as Candidate.outline for the judge.
2. Language ID (py3langid) on the text; outside ALLOWED_LANGUAGES is wrong_language.
3. Freshness again, with the date the page declares in its markup (meta tags, JSON-LD,
   <time>; the latest of published/modified) when the retriever had none. Code blocks are
   ignored: a date in a code sample ("Version": "2012-10-17") isn't the page's. Tavily never
   returns dates, so this is where staleness gets caught. Pages without date markup pass.

`near_dedup`, drops copies with different URLs (mirrors, scraped reposts, the same
docs page under two paths): an identical content hash, or a MinHash Jaccard estimate above
NEAR_DUP_JACCARD, against earlier candidates in the batch and active stored resources.

Every dropped candidate is rejected with a reason rather than removed, so the run log can
count it; callers pass on `[c for c in candidates if not c.rejected]`.
"""

import asyncio
import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import htmldate
import httpx
import py3langid
import trafilatura
from datasketch import MinHash, MinHashLSH

from discovery import config
from discovery.models import Candidate, RejectionReason, Stage, Volatility
from discovery.retrievers.base import host_matches, parse_published
from discovery.retry import RETRYABLE_STATUS, with_retries

if TYPE_CHECKING:  # store imports the Supabase client; vetting only needs the row type
    from discovery.store import StoredResource

_DEFAULT_PORTS = {"http": 80, "https": 443}


def canonicalize_url(url: str) -> str:
    """Normalize a URL so that copies of the same page compare equal.

    https, lowercase host without www., no default port, credentials or fragment, no
    trailing slash, tracking parameters dropped and the rest sorted. Path case is kept
    (paths are case-sensitive on most servers). Non-http(s) URLs are returned stripped.

    This is a dedup key, not a URL to fetch: some sites only answer on www. or http, so
    fetching uses Candidate.url."""
    url = url.strip()
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS or not parts.hostname:
        return url

    host = parts.hostname.rstrip(".").removeprefix("www.")
    try:
        port = parts.port
    except ValueError:  # non-numeric port
        port = None
    if port is not None and port != _DEFAULT_PORTS[scheme]:
        host = f"{host}:{port}"

    path = parts.path.rstrip("/")
    query = urlencode(
        sorted(
            (k, v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if k.lower() not in config.TRACKING_PARAMS and not k.lower().startswith("utm_")
        )
    )
    return urlunsplit(("https", host, path, query, ""))


def is_stale(published_at: datetime | None, volatility: Volatility, now: datetime) -> bool:
    max_age = config.MAX_AGE_DAYS[volatility]
    if published_at is None or max_age is None:
        return False
    if published_at.tzinfo is None:
        published_at = published_at.replace(tzinfo=UTC)
    return now - published_at > timedelta(days=max_age)


def cheap_vet(
    candidates: list[Candidate],
    volatility: Volatility,
    *,
    now: datetime | None = None,
    seen: dict[str, Candidate] | None = None,
) -> list[Candidate]:
    """Canonicalize every candidate and reject the ones that fail a cheap check, in place.

    `seen` maps url_canonical → candidate for URLs an earlier gap-fill round already handled;
    a candidate with one of them is a duplicate_url too.

    Returns the candidates that passed, in their original order."""
    now = now or datetime.now(UTC)
    first_seen: dict[str, Candidate] = dict(seen or {})
    passed: list[Candidate] = []
    for c in candidates:
        if c.rejected:
            continue
        c.url_canonical = canonicalize_url(c.url)

        if host_matches(c.domain, config.DOMAIN_DENYLIST):
            c.reject(Stage.CHEAP_VETTING, RejectionReason.DENYLISTED_DOMAIN, c.domain)
        elif host_matches(c.domain, config.OUT_OF_SCOPE_DOMAINS):
            c.reject(Stage.CHEAP_VETTING, RejectionReason.OUT_OF_SCOPE, c.domain)
        elif is_stale(c.published_at, volatility, now):
            max_age = config.MAX_AGE_DAYS[volatility]
            c.reject(
                Stage.CHEAP_VETTING,
                RejectionReason.STALE,
                f"published {c.published_at:%Y-%m-%d}, max age {max_age} days ({volatility})",
            )
        elif (kept := first_seen.get(c.url_canonical)) is not None:
            c.reject(
                Stage.CHEAP_VETTING,
                RejectionReason.DUPLICATE_URL,
                f"same as {kept.url} (query {kept.query.text!r})",
            )
        else:
            first_seen[c.url_canonical] = c
            passed.append(c)
    return passed


# --- Expensive stage: fetch (Phase 3.2) ---------------------------------------------------------

_HTML_TYPES = ("text/html", "application/xhtml+xml")
_LOGIN_PATH = re.compile(
    r"/(log-?in|sign-?in|sign_in|auth|sso|session/new|account/login)(/|$|\?|\.)", re.I
)
_LOGIN_HOST = re.compile(r"^(login|signin|auth|sso|accounts?)\.", re.I)
_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)
_SIGN_IN_TITLE = re.compile(r"\b(sign[ -]?in|log[ -]?in)\b", re.I)
_PASSWORD_INPUT = re.compile(r"<input[^>]+type\s*=\s*[\"']?password", re.I)
_NOT_FREE = re.compile(r"[\"']isAccessibleForFree[\"']\s*:\s*[\"']?false\b", re.I)
_LOCKED_TIER = re.compile(
    r"<meta[^>]+property\s*=\s*[\"']article:content_tier[\"'][^>]+content\s*=\s*[\"']locked",
    re.I,
)


def _origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}".lower()


class RobotsCache:
    """robots.txt per origin, each fetched at most once even when checked concurrently."""

    def __init__(self, client: httpx.AsyncClient):
        self.client = client
        self._tasks: dict[str, asyncio.Task[tuple[RobotFileParser, str]]] = {}

    async def check(self, url: str) -> tuple[bool, str]:
        """(allowed, detail); detail explains a disallow."""
        origin = _origin(url)
        if origin not in self._tasks:
            self._tasks[origin] = asyncio.create_task(self._load(origin))
        parser, why = await self._tasks[origin]
        if parser.can_fetch(config.ROBOTS_USER_AGENT, url):
            return True, ""
        return False, why or f"disallowed by {origin}/robots.txt"

    async def _load(self, origin: str) -> tuple[RobotFileParser, str]:
        parser = RobotFileParser()
        url = f"{origin}/robots.txt"
        try:
            status, _, _, text = await _get(self.client, url, config.ROBOTS_MAX_BYTES)
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            parser.disallow_all = True
            return parser, f"{url} unreachable ({type(e).__name__})"
        if status >= 500:
            parser.disallow_all = True
            return parser, f"{url} unreachable (HTTP {status})"
        if status >= 400:
            parser.allow_all = True
        else:
            parser.parse((text or "").splitlines())
        return parser, ""


async def _get(
    client: httpx.AsyncClient, url: str, max_bytes: int, *, html_only: bool = False
) -> tuple[int, str, str, str | None]:
    """GET `url` → (status, final URL, content type, body). The body is None when it isn't
    HTML and `html_only` is set (it is never downloaded), and cut off at `max_bytes`."""
    async with client.stream("GET", url) as r:
        ctype = r.headers.get("content-type", "").split(";")[0].strip().lower()
        final = str(r.url)
        if r.status_code != 200 or (html_only and ctype and ctype not in _HTML_TYPES):
            return r.status_code, final, ctype, None
        body = bytearray()
        async for chunk in r.aiter_bytes():
            body += chunk
            if len(body) >= max_bytes:
                break
        text = bytes(body[:max_bytes]).decode(r.encoding or "utf-8", errors="replace")
        return r.status_code, final, ctype, text


def _login_redirect(requested: str, final: str) -> bool:
    """A redirect that ended on a sign-in page the requested URL wasn't."""
    req, fin = urlsplit(requested), urlsplit(final)
    if (req.netloc, req.path) == (fin.netloc, fin.path):
        return False
    to_login = bool(_LOGIN_PATH.search(fin.path) or _LOGIN_HOST.match(fin.hostname or ""))
    return to_login and not _LOGIN_PATH.search(req.path)


def login_wall_signal(html: str) -> str | None:
    """Detail if the page is a sign-in form rather than content, else None."""
    title = _TITLE.search(html[:50_000])
    if title and _SIGN_IN_TITLE.search(title.group(1)) and _PASSWORD_INPUT.search(html):
        return f"sign-in page ({' '.join(title.group(1).split())[:80]!r})"
    return None


def paywall_signal(html: str) -> str | None:
    """Detail if the page declares itself paywalled, else None."""
    if _NOT_FREE.search(html):
        return "isAccessibleForFree: false"
    if _LOCKED_TIER.search(html):
        return "article:content_tier locked"
    return None


def new_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        follow_redirects=True,
        max_redirects=config.FETCH_MAX_REDIRECTS,
        timeout=config.FETCH_TIMEOUT_S,
        headers={"User-Agent": config.USER_AGENT},
    )


async def fetch_all(
    candidates: list[Candidate], *, client: httpx.AsyncClient | None = None
) -> list[Candidate]:
    """Fetch every non-rejected candidate and reject the ones that fail a check, in place.

    At most FETCH_CONCURRENCY requests at once and FETCH_PER_HOST per host. Returns the
    candidates that passed, in their original order, with Candidate.html set."""
    todo = [c for c in candidates if not c.rejected]
    if not todo:
        return []
    own_client = client is None
    client = client or new_client()
    robots = RobotsCache(client)
    overall = asyncio.Semaphore(config.FETCH_CONCURRENCY)
    per_host: defaultdict[str, asyncio.Semaphore] = defaultdict(
        lambda: asyncio.Semaphore(config.FETCH_PER_HOST)
    )
    try:
        await asyncio.gather(*(_fetch_one(c, client, robots, overall, per_host) for c in todo))
    finally:
        if own_client:
            await client.aclose()
    return [c for c in todo if not c.rejected]


class _TransientStatus(Exception):
    """A response worth one more try (429, 5xx); carries what _get returned."""

    def __init__(self, got: tuple[int, str, str, str | None]):
        super().__init__(f"HTTP {got[0]}")
        self.got = got


def _retry_fetch(e: BaseException) -> bool:
    return isinstance(
        e,
        _TransientStatus | httpx.TimeoutException | httpx.NetworkError | httpx.RemoteProtocolError,
    )


async def _fetch_one(
    c: Candidate,
    client: httpx.AsyncClient,
    robots: RobotsCache,
    overall: asyncio.Semaphore,
    per_host: defaultdict[str, asyncio.Semaphore],
) -> None:
    def reject(reason: RejectionReason, detail: str) -> None:
        c.reject(Stage.FETCH, reason, detail)

    allowed, why = await robots.check(c.url)
    if not allowed:
        return reject(RejectionReason.ROBOTS_DISALLOWED, why)

    async def get() -> tuple[int, str, str, str | None]:
        got = await _get(client, c.url, config.FETCH_MAX_BYTES, html_only=True)
        if got[0] in RETRYABLE_STATUS:
            raise _TransientStatus(got)
        return got

    async with overall, per_host[urlsplit(c.url).netloc.lower()]:
        try:
            status, final, ctype, html = await with_retries(
                get, retryable=_retry_fetch, retries=config.FETCH_RETRIES, what=f"fetch {c.url}"
            )
        except _TransientStatus as e:  # still 429/5xx after the retries: rejected below
            status, final, ctype, html = e.got
        except httpx.TimeoutException:
            return reject(RejectionReason.HTTP_ERROR, f"timeout after {config.FETCH_TIMEOUT_S:g}s")
        except httpx.TooManyRedirects:
            return reject(
                RejectionReason.HTTP_ERROR, f"more than {config.FETCH_MAX_REDIRECTS} redirects"
            )
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            return reject(RejectionReason.HTTP_ERROR, f"{type(e).__name__}: {e}"[:200])

    c.raw_meta.update(final_url=final, http_status=status, content_type=ctype)
    if status == 401:
        return reject(RejectionReason.LOGIN_WALL, "HTTP 401")
    if status != 200:
        return reject(RejectionReason.HTTP_ERROR, f"HTTP {status}")
    if _origin(final) != _origin(c.url):
        allowed, why = await robots.check(final)
        if not allowed:
            return reject(RejectionReason.ROBOTS_DISALLOWED, f"after redirect to {final}: {why}")
    if _login_redirect(c.url, final):
        return reject(RejectionReason.LOGIN_WALL, f"redirected to {final}")
    if html is None:
        return reject(RejectionReason.UNSUPPORTED_TYPE, ctype)
    if detail := login_wall_signal(html):
        return reject(RejectionReason.LOGIN_WALL, detail)
    if detail := paywall_signal(html):
        return reject(RejectionReason.PAYWALL, detail)
    c.html = html


# --- Expensive stage: extraction (Phase 3.3) ----------------------------------------------------

_WORD = re.compile(r"\w+")


def normalize_text(text: str) -> str:
    """Lowercased words joined by single spaces: what hashing and shingling compare, so that
    whitespace, punctuation and case differences don't hide a copy."""
    return " ".join(_WORD.findall(text.lower()))


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode()).hexdigest()


def outline(body: Any) -> list[str]:
    """Section headings of trafilatura's main-text tree (<head> elements), in order. Some
    sites put a "#" anchor in the heading text (hygraph: "#Why does useEffect exist?")."""
    if body is None:
        return []
    headings = (" ".join("".join(h.itertext()).split()).lstrip("# ") for h in body.iter("head"))
    return [h for h in headings if h]


# Code samples are full of things that look like dates and aren't: every IAM policy has
# "Version": "2012-10-17", which made AWS's own docs "stale" (found in Phase 5.4).
_CODE_BLOCKS = re.compile(r"<(pre|code)\b[^>]*>.*?</\1\s*>", re.I | re.S)


def declared_date(html: str, url: str, now: datetime) -> datetime | None:
    """The date the page declares, or None. Code blocks are removed first, and htmldate runs
    without its text-scanning fallback, which guesses (2000-01-01 for react.dev): a wrong date
    rejects a good page, while a missing one just passes. The latest date, not the first: an
    article updated this year is current."""
    found = htmldate.find_date(
        _CODE_BLOCKS.sub("", html),
        url=url,
        extensive_search=False,
        original_date=False,
        max_date=f"{now:%Y-%m-%d}",
    )
    return parse_published(found)


def detect_language(text: str) -> str:
    lang, _ = py3langid.classify(text[: config.LANGUAGE_SAMPLE_CHARS])
    return lang


def extract_all(
    candidates: list[Candidate], volatility: Volatility, *, now: datetime | None = None
) -> list[Candidate]:
    """Extract the main text of every fetched candidate and reject the ones that fail a check,
    in place. Sets extracted_text, word_count, language and content_hash, fills published_at
    from the page when the retriever had none, and frees Candidate.html.

    Returns the candidates that passed, in their original order."""
    now = now or datetime.now(UTC)
    passed = []
    for c in candidates:
        if c.rejected:
            continue
        _extract_one(c, volatility, now)
        c.html = None  # the text is all later stages need; pages can be megabytes
        if not c.rejected:
            passed.append(c)
    return passed


def _extract_one(c: Candidate, volatility: Volatility, now: datetime) -> None:
    def reject(reason: RejectionReason, detail: str) -> None:
        c.reject(Stage.FETCH, reason, detail)

    url = c.raw_meta.get("final_url", c.url)
    doc = None
    if c.html:
        doc = trafilatura.bare_extraction(
            c.html, url=url, include_comments=False, include_tables=True
        )
    text = (doc.text or "").strip() if doc else ""
    if not text:
        return reject(RejectionReason.TOO_SHORT, "no main text found")

    c.extracted_text = text
    c.outline = outline(doc.body)
    c.word_count = len(text.split())
    if c.word_count < config.MIN_WORDS:
        return reject(RejectionReason.TOO_SHORT, f"{c.word_count} words, need {config.MIN_WORDS}")

    c.language = detect_language(text)
    if c.language not in config.ALLOWED_LANGUAGES:
        return reject(RejectionReason.WRONG_LANGUAGE, c.language)

    if c.published_at is None and c.html and (page_date := declared_date(c.html, url, now)):
        c.published_at = page_date
        c.raw_meta["published_at_source"] = "page"
    if is_stale(c.published_at, volatility, now):
        max_age = config.MAX_AGE_DAYS[volatility]
        return reject(
            RejectionReason.STALE,
            f"published {c.published_at:%Y-%m-%d} (from the page), "
            f"max age {max_age} days ({volatility})",
        )

    c.content_hash = content_hash(text)


# --- Expensive stage: near-duplicates (Phase 3.4) -----------------------------------------------


def minhash(text: str) -> MinHash:
    """MinHash over SHINGLE_SIZE-word shingles of the normalized text."""
    words = normalize_text(text).split()
    n = config.SHINGLE_SIZE
    shingles = {" ".join(words[i : i + n]) for i in range(max(len(words) - n + 1, 1))}
    m = MinHash(num_perm=config.MINHASH_PERMUTATIONS, scheme=config.MINHASH_SCHEME)
    m.update_batch([s.encode() for s in shingles])
    return m


def near_dedup(
    candidates: list[Candidate], existing: Iterable["StoredResource"] = ()
) -> tuple[list[Candidate], dict[str, list[int]]]:
    """Reject candidates whose extracted text copies an earlier candidate or a stored
    resource, in place. The first copy in list order stays, so pass candidates best first.

    A stored resource with the candidate's own url_canonical is the same page found again,
    not a copy, so it is never compared with that candidate.

    Returns (passed candidates in order, {url_canonical: MinHash signature} for them), the
    signatures for store.upsert_resources()."""
    lsh = MinHashLSH(threshold=config.NEAR_DUP_JACCARD, num_perm=config.MINHASH_PERMUTATIONS)
    signatures: dict[str, MinHash] = {}  # LSH key → signature
    by_hash: dict[str, str] = {}  # content hash → LSH key of its first holder

    # LSH keys are canonical URLs. A stored resource and a candidate can share one (the same
    # page found again); the candidate replaces it, so it is never compared with itself.
    for r in existing:
        if r.content_hash:
            by_hash.setdefault(r.content_hash, r.url_canonical)
        if r.minhash and len(r.minhash) == config.MINHASH_PERMUTATIONS:
            m = MinHash(
                num_perm=config.MINHASH_PERMUTATIONS,
                scheme=config.MINHASH_SCHEME,
                hashvalues=r.minhash,
            )
            signatures[r.url_canonical] = m
            lsh.insert(r.url_canonical, m)

    passed: list[Candidate] = []
    kept: dict[str, list[int]] = {}
    for c in candidates:
        if c.rejected:
            continue
        key = c.url_canonical or c.url
        m = minhash(c.extracted_text or "")
        if (same := by_hash.get(c.content_hash or "")) and same != key:
            c.reject(Stage.FETCH, RejectionReason.NEAR_DUPLICATE, f"same text as {same}")
            continue
        best = max(((m.jaccard(signatures[k]), k) for k in lsh.query(m) if k != key), default=None)
        if best and best[0] > config.NEAR_DUP_JACCARD:
            c.reject(
                Stage.FETCH, RejectionReason.NEAR_DUPLICATE, f"Jaccard {best[0]:.2f} with {best[1]}"
            )
            continue

        if key in signatures:  # the stored copy of this same page; this fetch replaces it
            lsh.remove(key)
        signatures[key] = m
        lsh.insert(key, m)
        if c.content_hash:
            by_hash[c.content_hash] = key
        passed.append(c)
        kept[key] = [int(v) for v in m.hashvalues]
    return passed, kept
