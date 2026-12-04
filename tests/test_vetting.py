import re
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from discovery import config
from discovery.models import (
    Candidate,
    QueryIntent,
    RejectionReason,
    SearchQuery,
    Source,
    Stage,
    Volatility,
)
from discovery.store import StoredResource
from discovery.vetting import (
    canonicalize_url,
    cheap_vet,
    content_hash,
    extract_all,
    fetch_all,
    is_stale,
    minhash,
    near_dedup,
)

NOW = datetime(2026, 11, 18, tzinfo=UTC)
Q1 = SearchQuery(text="IAM roles explained for beginners", intent=QueryIntent.EXPLAINED)
Q2 = SearchQuery(text="IAM roles how to for beginners", intent=QueryIntent.HOW_TO)


def cand(url, query=Q1, published_at=None, **kw):
    return Candidate(
        url=url,
        title="t",
        source=Source.WEB_SEARCH,
        query=query,
        published_at=published_at,
        **kw,
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        # scheme, www., host case, trailing slash
        ("http://WWW.Example.com/Guide/", "https://example.com/Guide"),
        ("https://example.com/", "https://example.com"),
        ("https://example.com", "https://example.com"),
        # fragment, credentials, default and non-default ports
        ("https://user:pw@example.com:443/a#section-2", "https://example.com/a"),
        ("http://example.com:80/a", "https://example.com/a"),
        ("https://example.com:8443/a", "https://example.com:8443/a"),
        # tracking params dropped (any utm_*, case-insensitive), the rest sorted, blanks kept
        (
            "https://example.com/a?utm_source=x&b=2&UTM_Medium=y&a=1&gclid=z&utm_id=7",
            "https://example.com/a?a=1&b=2",
        ),
        ("https://example.com/search?q=&page=2&ref=nav", "https://example.com/search?page=2&q="),
        # meaningful params survive (YouTube video id)
        ("https://www.youtube.com/watch?v=abc&t=30s", "https://youtube.com/watch?t=30s&v=abc"),
        # path case is kept; only the www. prefix goes, not other subdomains
        ("https://docs.aws.amazon.com/IAM/latest/", "https://docs.aws.amazon.com/IAM/latest"),
        # not http(s): left alone
        ("  mailto:someone@example.com ", "mailto:someone@example.com"),
    ],
)
def test_canonicalize_url(url, expected):
    assert canonicalize_url(url) == expected


def test_canonicalize_is_idempotent():
    url = "http://www.example.com/a/?utm_source=x&z=1&a=2#top"
    once = canonicalize_url(url)
    assert canonicalize_url(once) == once


def test_is_stale_by_volatility():
    three_years = NOW - timedelta(days=3 * 365)
    assert is_stale(three_years, Volatility.HIGH, NOW)
    assert not is_stale(three_years, Volatility.MEDIUM, NOW)
    assert not is_stale(NOW - timedelta(days=30 * 365), Volatility.LOW, NOW)  # no cutoff
    assert not is_stale(None, Volatility.HIGH, NOW)  # undated passes
    assert is_stale(datetime(2020, 1, 1), Volatility.HIGH, NOW)  # naive taken as UTC


def test_cheap_vet_sets_canonical_and_keeps_order():
    cands = [cand("https://b.com/x/"), cand("http://www.a.com/y?utm_source=z")]
    passed = cheap_vet(cands, Volatility.MEDIUM, now=NOW)
    assert passed == cands
    assert [c.url_canonical for c in cands] == ["https://b.com/x", "https://a.com/y"]


def test_exact_duplicates_keep_first_copy():
    first = cand("https://example.com/post?utm_source=tavily", query=Q1)
    same_page = cand("https://www.example.com/post/", query=Q2)
    other = cand("https://example.com/other")
    passed = cheap_vet([first, same_page, other], Volatility.MEDIUM, now=NOW)

    assert passed == [first, other]
    r = same_page.rejection
    assert (r.stage, r.reason) == (Stage.CHEAP_VETTING, RejectionReason.DUPLICATE_URL)
    assert first.url in r.detail and Q1.text in r.detail


def test_urls_from_an_earlier_round_are_duplicates():
    """Gap-fill passes the URLs earlier rounds handled as `seen`."""
    earlier = cand("https://example.com/post", query=Q1)
    earlier.url_canonical = "https://example.com/post"
    again = cand("https://www.example.com/post/?utm_source=x", query=Q2)
    new = cand("https://example.com/new")
    seen = {earlier.url_canonical: earlier}
    assert cheap_vet([again, new], Volatility.MEDIUM, now=NOW, seen=seen) == [new]
    assert again.rejection.reason == RejectionReason.DUPLICATE_URL
    assert earlier.url in again.rejection.detail
    assert list(seen) == ["https://example.com/post"]  # the caller's dict is left alone


def test_denylisted_domain_and_subdomain():
    denied = sorted(config.DOMAIN_DENYLIST)[0]
    cands = [
        cand(f"https://www.{denied}/q/1"),
        cand(f"https://forum.{denied}/q/2"),
        cand(f"https://not{denied}/ok"),  # suffix match only on a dot boundary
    ]
    passed = cheap_vet(cands, Volatility.MEDIUM, now=NOW)
    assert passed == [cands[2]]
    assert [c.rejection.reason for c in cands[:2]] == [RejectionReason.DENYLISTED_DOMAIN] * 2


def test_youtube_is_out_of_scope():
    cands = [
        cand("https://www.youtube.com/watch?v=abc"),
        cand("https://m.youtube.com/watch?v=def"),
        cand("https://youtu.be/ghi"),
        cand("https://notyoutube.com/ok"),
    ]
    passed = cheap_vet(cands, Volatility.MEDIUM, now=NOW)
    assert passed == [cands[3]]
    for c in cands[:3]:
        assert (c.rejection.stage, c.rejection.reason) == (
            Stage.CHEAP_VETTING,
            RejectionReason.OUT_OF_SCOPE,
        )
    assert cands[0].rejection.detail == "youtube.com"


def test_out_of_scope_domains_are_not_sent_to_search():
    assert not config.OUT_OF_SCOPE_DOMAINS & config.DOMAIN_DENYLIST


def test_stale_rejected_with_detail_undated_kept():
    old = cand("https://a.com/old", published_at=NOW - timedelta(days=3 * 365))
    undated = cand("https://a.com/undated")
    passed = cheap_vet([old, undated], Volatility.HIGH, now=NOW)
    assert passed == [undated]
    assert old.rejection.reason == RejectionReason.STALE
    assert "max age 730 days (high)" in old.rejection.detail


def test_rejected_copy_does_not_block_a_later_clean_one():
    stale = cand("https://a.com/p", published_at=datetime(2015, 1, 1, tzinfo=UTC))
    dated_ok = cand("https://a.com/p/", published_at=NOW - timedelta(days=10))
    passed = cheap_vet([stale, dated_ok], Volatility.HIGH, now=NOW)
    assert passed == [dated_ok]
    assert stale.rejection.reason == RejectionReason.STALE


def test_already_rejected_candidates_are_skipped():
    c = cand("https://a.com/p")
    c.reject(Stage.FETCH, RejectionReason.HTTP_ERROR, "HTTP 404")
    assert cheap_vet([c], Volatility.MEDIUM, now=NOW) == []
    assert c.rejection.reason == RejectionReason.HTTP_ERROR and c.url_canonical is None


def test_every_dropped_candidate_has_a_reason():
    denied = sorted(config.DOMAIN_DENYLIST)[0]
    cands = [
        cand("https://a.com/1"),
        cand("https://a.com/1/"),
        cand(f"https://{denied}/x"),
        cand("https://b.com/old", published_at=datetime(2010, 1, 1, tzinfo=UTC)),
    ]
    passed = cheap_vet(cands, Volatility.MEDIUM, now=NOW)
    dropped = [c for c in cands if c not in passed]
    assert len(passed) + len(dropped) == len(cands)
    assert all(c.rejection is not None and c.rejection.detail for c in dropped)


# --- fetch (Phase 3.2) ----------------------------------------------------------------------

ARTICLE = "<html><head><title>IAM roles explained</title></head><body>" + "word " * 50 + "</body>"


class Site:
    """A fake web: {url: (status, headers, body)} plus robots.txt per origin."""

    def __init__(self, pages=None, robots=None):
        self.pages = pages or {}
        self.robots = robots or {}  # origin -> (status, body) or an exception
        self.requests: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requests.append(url)
        if request.url.path == "/robots.txt":
            origin = f"{request.url.scheme}://{request.url.host}"
            res = self.robots.get(origin, (404, ""))
            if isinstance(res, Exception):
                raise res
            return httpx.Response(res[0], text=res[1])
        res = self.pages.get(url, (404, {}, ""))
        if isinstance(res, Exception):
            raise res
        status, headers, body = res
        headers = {"content-type": "text/html; charset=utf-8", **headers}
        return httpx.Response(status, headers=headers, text=body)

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.MockTransport(self.handler),
            follow_redirects=True,
            max_redirects=config.FETCH_MAX_REDIRECTS,
        )


async def fetch(site, *urls):
    cands = [cand(u) for u in urls]
    async with site.client() as client:
        passed = await fetch_all(cands, client=client)
    return cands, passed


def reasons(cands):
    return [(c.rejection.reason, c.rejection.detail) if c.rejection else None for c in cands]


async def test_fetch_keeps_html_and_meta():
    site = Site({"https://a.com/p": (200, {}, ARTICLE)})
    (c,), passed = await fetch(site, "https://a.com/p")
    assert passed == [c] and c.html == ARTICLE
    assert c.raw_meta["final_url"] == "https://a.com/p"
    assert (c.raw_meta["http_status"], c.raw_meta["content_type"]) == (200, "text/html")
    assert "html" not in c.model_dump()  # never serialized


async def test_http_errors():
    site = Site(
        {
            "https://a.com/gone": (404, {}, ""),
            "https://a.com/err": (500, {}, ""),
            "https://a.com/slow": httpx.ReadTimeout("slow"),
            "https://a.com/down": httpx.ConnectError("refused"),
        }
    )
    cands, passed = await fetch(
        site, "https://a.com/gone", "https://a.com/err", "https://a.com/slow", "https://a.com/down"
    )
    assert passed == []
    assert all(c.rejection.reason == RejectionReason.HTTP_ERROR for c in cands)
    assert all(c.rejection.stage == Stage.FETCH for c in cands)
    assert [c.rejection.detail for c in cands[:3]] == ["HTTP 404", "HTTP 500", "timeout after 10s"]
    assert cands[3].rejection.detail == "ConnectError: refused"


async def test_redirects_followed_and_capped():
    pages = {"https://a.com/old": (301, {"location": "https://a.com/new"}, "")}
    pages["https://a.com/new"] = (200, {}, ARTICLE)
    for i in range(config.FETCH_MAX_REDIRECTS + 1):
        pages[f"https://a.com/loop{i}"] = (302, {"location": f"https://a.com/loop{i + 1}"}, "")
    cands, passed = await fetch(Site(pages), "https://a.com/old", "https://a.com/loop0")
    assert passed == [cands[0]] and cands[0].raw_meta["final_url"] == "https://a.com/new"
    assert reasons(cands)[1] == (RejectionReason.HTTP_ERROR, "more than 5 redirects")


async def test_robots_disallow_and_one_fetch_per_origin():
    site = Site(
        {u: (200, {}, ARTICLE) for u in ["https://a.com/private/1", "https://a.com/ok"]},
        robots={"https://a.com": (200, "User-agent: *\nDisallow: /private/\n")},
    )
    cands, passed = await fetch(site, "https://a.com/private/1", "https://a.com/ok")
    assert passed == [cands[1]]
    assert reasons(cands)[0] == (
        RejectionReason.ROBOTS_DISALLOWED,
        "disallowed by https://a.com/robots.txt",
    )
    assert "https://a.com/private/1" not in site.requests  # never fetched
    assert site.requests.count("https://a.com/robots.txt") == 1


async def test_robots_rules_for_our_agent():
    rules = "User-agent: DiscoveryAgent\nDisallow: /\n\nUser-agent: *\nAllow: /\n"
    site = Site({"https://a.com/p": (200, {}, ARTICLE)}, robots={"https://a.com": (200, rules)})
    (c,), passed = await fetch(site, "https://a.com/p")
    assert passed == [] and c.rejection.reason == RejectionReason.ROBOTS_DISALLOWED


async def test_robots_unreachable_disallows_but_missing_allows():
    site = Site(
        {u: (200, {}, ARTICLE) for u in ["https://a.com/p", "https://b.com/p", "https://c.com/p"]},
        robots={
            "https://a.com": (503, ""),
            "https://b.com": httpx.ConnectError("refused"),
            "https://c.com": (403, ""),  # 4xx: no rules
        },
    )
    cands, passed = await fetch(site, "https://a.com/p", "https://b.com/p", "https://c.com/p")
    assert passed == [cands[2]]
    assert reasons(cands)[:2] == [
        (RejectionReason.ROBOTS_DISALLOWED, "https://a.com/robots.txt unreachable (HTTP 503)"),
        (RejectionReason.ROBOTS_DISALLOWED, "https://b.com/robots.txt unreachable (ConnectError)"),
    ]


async def test_robots_checked_again_after_cross_origin_redirect():
    site = Site(
        {
            "https://a.com/p": (301, {"location": "https://b.com/p"}, ""),
            "https://b.com/p": (200, {}, ARTICLE),
        },
        robots={"https://b.com": (200, "User-agent: *\nDisallow: /\n")},
    )
    (c,), passed = await fetch(site, "https://a.com/p")
    assert passed == [] and c.rejection.reason == RejectionReason.ROBOTS_DISALLOWED
    assert c.rejection.detail.startswith("after redirect to https://b.com/p")


async def test_login_walls():
    sign_in = (
        "<html><head><title>Sign in | Example</title></head><body><form>"
        '<input type="email"><input type="password"></form></body></html>'
    )
    site = Site(
        {
            "https://a.com/401": (401, {}, ""),
            "https://a.com/course": (302, {"location": "https://a.com/login?next=/course"}, ""),
            "https://a.com/login?next=/course": (200, {}, ARTICLE),
            "https://b.com/members": (302, {"location": "https://accounts.b.com/x"}, ""),
            "https://accounts.b.com/x": (200, {}, ARTICLE),
            "https://a.com/form": (200, {}, sign_in),
        }
    )
    cands, passed = await fetch(
        site,
        "https://a.com/401",
        "https://a.com/course",
        "https://b.com/members",
        "https://a.com/form",
    )
    assert passed == []
    assert reasons(cands) == [
        (RejectionReason.LOGIN_WALL, "HTTP 401"),
        (RejectionReason.LOGIN_WALL, "redirected to https://a.com/login?next=/course"),
        (RejectionReason.LOGIN_WALL, "redirected to https://accounts.b.com/x"),
        (RejectionReason.LOGIN_WALL, "sign-in page ('Sign in | Example')"),
    ]


async def test_articles_about_login_are_not_login_walls():
    about = (
        "<html><head><title>How to build a login page</title></head><body>"
        + "word " * 50
        + "</body></html>"
    )
    header_form = ARTICLE.replace("<body>", '<body><input type="password">')  # modal in header
    site = Site(
        {
            "https://a.com/blog/login-page": (200, {}, about),
            "https://a.com/auth/guide": (200, {}, ARTICLE),  # requested an auth path, no redirect
            "https://a.com/hdr": (200, {}, header_form),  # title doesn't ask to sign in
        }
    )
    cands, passed = await fetch(
        site, "https://a.com/blog/login-page", "https://a.com/auth/guide", "https://a.com/hdr"
    )
    assert passed == cands


async def test_paywall_markup():
    json_ld = (
        '<script type="application/ld+json">'
        '{"@type": "Article", "isAccessibleForFree": false}</script>'
    )
    json_ld_str = json_ld.replace("false", '"False"')
    tier = '<meta property="article:content_tier" content="locked">'
    free = json_ld.replace("false", "true")
    site = Site(
        {
            "https://a.com/1": (200, {}, ARTICLE.replace("<head>", "<head>" + json_ld)),
            "https://a.com/2": (200, {}, ARTICLE.replace("<head>", "<head>" + json_ld_str)),
            "https://a.com/3": (200, {}, ARTICLE.replace("<head>", "<head>" + tier)),
            "https://a.com/4": (200, {}, ARTICLE.replace("<head>", "<head>" + free)),
        }
    )
    cands, passed = await fetch(site, *(f"https://a.com/{i}" for i in range(1, 5)))
    assert passed == [cands[3]]
    assert reasons(cands)[:3] == [
        (RejectionReason.PAYWALL, "isAccessibleForFree: false"),
        (RejectionReason.PAYWALL, "isAccessibleForFree: false"),
        (RejectionReason.PAYWALL, "article:content_tier locked"),
    ]


async def test_non_html_is_unsupported_and_not_downloaded():
    site = Site({"https://a.com/w.pdf": (200, {"content-type": "application/pdf"}, "%PDF-1.7")})
    (c,), passed = await fetch(site, "https://a.com/w.pdf")
    assert passed == [] and reasons([c]) == [(RejectionReason.UNSUPPORTED_TYPE, "application/pdf")]
    assert c.html is None


async def test_body_capped(monkeypatch):
    monkeypatch.setattr(config, "FETCH_MAX_BYTES", 100)
    site = Site({"https://a.com/big": (200, {}, ARTICLE * 10)})
    (c,), _ = await fetch(site, "https://a.com/big")
    assert len(c.html) == 100


async def test_already_rejected_not_fetched():
    site = Site({"https://a.com/p": (200, {}, ARTICLE)})
    c = cand("https://a.com/p")
    c.reject(Stage.CHEAP_VETTING, RejectionReason.STALE, "old")
    async with site.client() as client:
        assert await fetch_all([c], client=client) == []
    assert site.requests == []


# --- extraction (Phase 3.3) -----------------------------------------------------------------

NOUNS = ["role", "policy", "user", "group", "bucket", "key", "account", "session", "trust", "tag"]
VERBS = ["grants", "limits", "checks", "denies", "logs", "rotates", "assumes", "scopes"]


def prose(n_sentences, seed=0):
    """Varied English sentences (trafilatura drops repeated paragraphs, so no copy-paste)."""
    out = []
    for i in range(n_sentences):
        a, b = NOUNS[(i + seed) % len(NOUNS)], NOUNS[(i * 3 + seed + 1) % len(NOUNS)]
        v = VERBS[(i * 7 + seed) % len(VERBS)]
        out.append(f"In step {i + seed * 1000}, the {a} {v} what the {b} can do in your account.")
    return out


def page(sentences, head="", lang="en"):
    paras = "".join(f"<p>{' '.join(sentences[i : i + 4])}</p>" for i in range(0, len(sentences), 4))
    return (
        f"<html lang={lang}><head><title>IAM roles explained</title>{head}</head><body>"
        f"<nav><a href='/'>Home</a> <a href='/blog'>Blog</a></nav>"
        f"<article><h1>IAM roles explained</h1>{paras}</article>"
        f"<footer>Copyright 2026 Example Inc. All rights reserved.</footer></body></html>"
    )


def fetched(url, html, **kw):
    c = cand(url, **kw)
    c.url_canonical = canonicalize_url(url)
    c.html = html
    return c


LONG = prose(40)  # 40 sentences × 14 words: well over MIN_WORDS


def test_extract_sets_text_fields_and_frees_html():
    c = fetched("https://a.com/p", page(LONG))
    assert extract_all([c], Volatility.MEDIUM, now=NOW) == [c]
    assert c.word_count >= config.MIN_WORDS and c.language == "en"
    assert "step 0" in c.extracted_text and "Copyright" not in c.extracted_text  # boilerplate gone
    assert c.content_hash == content_hash(c.extracted_text) and len(c.content_hash) == 64
    assert c.html is None


def test_extract_keeps_the_outline():
    html = (
        page(prose(80))
        .replace(
            "<h1>IAM roles explained</h1>",
            "<h1>IAM roles explained</h1><h2>#Trust policies</h2>",
        )
        .replace("</article>", "<h2>Challenge 1 of 2: Assume a role</h2><p>Try it.</p></article>")
    )
    (c,) = extract_all([fetched("https://a.com/x", html)], Volatility.MEDIUM, now=NOW)
    assert c.outline[0] == "IAM roles explained"
    assert "Trust policies" in c.outline  # the "#" anchor stripped
    assert c.outline[-1] == "Challenge 1 of 2: Assume a role"


def test_too_short_and_no_text():
    teaser = fetched("https://a.com/teaser", page(prose(5)))
    shell = fetched("https://a.com/shell", "<html><body><div id=root></div><script></script>")
    passed = extract_all([teaser, shell], Volatility.MEDIUM, now=NOW)
    assert passed == []
    assert teaser.rejection.reason == RejectionReason.TOO_SHORT
    assert teaser.rejection.detail.endswith(f"words, need {config.MIN_WORDS}")
    assert teaser.word_count < config.MIN_WORDS  # kept for the log even though rejected
    assert reasons([shell]) == [(RejectionReason.TOO_SHORT, "no main text found")]
    assert all(c.rejection.stage == Stage.FETCH for c in (teaser, shell))


def test_wrong_language():
    german = [
        f"Im Schritt {i} erklärt dieser Abschnitt, wie die Rolle und die Richtlinie in Ihrem "
        f"Konto zusammenarbeiten, damit Benutzer nur die nötigen Rechte erhalten."
        for i in range(30)
    ]
    c = fetched("https://a.de/p", page(german, lang="de"))
    assert extract_all([c], Volatility.MEDIUM, now=NOW) == []
    assert reasons([c]) == [(RejectionReason.WRONG_LANGUAGE, "de")]


def test_page_date_fills_published_at_and_catches_stale():
    meta = '<meta property="article:published_time" content="{}">'
    old = fetched("https://a.com/old", page(LONG, head=meta.format("2019-05-01T08:00:00Z")))
    new = fetched("https://a.com/new", page(prose(40, 1), head=meta.format("2026-06-01")))
    passed = extract_all([old, new], Volatility.HIGH, now=NOW)
    assert passed == [new]
    assert new.published_at == datetime(2026, 6, 1, tzinfo=UTC)
    assert new.raw_meta["published_at_source"] == "page"
    assert old.rejection.reason == RejectionReason.STALE
    assert old.rejection.detail.startswith("published 2019-05-01 (from the page)")


def test_page_date_is_the_latest_declared_and_never_guessed():
    updated = (
        '<meta property="article:published_time" content="2019-05-01">'
        '<meta property="article:modified_time" content="2026-06-01">'
    )
    in_text = LONG[:20] + ["Written on January 1, 2000 by the docs team."] + LONG[20:]
    cands = [
        fetched("https://a.com/updated", page(LONG, head=updated)),
        fetched("https://a.com/in-text", page(in_text)),  # a date in prose isn't markup
    ]
    assert extract_all(cands, Volatility.HIGH, now=NOW) == cands
    assert cands[0].published_at == datetime(2026, 6, 1, tzinfo=UTC)
    assert cands[1].published_at is None


def test_dates_in_code_samples_are_not_page_dates():
    """Every IAM policy has "Version": "2012-10-17"; it made AWS's own docs page stale."""
    policy = '<pre><code>{"Version": "2012-10-17", "Statement": []}</code></pre>'
    inline = "<p>Use the latest <code class='code'>2012-10-17</code> version.</p>"
    html = page(LONG).replace("</article>", policy + inline + "</article>")
    (c,) = extract_all([fetched("https://a.com/iam", html)], Volatility.HIGH, now=NOW)
    assert c.published_at is None

    dated = page(LONG, head='<meta property="article:published_time" content="2026-06-01">')
    dated = dated.replace("</article>", policy + "</article>")
    (d,) = extract_all([fetched("https://a.com/dated", dated)], Volatility.HIGH, now=NOW)
    assert d.published_at == datetime(2026, 6, 1, tzinfo=UTC)


def test_retriever_date_wins_over_page_date():
    head = '<meta property="article:published_time" content="2015-01-01">'
    c = fetched("https://a.com/p", page(LONG, head=head), published_at=NOW - timedelta(days=5))
    assert extract_all([c], Volatility.HIGH, now=NOW) == [c]
    assert c.published_at == NOW - timedelta(days=5) and "published_at_source" not in c.raw_meta


def test_extract_skips_rejected():
    c = fetched("https://a.com/p", page(LONG))
    c.reject(Stage.FETCH, RejectionReason.HTTP_ERROR, "HTTP 404")
    assert extract_all([c], Volatility.MEDIUM, now=NOW) == []
    assert c.rejection.reason == RejectionReason.HTTP_ERROR and c.extracted_text is None


def test_content_hash_ignores_case_whitespace_and_punctuation():
    assert content_hash("IAM  roles,\nexplained!") == content_hash("iam roles explained")
    assert content_hash("iam roles") != content_hash("iam users")


# --- near-duplicates (Phase 3.4) ------------------------------------------------------------


def extracted(url, sentences):
    c = cand(url)
    c.url_canonical = canonicalize_url(url)
    c.extracted_text = " ".join(sentences)
    c.content_hash = content_hash(c.extracted_text)
    return c


def stored(url, sentences):
    """A resources row, as store.get_near_dup_index() returns it."""
    text = " ".join(sentences)
    return StoredResource(
        id=1,
        url=url,
        url_canonical=canonicalize_url(url),
        title="t",
        resource_type="text",
        source="web_search",
        domain="x",
        content_hash=content_hash(text),
        minhash=[int(v) for v in minhash(text).hashvalues],
        status="active",
        created_at=NOW,
        updated_at=NOW,
    )


def edited(sentences, n):
    """The same article with its last n sentences rewritten."""
    return sentences[:-n] + prose(n, seed=7)


def test_minhash_estimates_jaccard():
    base = minhash(" ".join(LONG))
    assert base.jaccard(minhash(" ".join(LONG).upper())) == 1.0  # normalized first
    assert base.jaccard(minhash(" ".join(edited(LONG, 2)))) > config.NEAR_DUP_JACCARD
    assert base.jaccard(minhash(" ".join(prose(40, 3)))) < 0.5  # shares stock phrases only


def test_near_dup_in_batch_keeps_first_copy():
    original = extracted("https://a.com/p", LONG)
    mirror = extracted("https://mirror.com/p", LONG)  # identical text
    repost = extracted("https://scraper.com/p", edited(LONG, 2))  # lightly edited
    rewrite = extracted("https://b.com/p", edited(LONG, 20))  # half new: not a copy
    other = extracted("https://c.com/p", prose(40, 3))
    passed, sigs = near_dedup([original, mirror, repost, rewrite, other])

    assert passed == [original, rewrite, other]
    assert reasons([mirror]) == [(RejectionReason.NEAR_DUPLICATE, "same text as https://a.com/p")]
    assert repost.rejection.reason == RejectionReason.NEAR_DUPLICATE
    assert re.fullmatch(r"Jaccard 0\.\d\d with https://a\.com/p", repost.rejection.detail)
    assert sigs.keys() == {c.url_canonical for c in passed}
    assert all(len(s) == config.MINHASH_PERMUTATIONS for s in sigs.values())


def test_near_dup_against_stored_resources():
    library = [stored("https://kept.com/p", LONG), stored("https://docs.com/q", prose(40, 5))]
    copy = extracted("https://scraper.com/p", edited(LONG, 1))
    again = extracted("https://docs.com/q/", prose(40, 5))  # the stored page itself, found again
    new = extracted("https://new.com/p", prose(40, 6))
    passed, sigs = near_dedup([copy, again, new], library)

    assert passed == [again, new]
    assert copy.rejection.detail.endswith("with https://kept.com/p")
    assert sigs[again.url_canonical] == library[1].minhash  # same text → same signature


def test_signatures_round_trip_through_storage():
    _, sigs = near_dedup([extracted("https://a.com/p", LONG)])
    row = stored("https://a.com/p", LONG)
    assert sigs["https://a.com/p"] == row.minhash
    copy = extracted("https://b.com/p", edited(LONG, 1))
    passed, _ = near_dedup([copy], [row.model_copy(update={"content_hash": None})])
    assert passed == [] and copy.rejection.detail.startswith("Jaccard")


def test_stored_signature_of_another_size_is_ignored():
    row = stored("https://a.com/p", LONG).model_copy(update={"minhash": [1, 2, 3]})
    row.content_hash = None
    c = extracted("https://b.com/p", LONG)
    assert near_dedup([c], [row])[0] == [c]
