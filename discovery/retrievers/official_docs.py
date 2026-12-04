"""Official docs: the OFFICIAL_DOCS query, searched only on the vendor's sites.

The vendor's domains come from OFFICIAL_DOCS_DOMAINS, keyed by the prefix of the
certification slug ("aws-saa-c03" → "aws" → docs.aws.amazon.com, aws.amazon.com). They go to
Tavily as include_domains, which restricts results to those sites and their subdomains.

General web search ranks vendor docs below blogs and course sites for most queries, and the
"must-find" resources in the golden set are usually docs pages, so they get their own search.

A certification with no entry in the map gets no docs search: the retriever returns nothing
and logs a warning, and the topic queries still run. `domains` can be passed explicitly to
search docs for something that isn't a certification (the CLI's --docs-domain).
"""

import logging
from typing import Any

from discovery import config
from discovery.models import QueryIntent, SearchQuery, Source
from discovery.retrievers.web_search import TavilyRetriever

log = logging.getLogger(__name__)


def docs_domains_for(certification_slug: str) -> list[str]:
    """The vendor's docs domains for a certification slug; [] if the vendor isn't mapped."""
    vendor = certification_slug.split("-", 1)[0].lower()
    return list(config.OFFICIAL_DOCS_DOMAINS.get(vendor, []))


class OfficialDocsRetriever(TavilyRetriever):
    source = Source.OFFICIAL_DOCS

    def __init__(self, domains: list[str], *, use_cache: bool = True) -> None:
        super().__init__(use_cache=use_cache)
        self.domains = sorted(set(domains))

    @classmethod
    def for_certification(cls, certification_slug: str, **kwargs: Any) -> "OfficialDocsRetriever":
        domains = docs_domains_for(certification_slug)
        if not domains:
            log.warning("no official docs domains for %r; skipping docs search", certification_slug)
        return cls(domains, **kwargs)

    def handles(self, query: SearchQuery) -> bool:
        return query.intent == QueryIntent.OFFICIAL_DOCS and bool(self.domains)

    def _search_params(self) -> dict[str, Any]:
        return {"include_domains": self.domains}
