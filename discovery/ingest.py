"""Ingest selected resources into the tutor's knowledge base (Phase 6.2, 6.4).

Each resource becomes one `documents` row per certification (`resource_id` set, `blob_path` =
canonical URL), and its extracted text becomes `document_chunks`, so the tutor's
match_document_chunks() finds and cites them like any other document:

    Candidate.extracted_text ─ chunk_text() ─→ chunks ─ tutor build_input() ─→ embedded text
        ─ tutor embed_documents() ─→ document_chunks(content, metadata.source_url, embedding,
                                                    embedding_model, content_hash)

Embedding goes through the tutor's own code (TutorEmbedder), and `content_hash` is the
SHA-256 of build_input()'s text, exactly what the tutor's scripts/embed_chunks.py computes. A
later backfill run of that script therefore sees every discovered chunk as up to date, and a
model switch there re-embeds them along with the rest.

Idempotent (6.4): chunks are matched to stored ones by chunk_index, and only chunks whose
hash or embedding model changed are embedded and written. Re-ingesting an unchanged page
makes no embedding calls and no chunk writes; a changed page updates its chunks in place
(ids, and so the tutor's citations of them, survive) and deletes the ones past its new end.

The tutor has no chunker (DEVELOPMENT_PLAN.md, Integration points), so chunk_text() is ours.
"""

import asyncio
import hashlib
import importlib.util
import logging
import os
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from discovery import config
from discovery.models import Candidate, DiscoveryInput

if TYPE_CHECKING:
    from supabase import AsyncClient

log = logging.getLogger(__name__)

# documents.status values the tutor uses; match_document_chunks() searches "ready" only.
DOC_PROCESSING = "processing"
DOC_READY = "ready"


# --- Chunking ---------------------------------------------------------------------------------


@dataclass
class Chunk:
    index: int
    content: str
    heading: str | None  # section the chunk starts in; None for text before the first heading

    @property
    def words(self) -> int:
        return len(self.content.split())


def _sections(text: str, outline: list[str]) -> list[tuple[str | None, list[str]]]:
    """Split text into (heading, lines) at the outline's headings. trafilatura puts each
    heading on a line of its own (checked on react.dev and AWS docs), so a line equal to the
    next heading in the outline starts a section. Only the next one: a heading's words used
    as a line further up (an intro listing "Usage") don't split there. A heading that isn't
    a line of the text is dropped first, so it can't hold up the ones after it."""
    lines = [(line, " ".join(line.split()).lstrip("# ")) for line in text.splitlines()]
    lines = [(line, title) for line, title in lines if title]
    titles = {title for _, title in lines}
    pending = [h for h in outline if h in titles]
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    for line, title in lines:
        if pending and title == pending[0]:
            pending.pop(0)
            sections.append((title, [line]))
        else:
            sections[-1][1].append(line)
    return [(h, lines) for h, lines in sections if lines]


def _split_long(line: str, size: int) -> list[str]:
    words = line.split()
    return [" ".join(words[i : i + size]) for i in range(0, len(words), size)]


def chunk_text(text: str, outline: list[str] | None = None) -> list[Chunk]:
    """Chunks of about CHUNK_TARGET_WORDS, cut at line ends and preferably at section starts.

    A chunk ends at a new section once it holds CHUNK_MIN_WORDS, or before a line that would
    take it past CHUNK_TARGET_WORDS; a short section runs on into the next. A line longer
    than CHUNK_MAX_WORDS is cut into pieces. A short last chunk joins the one before when the
    two fit in CHUNK_MAX_WORDS. Lines keep their breaks, so code samples stay readable.
    At most CHUNK_MAX_PER_RESOURCE chunks."""
    target, minimum, maximum = (
        config.CHUNK_TARGET_WORDS,
        config.CHUNK_MIN_WORDS,
        config.CHUNK_MAX_WORDS,
    )
    out: list[tuple[str | None, list[str], int]] = []  # (heading, lines, words)
    heading: str | None = None
    lines: list[str] = []
    words = 0

    def emit() -> None:
        nonlocal lines, words
        if lines:
            out.append((heading, lines, words))
        lines, words = [], 0

    for section, section_lines in _sections(text, outline or []):
        if words >= minimum:
            emit()
        if not lines:
            heading = section
        for line in section_lines:
            pieces = [line] if len(line.split()) <= maximum else _split_long(line, target)
            for piece in pieces:
                n = len(piece.split())
                if lines and (words + n > maximum or (words + n > target and words >= minimum)):
                    emit()
                    heading = section
                lines.append(piece)
                words += n
    emit()

    if len(out) >= 2 and out[-1][2] < minimum and out[-2][2] + out[-1][2] <= maximum:
        (h, a, n), (_, b, m) = out[-2], out.pop()
        out[-1] = (h, a + b, n + m)
    if len(out) > config.CHUNK_MAX_PER_RESOURCE:
        log.warning("%d chunks, keeping the first %d", len(out), config.CHUNK_MAX_PER_RESOURCE)
        out = out[: config.CHUNK_MAX_PER_RESOURCE]
    return [Chunk(i, "\n".join(ls), h) for i, (h, ls, _) in enumerate(out)]


# --- Embedding --------------------------------------------------------------------------------


class Embedder(Protocol):
    """What ingest needs from the tutor: its embedded-text format and its embedding call."""

    model: str  # written to document_chunks.embedding_model

    def build_input(self, chunk: dict, doc_title: str, domain_name: str | None) -> str: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class TutorEmbedder:
    """The tutor's build_input() (scripts/embed_chunks.py) and embed_documents()
    (backend/app/embeddings.py), loaded from config.TUTOR_REPO. Needs the `[ingest]` extra.

    The tutor's settings come from `.env` in the working directory (plus ENV_FILE), as when
    the tutor runs; only the embedding settings and GEMINI_API_KEY are used here. All DB
    writes go through our own client, never the tutor's get_db()."""

    def __init__(self, repo: str | Path | None = None):
        repo = Path(repo or os.environ.get("TUTOR_REPO") or config.TUTOR_REPO).expanduser()
        if not (repo / "backend" / "app" / "embeddings.py").is_file():
            raise FileNotFoundError(f"tutor repo not found at {repo} (set TUTOR_REPO)")
        if str(repo) not in sys.path:
            sys.path.append(str(repo))
        from backend.app.config import get_settings
        from backend.app.embeddings import embed_documents

        # Loaded by path under its own name: this repo has a `scripts` package too.
        spec = importlib.util.spec_from_file_location(
            "tutor_embed_chunks", repo / "scripts" / "embed_chunks.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        settings = get_settings()
        self.model: str = settings.embedding_model
        self.dim: int = settings.embedding_dim
        self._build_input = module.build_input
        self._embed = embed_documents

    def build_input(self, chunk: dict, doc_title: str, domain_name: str | None) -> str:
        return self._build_input(chunk, doc_title, domain_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)


def input_hash(text: str) -> str:
    """document_chunks.content_hash, as the tutor's embed_chunks.py computes it."""
    return hashlib.sha256(text.encode()).hexdigest()


# --- Ingest -----------------------------------------------------------------------------------


@dataclass
class IngestResult:
    url_canonical: str
    resource_id: int
    document_id: int | None = None
    chunks: int = 0  # chunks the document has now
    embedded: int = 0  # chunks embedded and written this time; 0 = already up to date
    deleted: int = 0  # stored chunks past the page's new end
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass
class IngestSummary:
    results: list[IngestResult] = field(default_factory=list)

    @property
    def ok(self) -> list[IngestResult]:
        return [r for r in self.results if r.ok]

    @property
    def failed(self) -> list[IngestResult]:
        return [r for r in self.results if not r.ok]

    @property
    def embedded(self) -> int:
        return sum(r.embedded for r in self.results)


def chunk_metadata(candidate: Candidate, resource_id: int, chunk: Chunk) -> dict[str, Any]:
    """document_chunks.metadata. `source_url` and `concept` are what the tutor reads (citations
    and build_input's header). No level: a document serves every level's library."""
    meta: dict[str, Any] = {
        "source_url": candidate.url,
        "resource_id": resource_id,
        "review": "unverified",  # like the seeded chunks
    }
    if candidate.judgement:
        meta["resource_type"] = candidate.judgement.resource_type.value
    if chunk.heading:
        meta["concept"] = chunk.heading
    return meta


async def _get_or_create_document(
    client: "AsyncClient", input: DiscoveryInput, resource_id: int, candidate: Candidate
) -> dict[str, Any]:
    """The resource's document for this certification. Looked up, then inserted: the unique
    index on (resource_id, certification_id) is partial (`where resource_id is not null`), and
    PostgREST's on_conflict can't name a partial index. One run ingests a resource once, so the
    gap between the two requests only matters for concurrent runs (8.1); the index then turns
    the second insert into an error for that resource, not a duplicate."""
    title = candidate.title[: config.DOCUMENT_TITLE_MAX]
    resp = (
        await client.table("documents")
        .select("id,title,status")
        .eq("resource_id", resource_id)
        .eq("certification_id", input.certification_id)
        .execute()
    )
    if resp.data:
        doc = resp.data[0]
        if doc["title"] != title:
            await client.table("documents").update({"title": title}).eq("id", doc["id"]).execute()
            doc["title"] = title
        return doc
    resp = (
        await client.table("documents")
        .insert(
            {
                "certification_id": input.certification_id,
                "title": title,
                "blob_path": candidate.url_canonical,
                "status": DOC_PROCESSING,  # not searchable until its chunks are embedded
                "resource_id": resource_id,
            }
        )
        .select("id,title,status")
        .execute()
    )
    return resp.data[0]


async def _domain_name(client: "AsyncClient", domain_id: int) -> str | None:
    """The domain's name as stored, which is what the tutor's backfill puts in the embedded
    header; DiscoveryInput.exam_domain_name is search text and may differ."""
    resp = await client.table("exam_domains").select("name").eq("id", domain_id).execute()
    return resp.data[0]["name"] if resp.data else None


async def ingest_resource(
    client: "AsyncClient",
    embedder: Embedder,
    input: DiscoveryInput,
    resource_id: int,
    candidate: Candidate,
) -> IngestResult:
    """Chunk, embed and store one resource's text as a tutor document. Raises on DB or
    embedding errors; ingest_all() turns those into a failed IngestResult."""
    if candidate.url_canonical is None or not candidate.extracted_text:
        raise ValueError(f"candidate has no extracted text: {candidate.url}")
    result = IngestResult(candidate.url_canonical, resource_id)
    doc = await _get_or_create_document(client, input, resource_id, candidate)
    result.document_id = doc["id"]

    stored = {
        c["chunk_index"]: c
        for c in (
            await client.table("document_chunks")
            .select("id,chunk_index,exam_domain_id,content_hash,embedding_model")
            .eq("document_id", doc["id"])
            .execute()
        ).data
    }
    # A document already ingested for another exam domain of the same certification keeps
    # that domain: switching it would change every chunk's embedded header and re-embed all.
    domain_id = next(
        (c["exam_domain_id"] for c in stored.values() if c["exam_domain_id"]),
        input.exam_domain_id,
    )
    domain_name = await _domain_name(client, domain_id)

    chunks = chunk_text(candidate.extracted_text, candidate.outline)
    result.chunks = len(chunks)
    todo: list[tuple[dict[str, Any], str]] = []  # (row, embedded text)
    for chunk in chunks:
        row: dict[str, Any] = {
            "document_id": doc["id"],
            "chunk_index": chunk.index,
            "content": chunk.content,
            "metadata": chunk_metadata(candidate, resource_id, chunk),
            "exam_domain_id": domain_id,
        }
        text = embedder.build_input(row, doc["title"], domain_name)
        row["content_hash"] = input_hash(text)
        old = stored.get(chunk.index)
        if old and old["content_hash"] == row["content_hash"]:
            if old["embedding_model"] == embedder.model:
                continue
        if old:
            row["id"] = old["id"]  # update in place: citations point at chunk ids
        todo.append((row, text))

    if todo:
        # The tutor's embed call is synchronous (it sleeps between 429 retries).
        vectors = await asyncio.to_thread(embedder.embed, [t for _, t in todo])
        now = datetime.now(UTC).isoformat()
        for (row, _), vec in zip(todo, vectors, strict=True):
            row |= {"embedding": vec, "embedding_model": embedder.model, "embedded_at": now}
        updates = [row for row, _ in todo if "id" in row]
        inserts = [row for row, _ in todo if "id" not in row]
        # PostgREST wants the same keys in every row of a request, hence two requests.
        if updates:
            await client.table("document_chunks").upsert(updates, on_conflict="id").execute()
        if inserts:
            await client.table("document_chunks").insert(inserts).execute()
    result.embedded = len(todo)

    surplus = [c["id"] for i, c in stored.items() if i >= len(chunks)]
    if surplus:
        # Fails if the tutor cited one of them (message_citations has no ON DELETE): the
        # resource is then reported failed, and its document keeps the extra chunks.
        await client.table("document_chunks").delete().in_("id", surplus).execute()
    result.deleted = len(surplus)

    if doc["status"] != DOC_READY:
        await client.table("documents").update({"status": DOC_READY}).eq("id", doc["id"]).execute()
    return result


async def ingest_all(
    client: "AsyncClient",
    embedder: Embedder,
    input: DiscoveryInput,
    candidates: list[Candidate],
    resource_ids: dict[str, int],
) -> IngestSummary:
    """Ingest each candidate in turn (the embedding API's rate limit is the bottleneck, not
    us). One resource failing doesn't stop the others; its error is in its IngestResult."""
    summary = IngestSummary()
    for c in candidates:
        canonical = c.url_canonical or ""
        if canonical not in resource_ids:
            raise KeyError(f"no resource id for {canonical}; upsert_resources() first")
        try:
            r = await ingest_resource(client, embedder, input, resource_ids[canonical], c)
        except Exception as e:
            log.warning("ingest failed for %s: %s", c.url, e)
            r = IngestResult(canonical, resource_ids[canonical], error=f"{type(e).__name__}: {e}")
        summary.results.append(r)
    return summary
