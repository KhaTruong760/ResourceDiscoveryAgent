"""Phase 6: chunking (pure), ingest into documents/document_chunks and the library lookup
(local stack, like tests/test_store.py; skipped when it's down).

No test calls a real embedding API: FakeEmbedder stands in for the tutor's, and the tutor
parity test swaps TutorEmbedder's embed call for a fake one.
"""

import hashlib
from uuid import uuid4

import pytest

from discovery import config, ingest, store
from discovery import run as run_mod
from discovery.ingest import chunk_text
from discovery.models import Level, ResourceType, RunStatus, SelectedResource
from tests.test_store import _candidate, _input

DIM = 1536  # document_chunks.embedding is vector(1536)


def words(n: int, tag: str = "w") -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


# --- chunk_text ---------------------------------------------------------------------------------


@pytest.fixture
def sizes(monkeypatch):
    """Small chunk sizes, so tests read in tens of words."""
    monkeypatch.setattr(config, "CHUNK_TARGET_WORDS", 50)
    monkeypatch.setattr(config, "CHUNK_MIN_WORDS", 20)
    monkeypatch.setattr(config, "CHUNK_MAX_WORDS", 80)


def test_chunks_start_at_sections(sizes):
    text = "\n".join(["Intro", words(30, "a"), "Setup", words(30, "b"), "Usage", words(30, "c")])
    chunks = chunk_text(text, ["Setup", "Usage"])
    assert [c.heading for c in chunks] == [None, "Setup", "Usage"]
    assert chunks[1].content.startswith("Setup\nb0 ")  # the heading line stays in the chunk
    assert [c.index for c in chunks] == [0, 1, 2]


def test_a_short_section_runs_on_into_the_next(sizes):
    text = "\n".join(["Tiny", words(5, "a"), "Big", words(40, "b")])
    (chunk,) = chunk_text(text, ["Tiny", "Big"])
    assert chunk.heading == "Tiny"  # the section it starts in
    assert "Big" in chunk.content


def test_long_sections_split_at_line_ends(sizes):
    lines = [words(15, f"l{i}_") for i in range(8)]  # 120 words
    chunks = chunk_text("\n".join(["Only", *lines]), ["Only"])
    assert len(chunks) > 1
    assert all(c.heading == "Only" for c in chunks)
    assert all(c.words <= config.CHUNK_MAX_WORDS for c in chunks)
    # no line is cut in two
    assert "\n".join(c.content for c in chunks).split("\n") == ["Only", *lines]


def test_a_line_over_the_max_is_cut(sizes):
    chunks = chunk_text(words(200), [])
    assert all(c.words <= config.CHUNK_MAX_WORDS for c in chunks)
    assert sum(c.words for c in chunks) == 200


def test_a_short_last_chunk_joins_the_one_before(sizes):
    text = "\n".join(["A", words(40, "a"), "B", words(5, "b")])
    (chunk,) = chunk_text(text, ["A", "B"])
    assert chunk.words == 47


def test_headings_match_in_outline_order(sizes):
    # "Usage" appears in the intro before its real heading; only the real one splits
    text = "\n".join(["Usage", words(30, "a"), "Setup", words(30, "b"), "Usage", words(30, "c")])
    chunks = chunk_text(text, ["Setup", "Usage"])
    assert [c.heading for c in chunks] == [None, "Setup", "Usage"]
    assert chunks[0].content.startswith("Usage\na0")


def test_chunk_count_is_capped(sizes, monkeypatch):
    monkeypatch.setattr(config, "CHUNK_MAX_PER_RESOURCE", 3)
    text = "\n".join(words(50, f"p{i}_") for i in range(10))
    assert len(chunk_text(text)) == 3


def test_blank_text_has_no_chunks():
    assert chunk_text("\n\n  \n") == []


# --- ingest against the local DB ----------------------------------------------------------------


class FakeEmbedder:
    """The tutor's build_input() format and a constant vector per call."""

    def __init__(self, model: str = "fake-embedding-1", fail: bool = False):
        self.model = model
        self.fail = fail
        self.calls: list[list[str]] = []

    def build_input(self, chunk, doc_title, domain_name):
        concept = (chunk.get("metadata") or {}).get("concept")
        header = " | ".join(p for p in (doc_title, domain_name, concept) if p)
        return f"{header}\n\n{chunk['content']}"

    def embed(self, texts):
        self.calls.append(texts)
        if self.fail:
            raise RuntimeError("429 quota")
        return [[1.0] + [0.0] * (DIM - 1) for _ in texts]


def page_text(sections: int = 4, section_words: int = 300) -> tuple[str, list[str]]:
    heads = [f"Section {i}" for i in range(sections)]
    body = [line for i, h in enumerate(heads) for line in (h, words(section_words, f"s{i}_"))]
    return "\n".join([words(100, "intro"), *body]), heads


def ingestable(tag: str, n: int = 1):
    c = _candidate(tag, n)
    c.extracted_text, c.outline = page_text()
    return c


async def chunks_of(db, document_id: int) -> list[dict]:
    resp = (
        await db.table("document_chunks")
        .select("id,chunk_index,content,metadata,exam_domain_id,content_hash,embedding_model")
        .eq("document_id", document_id)
        .order("chunk_index")
        .execute()
    )
    return resp.data


async def document(db, document_id: int) -> dict:
    resp = await db.table("documents").select("*").eq("id", document_id).execute()
    return resp.data[0]


async def test_ingest_creates_a_ready_document_with_embedded_chunks(db, domain, cleanup):
    c = ingestable(uuid4().hex[:8])
    cleanup["urls"].append(c.url_canonical)
    ids = await store.upsert_resources(db, [c])
    emb = FakeEmbedder()

    r = await ingest.ingest_resource(db, emb, _input(domain), ids[c.url_canonical], c)

    assert r.ok and r.chunks == r.embedded == len(chunk_text(c.extracted_text, c.outline))
    doc = await document(db, r.document_id)
    assert doc["status"] == "ready"  # searchable by match_document_chunks()
    assert doc["resource_id"] == ids[c.url_canonical]
    assert doc["certification_id"] == domain["certification_id"]
    assert doc["blob_path"] == c.url_canonical and doc["title"] == c.title

    rows = await chunks_of(db, r.document_id)
    assert [x["chunk_index"] for x in rows] == list(range(r.chunks))
    first = rows[1]  # rows[0] is the intro, before the first heading
    assert first["metadata"]["source_url"] == c.url  # what the tutor cites
    assert first["metadata"]["concept"] == "Section 0"
    assert first["metadata"]["resource_id"] == ids[c.url_canonical]
    assert first["exam_domain_id"] == domain["id"]
    assert first["embedding_model"] == emb.model
    # content_hash is the hash of the embedded text, as the tutor's embed_chunks.py computes it
    name = (await db.table("exam_domains").select("name").eq("id", domain["id"]).execute()).data
    text = emb.build_input(first, c.title, name[0]["name"])  # the stored name, not the input's
    assert first["content_hash"] == hashlib.sha256(text.encode()).hexdigest()


async def test_reingesting_an_unchanged_page_embeds_nothing(db, domain, cleanup):
    c = ingestable(uuid4().hex[:8])
    cleanup["urls"].append(c.url_canonical)
    ids = await store.upsert_resources(db, [c])
    emb = FakeEmbedder()
    first = await ingest.ingest_resource(db, emb, _input(domain), ids[c.url_canonical], c)
    before = await chunks_of(db, first.document_id)

    again = await ingest.ingest_resource(db, emb, _input(domain), ids[c.url_canonical], c)

    assert again.document_id == first.document_id
    assert (again.embedded, again.deleted) == (0, 0)
    assert len(emb.calls) == 1  # the first ingest only
    assert await chunks_of(db, first.document_id) == before


async def test_a_changed_page_updates_chunks_in_place(db, domain, cleanup):
    c = ingestable(uuid4().hex[:8])
    cleanup["urls"].append(c.url_canonical)
    ids = await store.upsert_resources(db, [c])
    emb = FakeEmbedder()
    first = await ingest.ingest_resource(db, emb, _input(domain), ids[c.url_canonical], c)
    before = await chunks_of(db, first.document_id)

    # the last section is rewritten and the page loses a section
    text, heads = page_text(sections=3)
    c.extracted_text = text.replace("s2_0 ", "rewritten ")
    c.outline = heads
    r = await ingest.ingest_resource(db, emb, _input(domain), ids[c.url_canonical], c)

    after = await chunks_of(db, first.document_id)
    assert len(after) == r.chunks < len(before)
    assert r.deleted == len(before) - len(after)
    changed = [a for a, b in zip(after, before, strict=False) if a["content"] != b["content"]]
    assert r.embedded == len(changed) >= 1
    assert [a["id"] for a in after] == [b["id"] for b in before[: len(after)]]  # same ids


async def test_a_new_embedding_model_re_embeds(db, domain, cleanup):
    c = ingestable(uuid4().hex[:8])
    cleanup["urls"].append(c.url_canonical)
    ids = await store.upsert_resources(db, [c])
    await ingest.ingest_resource(db, FakeEmbedder("m1"), _input(domain), ids[c.url_canonical], c)
    r = await ingest.ingest_resource(
        db, FakeEmbedder("m2"), _input(domain), ids[c.url_canonical], c
    )
    assert r.embedded == r.chunks


async def test_a_failed_embedding_leaves_the_document_unsearchable(db, domain, cleanup):
    good, bad = ingestable(uuid4().hex[:8], 1), ingestable(uuid4().hex[:8], 2)
    cleanup["urls"] += [good.url_canonical, bad.url_canonical]
    ids = await store.upsert_resources(db, [good, bad])

    class FailsSecond(FakeEmbedder):
        def embed(self, texts):
            self.fail = len(self.calls) == 1
            return super().embed(texts)

    summary = await ingest.ingest_all(db, FailsSecond(), _input(domain), [good, bad], ids)

    assert [r.ok for r in summary.results] == [True, False]
    assert "429 quota" in summary.failed[0].error
    failed_doc = (
        await db.table("documents")
        .select("status")
        .eq("resource_id", ids[bad.url_canonical])
        .execute()
    ).data
    assert failed_doc == [{"status": "processing"}]


async def test_chunks_match_the_tutors_backfill(db, domain, cleanup):
    """What makes ingest the tutor's: its build_input() and embedding model produce the
    content_hash we store, so its scripts/embed_chunks.py finds nothing to re-embed."""
    try:
        emb = ingest.TutorEmbedder()
    except (FileNotFoundError, ImportError) as e:
        pytest.skip(f"tutor repo or [ingest] extra missing: {e}")
    emb._embed = FakeEmbedder().embed  # no Gemini call; the vector values don't matter here
    c = ingestable(uuid4().hex[:8])
    cleanup["urls"].append(c.url_canonical)
    ids = await store.upsert_resources(db, [c])
    r = await ingest.ingest_resource(db, emb, _input(domain), ids[c.url_canonical], c)

    # embed_chunks.py's own check, with names from the DB like it does
    domain_name = (
        await db.table("exam_domains").select("name").eq("id", domain["id"]).execute()
    ).data[0]["name"]
    title = (await document(db, r.document_id))["title"]
    todo = [
        x
        for x in await chunks_of(db, r.document_id)
        if x["content_hash"]
        != hashlib.sha256(emb.build_input(x, title, domain_name).encode()).hexdigest()
        or x["embedding_model"] != emb.model
    ]
    assert todo == []


# --- library lookup and store_selection (6.1, 6.3) ----------------------------------------------


async def test_second_run_is_a_library_hit(db, domain, cleanup, monkeypatch):
    """6.1 → 6.3 on the local DB: the first run stores and ingests its selection and makes it
    the library; the second returns that library without running discovery."""
    level = Level.ADVANCED
    if await store.get_library(db, domain["id"], level, fresh_only=False):
        pytest.skip(f"library for domain {domain['id']}/{level} is not empty; won't touch it")
    input = _input(domain, level)
    tag = uuid4().hex[:8]
    cands = [ingestable(tag, i) for i in range(config.LIBRARY_MIN_RESOURCES)]
    cands[0].resource_type = cands[0].judgement.resource_type = ResourceType.DOCS
    cleanup["urls"].extend(c.url_canonical for c in cands)
    discover_calls = []

    async def fake_discover(input, *, run, **kw):
        discover_calls.append(run.id)
        cleanup["runs"].append(str(run.id))
        run.finish(RunStatus.COMPLETED)
        selected = [
            SelectedResource(candidate=c, rank=i, final_score=1 - i / 10)
            for i, c in enumerate(cands, start=1)
        ]
        return run_mod.RunResult(run=run, selected=selected)

    monkeypatch.setattr(run_mod, "discover", fake_discover)
    emb = FakeEmbedder()

    first = await run_mod.discover_and_store(db, input, embedder=emb)
    assert first.run.status == RunStatus.COMPLETED and first.run.error is None
    assert first.run.stage_counts["ingested"] == len(cands)
    assert first.run.stage_counts["chunks_embedded"] > 0

    second = await run_mod.discover_and_store(db, input, embedder=emb)
    cleanup["runs"].append(str(second.run.id))
    assert second.run.status == RunStatus.LIBRARY_HIT
    assert len(discover_calls) == 1  # no search, query gen or judge on the second run
    assert [e.resource.url_canonical for e in second.library] == [c.url_canonical for c in cands]
    assert all(e.run_id == first.run.id for e in second.library)
    assert (await store.get_run(db, second.run.id)).status == RunStatus.LIBRARY_HIT

    third = await run_mod.discover_and_store(db, input, embedder=emb, refresh=True)
    assert third.run.status == RunStatus.COMPLETED and len(discover_calls) == 2
    assert third.ingest.embedded == 0  # same pages: nothing re-embedded
