import sqlite3

import pytest

from astrbot.core.db.vec_db.faiss_impl.document_storage import DocumentStorage


@pytest.mark.asyncio
async def test_document_storage_fts_insert_search_and_delete(tmp_path):
    storage = DocumentStorage(str(tmp_path / "doc.db"))
    await storage.initialize()

    assert storage.fts5_available is True

    await storage.insert_documents_batch(
        doc_ids=["chunk-1", "chunk-2"],
        texts=["AstrBot 知识库召回性能优化", "FAISS 向量检索"],
        metadatas=[
            {"kb_doc_id": "doc-1", "kb_id": "kb-1", "chunk_index": 0},
            {"kb_doc_id": "doc-1", "kb_id": "kb-1", "chunk_index": 1},
        ],
    )

    results = await storage.search_sparse(["知识库"], limit=10)

    assert results is not None
    assert [result["doc_id"] for result in results] == ["chunk-1"]

    await storage.delete_document_by_doc_id("chunk-1")
    results = await storage.search_sparse(["知识库"], limit=10)

    assert results == []

    await storage.close()


@pytest.mark.asyncio
async def test_document_storage_fts_rebuilds_existing_documents(tmp_path):
    storage = DocumentStorage(str(tmp_path / "doc.db"))
    await storage.initialize()

    storage.fts5_available = False
    await storage.insert_document(
        doc_id="legacy-chunk",
        text="legacy 知识库 文本",
        metadata={"kb_doc_id": "doc-1", "kb_id": "kb-1", "chunk_index": 0},
    )

    storage.fts5_available = True
    storage._fts_index_ready = False

    results = await storage.search_sparse(["知识库"], limit=10)

    assert results is not None
    assert [result["doc_id"] for result in results] == ["legacy-chunk"]

    await storage.close()


@pytest.mark.asyncio
async def test_document_storage_fts_delete_skips_missing_fts_row(tmp_path):
    storage = DocumentStorage(str(tmp_path / "doc.db"))
    await storage.initialize()

    storage.fts5_available = False
    await storage.insert_document(
        doc_id="legacy-chunk",
        text="legacy 知识库 文本",
        metadata={"kb_doc_id": "doc-1", "kb_id": "kb-1", "chunk_index": 0},
    )

    storage.fts5_available = True
    await storage.delete_document_by_doc_id("legacy-chunk")

    assert await storage.get_document_by_doc_id("legacy-chunk") is None

    await storage.close()


@pytest.mark.asyncio
async def test_document_storage_fts_recovers_from_legacy_non_fts_table(tmp_path):
    db_path = tmp_path / "doc.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE documents_fts (rowid INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()

    storage = DocumentStorage(str(db_path))
    await storage.initialize()

    assert storage.fts5_available is True

    await storage.insert_document(
        doc_id="legacy-fix",
        text="legacy fts recovery text",
        metadata={"kb_doc_id": "doc-1", "kb_id": "kb-1", "chunk_index": 0},
    )
    results = await storage.search_sparse(["legacy"], limit=10)

    assert results is not None
    assert [result["doc_id"] for result in results] == ["legacy-fix"]

    await storage.close()


@pytest.mark.asyncio
async def test_document_storage_fts_keeps_enabled_on_transient_error(
    tmp_path, monkeypatch
):
    storage = DocumentStorage(str(tmp_path / "doc.db"))
    await storage.initialize()
    await storage.insert_document(
        doc_id="chunk-1",
        text="AstrBot FTS transient recovery",
        metadata={"kb_doc_id": "doc-1", "kb_id": "kb-1", "chunk_index": 0},
    )
    storage._fts_index_ready = True

    original_get_session = storage.get_session
    fail_once = True

    class TransientErrorSession:
        def __init__(self, inner):
            self._inner = inner

        async def execute(self, *args, **kwargs):
            raise RuntimeError("sqlite3.OperationalError: database is locked")

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def flaky_session():
        nonlocal fail_once
        if fail_once:
            fail_once = False
            yield TransientErrorSession(None)
            return
        async with original_get_session() as session:
            yield session

    monkeypatch.setattr(storage, "get_session", flaky_session)

    first = await storage.search_sparse(["AstrBot"], limit=5)
    assert first is None
    assert storage.fts5_available is True

    second = await storage.search_sparse(["AstrBot"], limit=5)
    assert second is not None
    assert [row["doc_id"] for row in second] == ["chunk-1"]

    await storage.close()


@pytest.mark.asyncio
async def test_document_storage_fts_disables_on_permanent_error(tmp_path, monkeypatch):
    storage = DocumentStorage(str(tmp_path / "doc.db"))
    await storage.initialize()
    storage._fts_index_ready = True

    from contextlib import asynccontextmanager

    class MissingTableSession:
        async def execute(self, *args, **kwargs):
            raise RuntimeError("no such table: documents_fts")

    @asynccontextmanager
    async def broken_session():
        yield MissingTableSession()

    monkeypatch.setattr(storage, "get_session", broken_session)

    result = await storage.search_sparse(["AstrBot"], limit=5)
    assert result is None
    assert storage.fts5_available is False

    await storage.close()
