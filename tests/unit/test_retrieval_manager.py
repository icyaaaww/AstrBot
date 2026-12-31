"""Unit tests for RetrievalManager embedding deduplication and concurrency."""

import asyncio
import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from astrbot.core.db.vec_db.base import Result
from astrbot.core.knowledge_base.retrieval.rank_fusion import RankFusion
from astrbot.core.knowledge_base.retrieval.sparse_retriever import SparseResult


@pytest.fixture
def retrieval_manager_cls():
    """Import RetrievalManager with ProviderManager stubbed to avoid cycles."""
    original_module = sys.modules.get("astrbot.core.provider.manager")
    stub_module = types.ModuleType("astrbot.core.provider.manager")

    class ProviderManager: ...

    stub_module.ProviderManager = ProviderManager
    sys.modules["astrbot.core.provider.manager"] = stub_module
    try:
        from astrbot.core.knowledge_base.retrieval.manager import RetrievalManager

        yield RetrievalManager
    finally:
        if original_module is not None:
            sys.modules["astrbot.core.provider.manager"] = original_module
        else:
            sys.modules.pop("astrbot.core.provider.manager", None)


class _FakeDedupVecDB:
    def __init__(self, embedding_provider, hits: list[Result]) -> None:
        self.embedding_provider = embedding_provider
        self._hits = hits
        self.retrieve_calls: list[dict] = []

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        fetch_k: int = 20,
        rerank: bool = False,
        metadata_filters: dict | None = None,
        *,
        query_embedding=None,
    ) -> list[Result]:
        self.retrieve_calls.append(
            {
                "query": query,
                "top_k": top_k,
                "fetch_k": fetch_k,
                "rerank": rerank,
                "metadata_filters": metadata_filters,
                "query_embedding": query_embedding,
            }
        )
        return list(self._hits)


def _make_helper(kb_id: str, vec_db, *, kb_name: str = "KB"):
    kb = SimpleNamespace(
        kb_id=kb_id,
        kb_name=kb_name,
        top_k_dense=5,
        top_k_sparse=5,
        top_m_final=5,
        rerank_provider_id=None,
    )
    helper = SimpleNamespace(kb=kb, vec_db=vec_db, get_rp=AsyncMock(return_value=None))
    return helper


def _make_result(chunk_id: str, kb_id: str, doc_id: str, sim: float) -> Result:
    return Result(
        similarity=sim,
        data={
            "doc_id": chunk_id,
            "text": f"content-{chunk_id}",
            "metadata": json.dumps(
                {"kb_id": kb_id, "kb_doc_id": doc_id, "chunk_index": 0}
            ),
        },
    )


def _make_kb_db(docs: dict[str, tuple[str, str]]):
    db = MagicMock()
    db.get_documents_with_metadata_batch = AsyncMock(
        return_value={
            doc_id: {
                "document": SimpleNamespace(doc_name=doc_name),
                "knowledge_base": SimpleNamespace(kb_name=kb_name),
            }
            for doc_id, (doc_name, kb_name) in docs.items()
        }
    )
    return db


@pytest.mark.asyncio
async def test_multi_kb_shared_embedding_provider_computes_query_embedding_once(
    retrieval_manager_cls,
) -> None:
    shared_provider = MagicMock()
    shared_provider.get_embedding = AsyncMock(return_value=[0.6, 0.8])

    vec_db_1 = _FakeDedupVecDB(
        shared_provider, [_make_result("c1", "kb-1", "d1", 0.95)]
    )
    vec_db_2 = _FakeDedupVecDB(
        shared_provider, [_make_result("c2", "kb-2", "d2", 0.85)]
    )
    kb_db = _make_kb_db({"d1": ("doc1.md", "KB1"), "d2": ("doc2.md", "KB2")})

    sparse = MagicMock()
    sparse.retrieve = AsyncMock(return_value=[])
    manager = retrieval_manager_cls(sparse, RankFusion(kb_db), kb_db)

    helpers = {
        "kb-1": _make_helper("kb-1", vec_db_1, kb_name="KB1"),
        "kb-2": _make_helper("kb-2", vec_db_2, kb_name="KB2"),
    }
    results = await manager.retrieve("hello", ["kb-1", "kb-2"], helpers)

    shared_provider.get_embedding.assert_awaited_once_with("hello")
    assert vec_db_1.retrieve_calls[0]["query_embedding"] == [0.6, 0.8]
    assert vec_db_2.retrieve_calls[0]["query_embedding"] == [0.6, 0.8]
    assert [r.chunk_id for r in results] == ["c1", "c2"]


@pytest.mark.asyncio
async def test_dense_and_sparse_retrieval_run_concurrently(
    retrieval_manager_cls,
) -> None:
    dense_started = asyncio.Event()
    sparse_started = asyncio.Event()

    shared_provider = MagicMock()
    shared_provider.get_embedding = AsyncMock(return_value=[1.0, 0.0])
    vec_db = _FakeDedupVecDB(shared_provider, [_make_result("c1", "kb-1", "d1", 0.9)])
    orig_retrieve = vec_db.retrieve

    async def waiting_dense_retrieve(*args, **kwargs):
        dense_started.set()
        await asyncio.wait_for(sparse_started.wait(), timeout=2.0)
        return await orig_retrieve(*args, **kwargs)

    vec_db.retrieve = waiting_dense_retrieve

    async def waiting_sparse_retrieve(**kwargs):
        sparse_started.set()
        await asyncio.wait_for(dense_started.wait(), timeout=2.0)
        return [
            SparseResult(
                chunk_index=0,
                chunk_id="c1",
                doc_id="d1",
                kb_id="kb-1",
                content="content-c1",
                score=5.0,
                rank=1,
            )
        ]

    kb_db = _make_kb_db({"d1": ("doc1.md", "KB1")})
    sparse = MagicMock()
    sparse.retrieve = AsyncMock(side_effect=waiting_sparse_retrieve)
    manager = retrieval_manager_cls(sparse, RankFusion(kb_db), kb_db)

    results = await manager.retrieve(
        "hello", ["kb-1"], {"kb-1": _make_helper("kb-1", vec_db)}
    )

    assert [r.chunk_id for r in results] == ["c1"]


@pytest.mark.asyncio
async def test_failed_embedding_provider_group_does_not_abort_other_sources(
    retrieval_manager_cls,
) -> None:
    failing_provider = MagicMock()
    failing_provider.get_embedding = AsyncMock(side_effect=RuntimeError("embed down"))
    healthy_provider = MagicMock()
    healthy_provider.get_embedding = AsyncMock(return_value=[1.0, 0.0])

    vec_db_fail_1 = _FakeDedupVecDB(failing_provider, [])
    vec_db_fail_2 = _FakeDedupVecDB(failing_provider, [])
    vec_db_ok = _FakeDedupVecDB(
        healthy_provider, [_make_result("ok-dense", "kb-ok", "d-ok", 0.92)]
    )

    kb_db = _make_kb_db(
        {
            "d-ok": ("ok.md", "KB-OK"),
            "d-sparse": ("sparse.md", "KB-FAIL-1"),
        }
    )
    sparse = MagicMock()
    sparse.retrieve = AsyncMock(
        return_value=[
            SparseResult(
                chunk_index=0,
                chunk_id="ok-sparse",
                doc_id="d-sparse",
                kb_id="kb-f1",
                content="sparse fallback hit",
                score=4.0,
                rank=1,
            )
        ]
    )
    manager = retrieval_manager_cls(sparse, RankFusion(kb_db), kb_db)
    helpers = {
        "kb-f1": _make_helper("kb-f1", vec_db_fail_1, kb_name="KB-FAIL-1"),
        "kb-f2": _make_helper("kb-f2", vec_db_fail_2, kb_name="KB-FAIL-2"),
        "kb-ok": _make_helper("kb-ok", vec_db_ok, kb_name="KB-OK"),
    }

    results = await manager.retrieve("hello", ["kb-f1", "kb-f2", "kb-ok"], helpers)

    failing_provider.get_embedding.assert_awaited_once_with("hello")
    assert {r.chunk_id for r in results} == {"ok-dense", "ok-sparse"}
