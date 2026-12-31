import asyncio
from unittest.mock import AsyncMock

import numpy as np
import pytest

from astrbot.core.db.vec_db.faiss_impl.embedding_storage import EmbeddingStorage
from astrbot.core.db.vec_db.faiss_impl.vec_db import FaissVecDB
from astrbot.core.exceptions import KnowledgeBaseUploadError
from astrbot.core.provider.provider import EmbeddingProvider


class DelayedEmbeddingProvider(EmbeddingProvider):
    def __init__(self) -> None:
        super().__init__({}, {})

    async def get_embedding(self, text: str) -> list[float]:
        return [float(text.removeprefix("chunk-"))]

    async def get_embeddings(self, text: list[str]) -> list[list[float]]:
        if text[0] == "chunk-0":
            await asyncio.sleep(0.02)
        return [[float(item.removeprefix("chunk-"))] for item in text]

    def get_dim(self) -> int:
        return 1


@pytest.mark.asyncio
async def test_insert_batch_skips_empty_contents() -> None:
    vec_db = FaissVecDB.__new__(FaissVecDB)
    vec_db.embedding_provider = AsyncMock()
    vec_db.document_storage = AsyncMock()
    vec_db.embedding_storage = AsyncMock()

    result = await FaissVecDB.insert_batch(vec_db, [])

    assert result == []
    vec_db.embedding_provider.get_embeddings_batch.assert_not_awaited()
    vec_db.document_storage.insert_documents_batch.assert_not_awaited()
    vec_db.embedding_storage.insert_batch.assert_not_awaited()


@pytest.mark.asyncio
async def test_insert_batch_raises_friendly_error_for_embedding_count_mismatch() -> (
    None
):
    vec_db = FaissVecDB.__new__(FaissVecDB)
    vec_db.embedding_provider = AsyncMock()
    vec_db.embedding_provider.get_embeddings_batch.return_value = [[0.1, 0.2]]
    vec_db.document_storage = AsyncMock()
    vec_db.embedding_storage = AsyncMock()
    vec_db.embedding_storage.dimension = 2

    with pytest.raises(KnowledgeBaseUploadError) as exc_info:
        await FaissVecDB.insert_batch(
            vec_db,
            contents=["chunk-1", "chunk-2"],
            metadatas=[{}, {}],
            ids=["doc-1", "doc-2"],
        )

    assert "向量化失败" in str(exc_info.value)
    assert "期望 2，实际 1" in str(exc_info.value)
    vec_db.document_storage.insert_documents_batch.assert_not_awaited()
    vec_db.embedding_storage.insert_batch.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("embedding_contents", "expected_embedding_contents"),
    [
        (None, ["chunk one", "chunk two"]),
        (
            ["guide\n\nchunk one", "guide\n\nchunk two"],
            ["guide\n\nchunk one", "guide\n\nchunk two"],
        ),
    ],
)
async def test_insert_batch_uses_embedding_contents_without_changing_storage(
    embedding_contents: list[str] | None,
    expected_embedding_contents: list[str],
) -> None:
    vec_db = FaissVecDB.__new__(FaissVecDB)
    vec_db.embedding_provider = AsyncMock()
    vec_db.embedding_provider.get_embeddings_batch.return_value = [
        [0.1, 0.2],
        [0.3, 0.4],
    ]
    vec_db.document_storage = AsyncMock()
    vec_db.document_storage.insert_documents_batch.return_value = [11, 12]
    vec_db.embedding_storage = AsyncMock()
    vec_db.embedding_storage.dimension = 2

    await FaissVecDB.insert_batch(
        vec_db,
        contents=["chunk one", "chunk two"],
        metadatas=[{}, {}],
        ids=["doc-1", "doc-2"],
        embedding_contents=embedding_contents,
    )

    vec_db.embedding_provider.get_embeddings_batch.assert_awaited_once_with(
        expected_embedding_contents,
        batch_size=32,
        tasks_limit=3,
        max_retries=3,
        progress_callback=None,
    )
    vec_db.document_storage.insert_documents_batch.assert_awaited_once_with(
        ["doc-1", "doc-2"],
        ["chunk one", "chunk two"],
        [{}, {}],
    )


@pytest.mark.asyncio
async def test_insert_batch_rejects_embedding_content_count_mismatch() -> None:
    vec_db = FaissVecDB.__new__(FaissVecDB)
    vec_db.embedding_provider = AsyncMock()
    vec_db.document_storage = AsyncMock()
    vec_db.embedding_storage = AsyncMock()

    with pytest.raises(KnowledgeBaseUploadError) as exc_info:
        await FaissVecDB.insert_batch(
            vec_db,
            contents=["chunk one", "chunk two"],
            metadatas=[{}, {}],
            ids=["doc-1", "doc-2"],
            embedding_contents=["guide\n\nchunk one"],
        )

    assert exc_info.value.stage == "storage"
    assert exc_info.value.details == {
        "expected_contents": 2,
        "actual_embedding_contents": 1,
    }
    vec_db.embedding_provider.get_embeddings_batch.assert_not_awaited()
    vec_db.document_storage.insert_documents_batch.assert_not_awaited()


@pytest.mark.asyncio
async def test_retrieve_does_not_truncate_ranked_ids_at_storage_limit() -> None:
    vec_db = FaissVecDB.__new__(FaissVecDB)
    vec_db.embedding_provider = AsyncMock()
    vec_db.embedding_provider.get_embedding.return_value = [0.1]
    vec_db.embedding_storage = AsyncMock()

    # The closest document has the highest id, so an unordered limit applied
    # to the id lookup would drop it before the ranked order is restored.
    ranked_ids = [101] + list(range(1, 101))
    vec_db.embedding_storage.search.return_value = (
        np.zeros((1, len(ranked_ids))),
        np.array([ranked_ids]),
    )

    async def get_documents(
        metadata_filters: dict,
        ids: list[int] | None = None,
        offset: int | None = 0,
        limit: int | None = 100,
    ) -> list[dict]:
        docs = [
            {"id": doc_id, "text": f"doc-{doc_id}"}
            for doc_id in sorted(ids if ids is not None else [])
            if doc_id != -1
        ]
        return docs if limit is None else docs[:limit]

    vec_db.document_storage = AsyncMock()
    vec_db.document_storage.get_documents.side_effect = get_documents

    results = await FaissVecDB.retrieve(
        vec_db,
        "query",
        k=1,
        fetch_k=len(ranked_ids),
        metadata_filters={"manual": "sports"},
    )

    vec_db.embedding_storage.search.assert_awaited_once()
    assert vec_db.embedding_storage.search.await_args.kwargs["k"] == len(ranked_ids)
    assert results[0].data["id"] == 101
    call_kwargs = vec_db.document_storage.get_documents.await_args.kwargs
    assert call_kwargs["limit"] is None
    assert list(call_kwargs["ids"]) == ranked_ids


def test_embedding_storage_rejects_zero_dimension_for_a_fresh_index(tmp_path) -> None:
    with pytest.raises(ValueError, match="无效的嵌入向量维度"):
        EmbeddingStorage(0, str(tmp_path / "index.faiss"))


def test_embedding_storage_rejects_negative_dimension_for_a_fresh_index() -> None:
    with pytest.raises(ValueError, match="无效的嵌入向量维度"):
        EmbeddingStorage(-1)


def test_embedding_storage_accepts_a_valid_dimension_for_a_fresh_index() -> None:
    storage = EmbeddingStorage(4)

    assert storage.index.d == 4


@pytest.mark.asyncio
async def test_get_embeddings_batch_preserves_input_order_when_batches_finish_out_of_order():
    second_batch_finished = asyncio.Event()
    completion_order: list[str] = []

    class OutOfOrderEmbeddingProvider(DelayedEmbeddingProvider):
        async def get_embeddings(self, text: list[str]) -> list[list[float]]:
            if text[0] == "chunk-0":
                await asyncio.wait_for(second_batch_finished.wait(), timeout=5)
            embeddings = [await self.get_embedding(item) for item in text]
            completion_order.append(text[0])
            if text[0] == "chunk-2":
                second_batch_finished.set()
            return embeddings

    provider = OutOfOrderEmbeddingProvider()
    embeddings = await provider.get_embeddings_batch(
        ["chunk-0", "chunk-1", "chunk-2", "chunk-3"],
        batch_size=2,
        tasks_limit=2,
        max_retries=1,
    )

    assert completion_order == ["chunk-2", "chunk-0"]
    assert embeddings == [[0.0], [1.0], [2.0], [3.0]]


@pytest.mark.asyncio
async def test_embedding_storage_normalizes_unnormalized_vectors_for_cosine_ranking(
    tmp_path,
) -> None:
    index_path = tmp_path / "index.faiss"
    storage = EmbeddingStorage(2, str(index_path))

    # id=10 is aligned with the query direction (cosine=1.0) but has norm 10.0.
    # id=20 has a smaller norm (0.2) and points away (cosine~0.0).
    # Without L2 normalization, IndexFlatL2 wrongly ranks id=20 ahead of id=10.
    await storage.insert_batch(
        np.array([[10.0, 0.0], [0.0, 0.2]], dtype=np.float32),
        [10, 20],
    )

    distances, indices = await storage.search(
        np.array([5.0, 0.0], dtype=np.float32), k=2
    )
    sims = np.clip(1.0 - (distances[0] / 2.0), -1.0, 1.0)

    assert list(indices[0]) == [10, 20]
    assert sims[0] == pytest.approx(1.0, abs=1e-5)
    assert sims[1] == pytest.approx(0.0, abs=1e-5)
    assert list(tmp_path.glob(".faiss_tmp_*")) == []


@pytest.mark.asyncio
async def test_embedding_storage_handles_zero_vectors_without_nan(tmp_path) -> None:
    storage = EmbeddingStorage(3, str(tmp_path / "index.faiss"))
    await storage.insert(np.array([0.0, 0.0, 0.0], dtype=np.float32), 7)

    distances, indices = await storage.search(
        np.array([0.0, 0.0, 0.0], dtype=np.float32), k=1
    )

    assert int(indices[0][0]) == 7
    assert np.isfinite(distances[0][0])


@pytest.mark.asyncio
async def test_embedding_storage_migrates_legacy_unnormalized_index_on_load(
    tmp_path,
) -> None:
    import faiss

    index_path = tmp_path / "legacy.faiss"
    legacy_index = faiss.IndexIDMap(faiss.IndexFlatL2(2))
    legacy_index.add_with_ids(
        np.array([[10.0, 0.0], [0.0, 0.2]], dtype=np.float32),
        np.array([101, 202], dtype=np.int64),
    )
    faiss.write_index(legacy_index, str(index_path))

    migrated = EmbeddingStorage(2, str(index_path))
    distances, indices = await migrated.search(
        np.array([3.0, 0.0], dtype=np.float32), k=2
    )
    sims = np.clip(1.0 - (distances[0] / 2.0), -1.0, 1.0)

    assert list(indices[0]) == [101, 202]
    assert sims[0] == pytest.approx(1.0, abs=1e-5)
    assert sims[1] == pytest.approx(0.0, abs=1e-5)
    assert list(tmp_path.glob(".faiss_tmp_*")) == []

    # Verify the migrated index persisted to disk with unit norms.
    reloaded = faiss.read_index(str(index_path))
    vectors = faiss.downcast_index(reloaded.index).reconstruct_n(0, reloaded.ntotal)
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


@pytest.mark.asyncio
async def test_faiss_vec_db_retrieve_reuses_precomputed_query_embedding() -> None:
    vec_db = FaissVecDB.__new__(FaissVecDB)
    vec_db.embedding_provider = AsyncMock()
    vec_db.embedding_storage = AsyncMock()
    vec_db.embedding_storage.search.return_value = (
        np.array([[-0.0001, 2.0]], dtype=np.float32),
        np.array([[1, 2]], dtype=np.int64),
    )
    vec_db.document_storage = AsyncMock()
    vec_db.document_storage.get_documents.return_value = [
        {"id": 1, "text": "doc-1"},
        {"id": 2, "text": "doc-2"},
    ]

    results = await FaissVecDB.retrieve(
        vec_db,
        "query",
        top_k=2,
        query_embedding=[1.0, 0.0],
    )

    vec_db.embedding_provider.get_embedding.assert_not_awaited()
    assert [r.data["id"] for r in results] == [1, 2]
    assert results[0].similarity == pytest.approx(1.0)
    assert results[1].similarity == pytest.approx(0.0)
