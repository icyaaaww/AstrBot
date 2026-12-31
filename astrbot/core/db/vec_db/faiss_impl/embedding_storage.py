from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
import threading
from typing import TYPE_CHECKING

import numpy as np

from astrbot import logger

if TYPE_CHECKING:
    import faiss

# ── Faiss C++ fopen() 在 Windows 上使用 ANSI codepage ──
# Python 传给 Faiss 的路径是 UTF-8 字节，但 Windows fopen 期望 ANSI 编码，
# 导致含非 ASCII 字符的路径（如 C:\Users\中文用户名\...）被解读为乱码而失败。
# 本模块通过"纯 ASCII 临时文件桥接"规避此问题。


def _needs_bridge(path: str) -> bool:
    """判断是否需要 ASCII 临时文件桥接。"""
    return os.name == "nt" and not path.isascii()


def _safe_temp_dir() -> str:
    """返回保证纯 ASCII 且可写的临时目录，用于 Faiss I/O 桥接。

    优先级:
    1. %SystemRoot%\\Temp（Windows 系统临时目录）
    2. tempfile.gettempdir()（当其为纯 ASCII 时）
    3. 非 Windows 平台使用 tempfile.gettempdir()
    """
    if os.name == "nt":
        root = os.environ.get("SystemRoot", r"C:\Windows")
        temp_dir = os.path.join(root, "Temp")
        if (
            temp_dir.isascii()
            and os.path.isdir(temp_dir)
            and os.access(temp_dir, os.W_OK)
        ):
            return temp_dir

        tmp = tempfile.gettempdir()
        if tmp.isascii():
            return tmp

        raise OSError(
            "_safe_temp_dir: 无法找到可写的纯 ASCII 临时目录。"
            f" 检查过 SystemRoot\\Temp={temp_dir}, gettempdir={tmp}"
        )

    return tempfile.gettempdir()


def _make_temp_file(prefix: str) -> str:
    """创建用于 Faiss 桥接的临时文件，返回路径。"""
    safe_dir = _safe_temp_dir()
    fd, path = tempfile.mkstemp(prefix=f"{prefix}_", suffix=".faiss", dir=safe_dir)
    os.close(fd)
    return path


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D float32 matrix without producing NaN for zero vectors."""
    arr = np.array(vectors, dtype=np.float32, copy=True, order="C")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    valid = (norms > 0) & np.isfinite(norms)
    np.divide(arr, norms, out=arr, where=valid)
    return arr


def _normalize_loaded_index(index: faiss.Index, path: str | None) -> faiss.Index:
    """Migrate a legacy unnormalized IndexIDMap(IndexFlatL2) in place without API calls."""
    import faiss

    if index.ntotal == 0:
        return index
    if not (hasattr(index, "id_map") and hasattr(index, "index")):
        return index

    try:
        base = faiss.downcast_index(index.index)
    except Exception:
        base = index.index

    if not hasattr(base, "reconstruct_n"):
        logger.debug(
            "Skipping L2 normalization check for non-reconstructable FAISS index: %s",
            path or "<in-memory>",
        )
        return index

    vectors = base.reconstruct_n(0, index.ntotal)
    norms = np.linalg.norm(vectors, axis=1)
    nonzero = (norms > 0) & np.isfinite(norms)
    if not np.any(nonzero) or np.all(np.abs(norms[nonzero] - 1.0) <= 1e-3):
        return index

    ids = faiss.vector_to_array(index.id_map).copy().astype(np.int64, copy=False)
    normalized = _normalize_vectors(vectors)
    new_index = faiss.IndexIDMap(faiss.IndexFlatL2(index.d))
    new_index.add_with_ids(normalized, ids)

    if path:
        try:
            EmbeddingStorage._write_index(new_index, path)
        except OSError as exc:
            logger.warning(
                "Failed to persist migrated L2-normalized FAISS index %s: %s",
                path,
                exc,
            )

    logger.info(
        "Migrated legacy FAISS index (%d vectors) to L2-normalized vectors: %s",
        index.ntotal,
        path or "<in-memory>",
    )
    return new_index


class EmbeddingStorage:
    def __init__(self, dimension: int, path: str | None = None) -> None:
        try:
            import faiss
        except ImportError:
            raise ImportError(
                "faiss 未安装。请使用 'pip install faiss-cpu' 或 'pip install faiss-gpu' 安装。",
            )
        self.dimension = dimension
        self.path = path
        self._lock = threading.Lock()
        self.index = None
        if path and os.path.exists(path):
            self.index = self._read_index(path)
            self.index = _normalize_loaded_index(self.index, path)
        else:
            if dimension <= 0:
                raise ValueError(
                    f"无效的嵌入向量维度: {dimension}。请检查该知识库使用的 Embedding "
                    "Provider 是否正确配置了 embedding_dimensions。",
                )
            base_index = faiss.IndexFlatL2(dimension)
            self.index = faiss.IndexIDMap(base_index)

    @staticmethod
    def _read_index(path: str) -> faiss.Index:
        """读取 Faiss 索引，兼容含非 ASCII 字符的 Windows 路径。"""
        import faiss

        try:
            return faiss.read_index(path)
        except RuntimeError:
            if not _needs_bridge(path):
                raise

        tmp = _make_temp_file("_faiss_read")
        try:
            shutil.copy2(path, tmp)
            return faiss.read_index(tmp)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    @staticmethod
    def _write_index(index: faiss.Index, path: str) -> None:
        """Atomically save a FAISS index, supporting non-ASCII Windows paths."""
        import faiss

        dirname = os.path.dirname(path) or "."
        os.makedirs(dirname, exist_ok=True)

        fd, stage_tmp = tempfile.mkstemp(
            prefix=".faiss_tmp_", suffix=".faiss", dir=dirname
        )
        os.close(fd)
        try:
            if not _needs_bridge(path):
                faiss.write_index(index, stage_tmp)
            else:
                ascii_tmp = _make_temp_file("_faiss_write")
                try:
                    faiss.write_index(index, ascii_tmp)
                    shutil.copy2(ascii_tmp, stage_tmp)
                finally:
                    if os.path.exists(ascii_tmp):
                        try:
                            os.remove(ascii_tmp)
                        except OSError:
                            pass
            os.replace(stage_tmp, path)
        finally:
            if os.path.exists(stage_tmp):
                try:
                    os.remove(stage_tmp)
                except OSError:
                    pass

    async def insert(self, vector: np.ndarray, id: int) -> None:
        """L2-normalize and insert a single vector without blocking the event loop."""
        assert self.index is not None, "FAISS index is not initialized."
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape[0] != self.dimension:
            raise ValueError(
                f"向量维度不匹配, 期望: {self.dimension}, 实际: {vector.shape[0]}",
            )
        normalized = _normalize_vectors(vector.reshape(1, -1))
        id_array = np.array([id], dtype=np.int64)

        def _add() -> None:
            with self._lock:
                assert self.index is not None
                self.index.add_with_ids(normalized, id_array)

        await asyncio.to_thread(_add)
        await self.save_index()

    async def insert_batch(self, vectors: np.ndarray, ids: list[int]) -> None:
        """L2-normalize and batch-insert vectors without blocking the event loop."""
        assert self.index is not None, "FAISS index is not initialized."
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(vectors.shape) != 2:
            raise ValueError(
                f"向量必须是二维数组, 当前维度: {len(vectors.shape)}",
            )
        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"向量维度不匹配, 期望: {self.dimension}, 实际: {vectors.shape[1]}",
            )
        normalized = _normalize_vectors(vectors)
        id_array = np.array(ids, dtype=np.int64)

        def _add() -> None:
            with self._lock:
                assert self.index is not None
                self.index.add_with_ids(normalized, id_array)

        await asyncio.to_thread(_add)
        await self.save_index()

    async def search(self, vector: np.ndarray, k: int) -> tuple:
        """Search L2-normalized vectors off the event loop.

        Accepts 1D (d,) or 2D (1, d) arrays and flattens to (1, d).
        """
        assert self.index is not None, "FAISS index is not initialized."
        vector = np.asarray(vector, dtype=np.float32).ravel()
        if vector.shape[0] != self.dimension:
            raise ValueError(
                f"向量维度不匹配, 期望: {self.dimension}, 实际: {vector.shape[0]}",
            )
        normalized = _normalize_vectors(vector.reshape(1, -1))

        def _search() -> tuple:
            with self._lock:
                assert self.index is not None
                return self.index.search(normalized, k)

        return await asyncio.to_thread(_search)

    async def delete(self, ids: list[int]) -> None:
        """Delete vectors by ID off the event loop.

        Ignoring RuntimeError keeps removal idempotent when IDs are absent.
        """
        assert self.index is not None, "FAISS index is not initialized."
        id_array = np.array(ids, dtype=np.int64)

        def _remove() -> None:
            with self._lock:
                assert self.index is not None
                try:
                    self.index.remove_ids(id_array)
                except RuntimeError:
                    pass

        await asyncio.to_thread(_remove)
        await self.save_index()

    async def save_index(self) -> None:
        """Persist the index atomically off the event loop."""
        if self.index is None or not self.path:
            return
        path = self.path

        def _save() -> None:
            with self._lock:
                if self.index is None:
                    return
                self._write_index(self.index, path)

        await asyncio.to_thread(_save)
