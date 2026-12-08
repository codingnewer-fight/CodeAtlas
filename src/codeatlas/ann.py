from __future__ import annotations

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from usearch.index import Index

from codeatlas.models import CodeChunk

MAX_VECTOR_KEY = (1 << 63) - 1


def vector_key_for(chunk_id: str) -> int:
    """Map a SHA-256 chunk ID into SQLite/USearch's positive 63-bit key space."""
    key = int(chunk_id[:16], 16) & MAX_VECTOR_KEY
    return key or 1


@dataclass(slots=True, frozen=True)
class VectorSyncStats:
    added: int = 0
    removed: int = 0
    total: int = 0


class PersistentVectorIndex:
    _cache_lock = threading.RLock()
    _search_cache: OrderedDict[Path, tuple[tuple[int, int], Index]] = OrderedDict()
    _cache_capacity = 4

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, repository_id: int) -> Path:
        return self.directory / f"repository-{repository_id}.usearch"

    def exists(self, repository_id: int) -> bool:
        return self.path_for(repository_id).is_file()

    def invalidate(self, repository_id: int) -> None:
        """Remove a stale ANN snapshot so retrieval falls back to exact search."""
        path = self.path_for(repository_id)
        with self._cache_lock:
            self._search_cache.pop(path, None)
        if path.exists():
            path.unlink()

    def sync(self, repository_id: int, chunks: list[CodeChunk]) -> VectorSyncStats:
        path = self.path_for(repository_id)
        indexed_chunks = [chunk for chunk in chunks if chunk.embedding]
        if not indexed_chunks:
            with self._cache_lock:
                self._search_cache.pop(path, None)
            if path.exists():
                path.unlink()
            return VectorSyncStats()

        dimensions = len(indexed_chunks[0].embedding)
        if any(len(chunk.embedding) != dimensions for chunk in indexed_chunks):
            raise ValueError("Cannot build an ANN index from mixed embedding dimensions")

        index = self._load_or_create(path, dimensions)
        desired = {
            chunk.vector_key
            if chunk.vector_key is not None
            else vector_key_for(chunk.id): chunk
            for chunk in indexed_chunks
        }
        if len(desired) != len(indexed_chunks):
            raise ValueError("Vector key collision detected; rebuild with a wider key mapping")

        existing = set(index.keys)
        desired_keys = set(desired)
        removed_keys = sorted(existing - desired_keys)
        added_keys = sorted(desired_keys - existing)

        for key in removed_keys:
            index.remove(key)
        if added_keys:
            vectors = np.asarray(
                [desired[key].embedding for key in added_keys],
                dtype=np.float32,
            )
            index.add(np.asarray(added_keys, dtype=np.uint64), vectors)

        temporary = path.with_suffix(".tmp.usearch")
        temporary.write_bytes(index.save())
        os.replace(temporary, path)
        with self._cache_lock:
            self._search_cache.pop(path, None)
        return VectorSyncStats(
            added=len(added_keys),
            removed=len(removed_keys),
            total=len(desired_keys),
        )

    def search(self, repository_id: int, vector: tuple[float, ...], limit: int) -> list[int]:
        path = self.path_for(repository_id)
        if not path.exists() or not vector or limit <= 0:
            return []
        index = self._cached_index(path)
        if index.ndim != len(vector):
            raise ValueError(
                f"ANN dimension mismatch: index={index.ndim}, query={len(vector)}"
            )
        matches = index.search(np.asarray(vector, dtype=np.float32), min(limit, len(index)))
        return [int(key) for key in matches.keys]

    @classmethod
    def _cached_index(cls, path: Path) -> Index:
        with cls._cache_lock:
            stat = path.stat()
            version = (stat.st_mtime_ns, stat.st_size)
            cached = cls._search_cache.get(path)
            if cached is not None and cached[0] == version:
                cls._search_cache.move_to_end(path)
                return cached[1]
            index = Index.restore(bytearray(path.read_bytes()))
            cls._search_cache[path] = (version, index)
            cls._search_cache.move_to_end(path)
            while len(cls._search_cache) > cls._cache_capacity:
                cls._search_cache.popitem(last=False)
            return index

    @staticmethod
    def _load_or_create(path: Path, dimensions: int) -> Index:
        if path.exists():
            index = Index.restore(bytearray(path.read_bytes()))
            if index.ndim == dimensions:
                return index
        return Index(ndim=dimensions, metric="cos", dtype="f32")
