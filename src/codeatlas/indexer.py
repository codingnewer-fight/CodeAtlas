from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from codeatlas.ann import PersistentVectorIndex
from codeatlas.chunking import chunk_source
from codeatlas.discovery import discover_files
from codeatlas.embeddings import Embedder
from codeatlas.models import CodeChunk, IndexStats
from codeatlas.storage import Storage
from codeatlas.symbols import ParsedStructure, analyze_source


@dataclass(slots=True, frozen=True)
class IndexProgress:
    phase: str
    discovered_files: int
    processed_files: int
    current_file: str | None
    stats: IndexStats


class IndexingCancelled(RuntimeError):
    def __init__(self, stats: IndexStats) -> None:
        super().__init__("Repository indexing was cancelled")
        self.stats = stats


class _CancellationSignal(Exception):
    pass


class RepositoryIndexer:
    def __init__(
        self,
        storage: Storage,
        embedder: Embedder,
        *,
        embedding_batch_size: int = 64,
        vector_index: PersistentVectorIndex | None = None,
    ) -> None:
        self.storage = storage
        self.embedder = embedder
        self.embedding_batch_size = embedding_batch_size
        self.vector_index = vector_index

    def index(
        self,
        repository: Path,
        *,
        progress: Callable[[IndexProgress], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> IndexStats:
        started = time.perf_counter()
        repository = repository.resolve()
        stats = IndexStats(repository=str(repository))
        repository_id: int | None = None
        mutated = False
        processed_files = 0

        def emit(phase: str, current_file: str | None = None) -> None:
            if progress is not None:
                progress(
                    IndexProgress(
                        phase=phase,
                        discovered_files=stats.discovered_files,
                        processed_files=processed_files,
                        current_file=current_file,
                        stats=replace(stats),
                    )
                )

        def check_cancelled() -> None:
            if should_cancel is not None and should_cancel():
                raise _CancellationSignal

        try:
            emit("discovering")
            check_cancelled()
            repository_id = self.storage.ensure_repository(
                str(repository), self.embedder.identity
            )
            existing = self.storage.indexed_files(repository_id)
            discovered = discover_files(repository)
            stats.discovered_files = len(discovered)
            current_paths = {item.relative_path for item in discovered}
            emit("indexing")

            for deleted_path in sorted(set(existing) - current_paths):
                check_cancelled()
                self.storage.delete_file(repository_id, deleted_path)
                mutated = True
                stats.deleted_files += 1
                emit("deleting", deleted_path)

            for item in discovered:
                check_cancelled()
                emit("indexing", item.relative_path)
                raw = item.absolute_path.read_bytes()
                content_hash = hashlib.sha256(raw).hexdigest()
                if existing.get(item.relative_path) == content_hash:
                    stats.unchanged_files += 1
                    processed_files += 1
                    emit("indexing", item.relative_path)
                    continue
                source = raw.decode("utf-8", errors="replace")
                try:
                    structure = analyze_source(source, item.language)
                except (ImportError, ValueError):
                    structure = ParsedStructure(definitions=(), edges=())
                chunks = chunk_source(
                    source,
                    relative_path=item.relative_path,
                    language=item.language,
                    structure=structure,
                )
                chunks = self._attach_embeddings(chunks, should_cancel=should_cancel)
                check_cancelled()
                self.storage.replace_file(
                    repository_id=repository_id,
                    relative_path=item.relative_path,
                    language=item.language,
                    content_hash=content_hash,
                    size_bytes=item.size_bytes,
                    chunks=chunks,
                    definitions=structure.definitions,
                    edges=structure.edges,
                )
                mutated = True
                stats.indexed_chunks += len(chunks)
                stats.indexed_symbols += len(structure.definitions)
                stats.indexed_edges += len(structure.edges)
                if item.relative_path in existing:
                    stats.changed_files += 1
                else:
                    stats.added_files += 1
                processed_files += 1
                emit("indexing", item.relative_path)

            check_cancelled()
            if self.vector_index is not None and (
                mutated or not self.vector_index.exists(repository_id)
            ):
                emit("vector_sync")
                vector_stats = self.vector_index.sync(
                    repository_id, self.storage.all_chunks(repository_id)
                )
                stats.vector_index_added = vector_stats.added
                stats.vector_index_removed = vector_stats.removed
            stats.elapsed_seconds = time.perf_counter() - started
            emit("completed")
            return stats
        except _CancellationSignal as error:
            stats.elapsed_seconds = time.perf_counter() - started
            if mutated and self.vector_index is not None and repository_id is not None:
                self.vector_index.invalidate(repository_id)
            emit("cancelled")
            raise IndexingCancelled(replace(stats)) from error
        except Exception:
            stats.elapsed_seconds = time.perf_counter() - started
            if mutated and self.vector_index is not None and repository_id is not None:
                self.vector_index.invalidate(repository_id)
            emit("failed")
            raise

    def _attach_embeddings(
        self,
        chunks: list[CodeChunk],
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> list[CodeChunk]:
        result: list[CodeChunk] = []
        for offset in range(0, len(chunks), self.embedding_batch_size):
            if should_cancel is not None and should_cancel():
                raise _CancellationSignal
            batch = chunks[offset : offset + self.embedding_batch_size]
            texts = [
                f"path: {chunk.relative_path}\nsymbol: {chunk.symbol}\n{chunk.content}"
                for chunk in batch
            ]
            vectors = self.embedder.embed(texts)
            if should_cancel is not None and should_cancel():
                raise _CancellationSignal
            if len(vectors) != len(batch):
                raise RuntimeError("Embedding provider returned an unexpected number of vectors")
            result.extend(
                replace(chunk, embedding=vector)
                for chunk, vector in zip(batch, vectors, strict=True)
            )
        return result

