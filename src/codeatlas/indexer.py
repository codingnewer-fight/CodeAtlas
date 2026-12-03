from __future__ import annotations

import hashlib
import time
from dataclasses import replace
from pathlib import Path

from codeatlas.ann import PersistentVectorIndex
from codeatlas.chunking import chunk_source
from codeatlas.discovery import discover_files
from codeatlas.embeddings import Embedder
from codeatlas.models import CodeChunk, IndexStats
from codeatlas.storage import Storage
from codeatlas.symbols import ParsedStructure, analyze_source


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

    def index(self, repository: Path) -> IndexStats:
        started = time.perf_counter()
        repository = repository.resolve()
        repository_id = self.storage.ensure_repository(str(repository), self.embedder.identity)
        existing = self.storage.indexed_files(repository_id)
        discovered = discover_files(repository)
        current_paths = {item.relative_path for item in discovered}
        stats = IndexStats(repository=str(repository), discovered_files=len(discovered))

        for deleted_path in sorted(set(existing) - current_paths):
            self.storage.delete_file(repository_id, deleted_path)
            stats.deleted_files += 1

        for item in discovered:
            raw = item.absolute_path.read_bytes()
            content_hash = hashlib.sha256(raw).hexdigest()
            if existing.get(item.relative_path) == content_hash:
                stats.unchanged_files += 1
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
            chunks = self._attach_embeddings(chunks)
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
            stats.indexed_chunks += len(chunks)
            stats.indexed_symbols += len(structure.definitions)
            stats.indexed_edges += len(structure.edges)
            if item.relative_path in existing:
                stats.changed_files += 1
            else:
                stats.added_files += 1

        if self.vector_index is not None and (
            stats.added_files
            or stats.changed_files
            or stats.deleted_files
            or not self.vector_index.exists(repository_id)
        ):
            vector_stats = self.vector_index.sync(
                repository_id, self.storage.all_chunks(repository_id)
            )
            stats.vector_index_added = vector_stats.added
            stats.vector_index_removed = vector_stats.removed
        stats.elapsed_seconds = time.perf_counter() - started
        return stats

    def _attach_embeddings(self, chunks: list[CodeChunk]) -> list[CodeChunk]:
        result: list[CodeChunk] = []
        for offset in range(0, len(chunks), self.embedding_batch_size):
            batch = chunks[offset : offset + self.embedding_batch_size]
            texts = [
                f"path: {chunk.relative_path}\nsymbol: {chunk.symbol}\n{chunk.content}"
                for chunk in batch
            ]
            vectors = self.embedder.embed(texts)
            if len(vectors) != len(batch):
                raise RuntimeError("Embedding provider returned an unexpected number of vectors")
            result.extend(
                replace(chunk, embedding=vector)
                for chunk, vector in zip(batch, vectors, strict=True)
            )
        return result

