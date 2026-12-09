from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True, frozen=True)
class CodeChunk:
    id: str
    relative_path: str
    language: str
    symbol: str
    kind: str
    start_line: int
    end_line: int
    content: str
    content_hash: str
    embedding: tuple[float, ...] = field(default_factory=tuple)
    vector_key: int | None = None

    @property
    def citation(self) -> str:
        return f"{self.relative_path}:{self.start_line}-{self.end_line}"


@dataclass(slots=True, frozen=True)
class DiscoveredFile:
    absolute_path: Path
    relative_path: str
    language: str
    size_bytes: int


@dataclass(slots=True, frozen=True)
class SearchHit:
    chunk: CodeChunk
    score: float
    lexical_rank: int | None = None
    vector_rank: int | None = None
    graph_rank: int | None = None
    scoped_call_rank: int | None = None


@dataclass(slots=True, frozen=True)
class SymbolDefinition:
    name: str
    qualified_name: str
    kind: str
    start_line: int
    end_line: int


@dataclass(slots=True, frozen=True)
class SymbolEdge:
    source_qualified_name: str
    target_name: str
    kind: str
    line: int


@dataclass(slots=True)
class IndexStats:
    repository: str
    discovered_files: int = 0
    added_files: int = 0
    changed_files: int = 0
    deleted_files: int = 0
    unchanged_files: int = 0
    indexed_chunks: int = 0
    indexed_symbols: int = 0
    indexed_edges: int = 0
    vector_index_added: int = 0
    vector_index_removed: int = 0
    elapsed_seconds: float = 0.0


@dataclass(slots=True, frozen=True)
class RepositoryRecord:
    id: int
    root_path: str
    embedding_identity: str
    index_version: int
    created_at: str
    updated_at: str
    file_count: int
    chunk_count: int
    symbol_count: int
    edge_count: int
    total_bytes: int
    languages: dict[str, int]

