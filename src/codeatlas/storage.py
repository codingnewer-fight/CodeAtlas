from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from codeatlas.models import CodeChunk
from codeatlas.text import fts_query, lexical_document

SCHEMA = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS repositories (
    id INTEGER PRIMARY KEY,
    root_path TEXT NOT NULL UNIQUE,
    embedding_identity TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    repository_id INTEGER NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    relative_path TEXT NOT NULL,
    language TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(repository_id, relative_path)
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    repository_id INTEGER NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    relative_path TEXT NOT NULL,
    language TEXT NOT NULL,
    symbol TEXT NOT NULL,
    kind TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    embedding_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_files_repository ON files(repository_id);
CREATE INDEX IF NOT EXISTS idx_chunks_repository ON chunks(repository_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    repository_id UNINDEXED,
    path,
    symbol,
    content,
    tokenize='unicode61 remove_diacritics 2'
);
"""


class Storage:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def ensure_repository(self, root_path: str, embedding_identity: str) -> int:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT id, embedding_identity FROM repositories WHERE root_path = ?",
                (root_path,),
            ).fetchone()
            if row is None:
                cursor = connection.execute(
                    "INSERT INTO repositories(root_path, embedding_identity) VALUES (?, ?)",
                    (root_path, embedding_identity),
                )
                return int(cursor.lastrowid)
            if row["embedding_identity"] != embedding_identity:
                raise ValueError(
                    "Embedding configuration changed. Rebuild the repository index or use "
                    "a separate "
                    "CODEATLAS_STATE_DIR."
                )
            connection.execute(
                "UPDATE repositories SET updated_at = CURRENT_TIMESTAMP WHERE id = ?", (row["id"],)
            )
            return int(row["id"])

    def repository_id(self, root_path: str) -> int:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT id FROM repositories WHERE root_path = ?", (root_path,)
            ).fetchone()
        if row is None:
            raise ValueError(f"Repository has not been indexed: {root_path}")
        return int(row["id"])

    def indexed_files(self, repository_id: int) -> dict[str, str]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT relative_path, content_hash FROM files WHERE repository_id = ?",
                (repository_id,),
            ).fetchall()
        return {str(row["relative_path"]): str(row["content_hash"]) for row in rows}

    def delete_file(self, repository_id: int, relative_path: str) -> None:
        with self.connect() as connection:
            chunk_rows = connection.execute(
                "SELECT id FROM chunks WHERE repository_id = ? AND relative_path = ?",
                (repository_id, relative_path),
            ).fetchall()
            for row in chunk_rows:
                connection.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (row["id"],))
            connection.execute(
                "DELETE FROM files WHERE repository_id = ? AND relative_path = ?",
                (repository_id, relative_path),
            )

    def replace_file(
        self,
        *,
        repository_id: int,
        relative_path: str,
        language: str,
        content_hash: str,
        size_bytes: int,
        chunks: Sequence[CodeChunk],
    ) -> None:
        with self.connect() as connection:
            old_chunks = connection.execute(
                "SELECT id FROM chunks WHERE repository_id = ? AND relative_path = ?",
                (repository_id, relative_path),
            ).fetchall()
            for row in old_chunks:
                connection.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (row["id"],))
            connection.execute(
                "DELETE FROM files WHERE repository_id = ? AND relative_path = ?",
                (repository_id, relative_path),
            )
            cursor = connection.execute(
                """
                INSERT INTO files(repository_id, relative_path, language, content_hash, size_bytes)
                VALUES (?, ?, ?, ?, ?)
                """,
                (repository_id, relative_path, language, content_hash, size_bytes),
            )
            file_id = int(cursor.lastrowid)
            for chunk in chunks:
                connection.execute(
                    """
                    INSERT INTO chunks(
                        id, file_id, repository_id, relative_path, language, symbol, kind,
                        start_line, end_line, content, content_hash, embedding_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.id,
                        file_id,
                        repository_id,
                        chunk.relative_path,
                        chunk.language,
                        chunk.symbol,
                        chunk.kind,
                        chunk.start_line,
                        chunk.end_line,
                        chunk.content,
                        chunk.content_hash,
                        json.dumps(chunk.embedding, separators=(",", ":")),
                    ),
                )
                connection.execute(
                    "INSERT INTO chunks_fts(chunk_id, repository_id, path, symbol, content) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        chunk.id,
                        repository_id,
                        lexical_document(chunk.relative_path),
                        lexical_document(chunk.symbol),
                        lexical_document(chunk.content),
                    ),
                )

    def lexical_search(self, repository_id: int, query: str, limit: int) -> list[CodeChunk]:
        expression = fts_query(query)
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT c.*
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.chunk_id
                WHERE chunks_fts MATCH ? AND chunks_fts.repository_id = ?
                ORDER BY bm25(chunks_fts, 0.0, 0.0, 2.0, 1.5, 1.0)
                LIMIT ?
                """,
                (expression, repository_id, limit),
            ).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    def all_chunks(self, repository_id: int) -> list[CodeChunk]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM chunks WHERE repository_id = ?", (repository_id,)
            ).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> CodeChunk:
        return CodeChunk(
            id=str(row["id"]),
            relative_path=str(row["relative_path"]),
            language=str(row["language"]),
            symbol=str(row["symbol"]),
            kind=str(row["kind"]),
            start_line=int(row["start_line"]),
            end_line=int(row["end_line"]),
            content=str(row["content"]),
            content_hash=str(row["content_hash"]),
            embedding=tuple(json.loads(row["embedding_json"])),
        )

