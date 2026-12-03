# Architecture

## Core components

| Component | Responsibility |
| --- | --- |
| `discovery.py` | Git-aware file discovery, ignore rules, text/binary filtering |
| `chunking.py` | Python AST chunking and language-agnostic symbol/window fallback |
| `embeddings.py` | Zero-config hashing embeddings and OpenAI-compatible embeddings |
| `storage.py` | SQLite metadata, chunk storage, FTS5 lexical index and vectors |
| `indexer.py` | Content-hash incremental indexing and deletion reconciliation |
| `retrieval.py` | BM25/vector candidate generation and weighted RRF |
| `answering.py` | Citation-preserving context construction and grounded generation |
| `evaluation.py` | File-level Recall@K, MRR and latency measurement |

## Incremental indexing

The indexer computes SHA-256 for every discovered text file and compares it with the stored value.

- unchanged: no parsing or embedding request;
- added/changed: old chunks are transactionally replaced;
- deleted: file metadata, chunks and FTS rows are removed.

Chunk IDs are deterministic hashes of repository path, line range and content hash. This makes traces reproducible and allows future cache reuse.

## Retrieval

Lexical and vector retrieval produce independent ranked lists. CodeAtlas combines them with weighted Reciprocal Rank Fusion:

```text
score(d) = w_lexical / (k + rank_lexical(d))
         + w_vector  / (k + rank_vector(d))
```

This avoids comparing incomparable BM25 and cosine score scales. The `v0.2` graph retriever will contribute a third ranked list through the same fusion interface.

## Security boundary

The API is intended for local development by default. Repository paths are supplied by the caller, so a public deployment must add an allow-list, authentication and workspace isolation before exposing `/index`.

