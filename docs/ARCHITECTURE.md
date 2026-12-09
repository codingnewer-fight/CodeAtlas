# Architecture

## Core components

| Component | Responsibility |
| --- | --- |
| `discovery.py` | Git-aware file discovery, ignore rules, text/binary filtering |
| `symbols.py` | Tree-sitter parsing, definitions, calls, imports and structural regions |
| `chunking.py` | AST/symbol-aware chunks with a generic window fallback |
| `embeddings.py` | Zero-config hashing embeddings and OpenAI-compatible embeddings |
| `ann.py` | Persistent USearch/HNSW index and incremental key synchronization |
| `storage.py` | SQLite metadata, FTS5, vectors, symbols and graph edges |
| `indexer.py` | Content-hash incremental indexing and deletion reconciliation |
| `retrieval.py` | BM25/vector/graph candidate generation and weighted RRF |
| `query_rewrite.py` | Fail-safe LLM query decomposition, caching and multi-query RRF |
| `answering.py` | Citation-preserving context construction and grounded generation |
| `evaluation.py` | File-level Recall@K, MRR and latency measurement |
| `repoprobe_qa.py` | Per-question retrieval/answer traces with atomic checkpoints and resume |
| `repoprobe_scoring.py` | Strict checklist judge parsing, scoring checkpoints and resume |
| `repoprobe_analysis.py` | Aggregate failure taxonomy and reproducible Markdown reports |
| `progress.py` | Throttled human-readable milestones for large indexes |

## Incremental indexing

The indexer computes SHA-256 for every discovered text file and compares it with the stored value.

- unchanged: no parsing or embedding request;
- added/changed: old chunks are transactionally replaced;
- deleted: file metadata, chunks and FTS rows are removed.

After the transactional SQLite update, the ANN layer compares deterministic chunk keys and only adds or removes changed vectors before atomically replacing the persisted index file.

Chunk IDs are deterministic hashes of repository path, line range and content hash. This makes traces reproducible and allows future cache reuse.

## Retrieval

Lexical, vector and code-graph retrieval produce independent ranked lists. CodeAtlas combines them with weighted Reciprocal Rank Fusion:

```text
score(d) = w_lexical / (k + rank_lexical(d))
         + w_vector  / (k + rank_vector(d))
         + w_graph   / (k + rank_graph(d))
```

This avoids comparing incomparable BM25 and cosine score scales. Graph expansion follows outgoing calls and reverse caller edges from the strongest lexical/vector candidates.

Query embedding and FTS5 lexical retrieval run concurrently. A bounded process-local cache reuses restored USearch indexes until the on-disk snapshot changes. After RRF, the default result selection takes up to two chunks from each file and fills unused slots with remaining ranked chunks. The cap can be tuned with `CODEATLAS_RETRIEVAL_MAX_CHUNKS_PER_FILE`; graph expansion can be disabled with `CODEATLAS_RETRIEVAL_GRAPH_ENABLED=false`.

The optional focused-evidence retriever reranks natural-language call candidates using identifier and call-line overlap. It can also supplement a result with a source-only chunk from one of the three strongest runtime files, without requesting another embedding. Both passes reserve a limited number of result slots. The module pass protects the top hit and verified scoped call hits, and can replace a lower-ranked same-file hit to honor the file limit.

An independent lexical option can reserve one of the three file slots for a runtime file already present in BM25 candidates. All terms in its compound filename must match the query. This can also activate on explanatory call questions with a clear filename match. The same source-read and result-slot limits apply.

When query rewriting is enabled, the original question is retained and the chat model adds
complementary identifier, control-flow, configuration and failure-handling queries. The base
retriever embeds those queries in one batch. A second RRF stage merges per-query result lists,
so repeated evidence is promoted without comparing raw scores. Invalid JSON, provider errors or
empty rewrites fall back to the original query instead of failing the search request.

## Security boundary

The API is intended for local development by default. Repository paths are supplied by the caller, so a public deployment must add an allow-list, authentication and workspace isolation before exposing `/index`.

