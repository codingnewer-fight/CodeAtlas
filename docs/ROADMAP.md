# Roadmap

## v0.1 - Retrieval foundation

- [x] Git-aware repository discovery
- [x] Python AST and generic symbol-aware chunking
- [x] SQLite FTS5 lexical retrieval
- [x] Pluggable hashing/OpenAI-compatible embeddings
- [x] Weighted RRF hybrid retrieval
- [x] Content-hash incremental indexing
- [x] Path and line level citations
- [x] CLI, FastAPI and offline evaluation
- [x] Core unit tests

## v0.2 - Code structure and scale

- [x] Tree-sitter parser for Python/Java/Go/JS/TS/C/C++/Rust
- [x] Symbol table with definitions, calls and imports
- [x] Call graph expansion as a third retriever
- [ ] Inheritance, interface implementation and cross-file import resolution
- [x] Persistent HNSW/USearch approximate nearest-neighbour index
- [x] ANN recall/latency benchmark against exact cosine search
- [x] File/symbol labels, Hit Rate, Recall, MRR, nDCG and per-query traces
- [ ] Cross-encoder reranker
- [ ] Repository snapshots keyed by Git commit

## v0.3 - Algorithm experiments

- [x] Git-history query-to-file weak-label generator with temporal splits
- [x] BM25/vector/hybrid/graph ablation runner with unified metrics
- [x] RepoProbe catalog adapter, pinned repository fetch and one-command benchmark
- [x] RepoProbe question retrieval traces and optional grounded-answer export
- [x] RepoProbe agent-contract integration and checklist scoring
- [ ] Hard-negative mining from real repository queries
- [ ] Code retrieval model fine-tuning
- [x] Fail-safe query rewriting, batched multi-query retrieval and RRF ablations
- [x] Reproducible 1,200-file large-repository benchmark with BGE-M3 and local Qwen
- [ ] Reviewed large-repository benchmark with Recall@K, MRR, nDCG and latency
- [x] Automatic failure taxonomy and JSON/Markdown aggregate report
- [x] Interleaved paired retrieval benchmark with per-query regressions and latency deltas
- [x] Pending/accepted human-label review workflow for weak-label datasets
- [x] Variant-isolated RepoProbe answer traces, scores and per-question comparison
- [x] Citation checks against excerpts actually included in the LLM context
- [x] Raw answer and citation-format diagnostics with isolated prompt-run tags
- [x] Controlled prompt comparison with matched retrieval evidence and citation outcomes
- [x] Opt-in query routing and per-stage retrieval timing with paired benchmark support
- [x] Exact navigation and a pinned, source-checked line-level retrieval pilot
- [x] Candidate diagnostics with source, fusion and file diversity ranks
- [x] Scoped outgoing call-site expansion with line-aware chunk lookup
- [x] Paired answer evidence tracing and review bound to the original answer/context
- [ ] Interactive trace viewer

## v0.4 - Agent/RAG application

- [x] Local Ollama embedding profile with BGE-M3
- [x] Local Ollama grounded answers with Qwen
- [x] Background index jobs with progress, cancellation and failure details
- [x] Safe incremental resume and ANN invalidation after interrupted writes
- [x] Streaming grounded answers and multi-turn repository conversations
- [x] Citation validation and insufficient-evidence refusal in the public API
- [x] Repository registration, status and deletion APIs
- [x] Web UI for indexing, chat, code previews and retrieval evidence
- [x] Long-running evaluation checkpoints, retries and resume
- [ ] Docker Compose, health diagnostics and demo assets

