# Paired retrieval evaluation and label-review workflow (v0.11)

This run checks the cost and benefit of graph expansion after file diversity has already been applied. Unlike the v0.10 sequential ablation, each validation query is sent to both retrievers in alternating order. Each query is repeated twice after an unmeasured warmup, and per-query latency is the median of its two runs.

## Setup

- CodeAtlas `v0.11.0`; `google/adk-python` snapshot `56775afc48ee54e9cbea441a6e0fa6c8a12891b9`.
- Existing index: 1,203 files, 8,757 chunks; Ollama `bge-m3` on an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM).
- Dataset: 30 Git-history weak-label validation queries; Top-K=10.
- Baseline: `hybrid_diverse`; candidate: `hybrid_graph_diverse`; file cap=2; warmup enabled; repeats=2.

Command: `codeatlas benchmark-paired <git-history.jsonl> --repo <adk-python-checkout> --split validation --baseline hybrid_diverse --candidate hybrid_graph_diverse --top-k 10 --repeats 2 --output <paired-validation.json>` with the existing snapshot state and `CODEATLAS_EMBEDDING_PROVIDER=ollama`, `CODEATLAS_EMBEDDING_MODEL=bge-m3`.

## Results

| Variant | Hit@10 | Recall@10 | MRR | nDCG@10 | Mean latency | P50 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid + diversity | 0.933 | 0.751 | 0.635 | 0.609 | 1,232 ms | 1,154 ms | 1,473 ms |
| Hybrid + graph + diversity | 0.967 | 0.794 | 0.643 | 0.617 | 1,367 ms | 1,262 ms | 1,672 ms |

Graph expansion adds 4.3 percentage points of Recall@10 and 134 ms of paired mean latency on this validation set. The median per-query latency difference is 138 ms. Per-query outcomes: one newly hit query, two with better partial recall, one with worse partial recall, zero lost hits, and 26 unchanged. The local JSON report retains missed labels and citations for each query; upstream benchmark queries are not copied into this source repository.

## Next evaluation gate

The current labels come from changed Git files and are not yet reviewed ground truth. Use `prepare-review` to export a pending queue, inspect every accepted question against source code, and use `finalize-review` only after setting explicit corrected labels. A new untouched test set and a second repository are still required before treating a small metric difference as broadly reproducible. Local Ollama service load also affects the latency numbers.
