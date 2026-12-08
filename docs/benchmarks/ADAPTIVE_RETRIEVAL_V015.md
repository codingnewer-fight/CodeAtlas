# Adaptive retrieval and stage timing (v0.15)

## What changed

- `profile-search` measures repository lookup, lexical search, embedding, vector search, graph expansion when enabled, fusion, and total retrieval time. Lexical search overlaps embedding, so stage durations must not be summed.
- An opt-in deterministic router sends short explicit code-location queries to BM25-only retrieval, explicit call-relationship queries to graph-enhanced hybrid retrieval, and other queries to graph-free hybrid with file diversity. An empty BM25 result falls back to hybrid. Long discussion bodies always use hybrid to avoid incidental keyword matches. Multi-query inputs are grouped by route so each group's embeddings remain batched.
- `benchmark-paired` accepts `adaptive` as a candidate and reports selected route counts. `CODEATLAS_ADAPTIVE_RETRIEVAL_ENABLED` is false by default.

## Local observations

Setup: pinned `google/adk-python` snapshot `56775afc48ee54e9cbea441a6e0fa6c8a12891b9`, 1,203 files, 8,757 chunks, Ollama BGE-M3, NVIDIA RTX 4060 Laptop GPU (8 GB), Top-10. The paired validation uses 30 Git-history weak-label queries, a warmup, two repeats, and alternating order.

| Run | Baseline Recall@10 | Adaptive Recall@10 | Mean latency baseline / adaptive | Selected routes |
| --- | ---: | ---: | ---: | --- |
| Initial router | 0.751 | 0.718 | 1,341 / 1,316 ms | 1 lexical, 29 hybrid |
| Guarded router | 0.751 | 0.751 | 1,331 / 1,360 ms | 30 hybrid |

The initial router lost one hit: a long pull-request description happened to contain both a location word and a code identifier, but BM25 alone missed its two labeled files. The 240-character guard removed that false route. The guarded run is a regression check, not evidence of an aggregate speedup: all 30 queries used the same hybrid path as the baseline; the 29 ms difference is run variation.

One explicit navigation query, `Where is Runner.run_async defined?`, selected BM25 and retrieved `src/google/adk/runners.py:926-972` at rank 1 in 63 ms. Hybrid retrieval included that excerpt at rank 9 in 908 ms. This is a single warm-state example, not a general ranking or latency result. A separate cold-state profile of a general Runner question spent 4,064 of 4,177 ms in query embedding; Ollama model loading and service state can affect this value.

## Reproduce

Use the pinned snapshot and state directory; set `CODEATLAS_EMBEDDING_PROVIDER=ollama` and `CODEATLAS_EMBEDDING_MODEL=bge-m3`:

```text
codeatlas profile-search "Where is Runner.run_async defined?" --repo <repository> --variant adaptive --top-k 10
codeatlas benchmark-paired <git-history.jsonl> --repo <repository> --baseline hybrid_diverse --candidate adaptive --split validation --top-k 10 --repeats 2 --output <report.json>
```

The full paired reports remain in the local benchmark workspace. Weak Git-history labels and the previously inspected validation set cannot support a resume-quality gain claim. Before enabling the router by default, manually label a larger set of real navigation, architectural and call-chain questions, verify outcomes on a second repository, and require no material recall regression on an untouched test set.
