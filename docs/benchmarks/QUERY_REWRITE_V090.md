# Query rewriting and multi-query retrieval benchmark

This report records the first CodeAtlas v0.9 query-rewrite ablation on the pinned
`google/adk-python` repository. It measures whether an online LLM rewrite plus a second RRF
fusion stage improves retrieval enough to justify its latency.

## Reproducibility

- CodeAtlas release: `v0.9.0`
- Repository snapshot: `56775afc48ee54e9cbea441a6e0fa6c8a12891b9`
- Dataset: 30-case held-out Git-history weak-label test split
- Index: 1,203 files and 8,757 chunks
- Embedding: Ollama `bge-m3`
- Query rewriter: Ollama `qwen2.5:7b-instruct`
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB VRAM
- Top-K: 10
- Maximum queries: 4, including the unchanged original query
- Per-query candidate multiplier: 2
- Query-fusion RRF K: 60
- Graph expansion: disabled in both variants
- Runtime state: BGE-M3 and Qwen were already resident on the GPU

## Results

| Variant | HitRate@10 | Recall@10 | MRR | nDCG@10 | Mean latency | P50 | P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid | 0.833 | 0.670 | 0.694 | 0.599 | 850.4 ms | 832.7 ms | 994.5 ms |
| Hybrid + Multi-Query | 0.833 | 0.698 | 0.726 | 0.617 | 5,372.5 ms | 5,308.8 ms | 5,685.0 ms |

Multi-Query changed the aggregate metrics by:

- HitRate@10: `+0.0` percentage points;
- Recall@10: `+2.8` percentage points;
- MRR: `+3.2` percentage points;
- nDCG@10: `+1.8` percentage points;
- mean online latency: `+4,522.1 ms`.

All 30 questions produced valid JSON plans. The rewriter generated 90 additional queries and
used zero fallback plans. The raw local report retains every plan and per-case retrieval trace;
the source repository contains only aggregate results.

## Interpretation

1. Query rewriting produced a measurable recall and ranking improvement, but did not recover
   any additional previously missed test question at Top-10.
2. The 4.5-second mean latency increase is too expensive for unconditional search. Multi-Query
   should be routed to complex business-logic questions, while identifier and navigation
   queries should remain on the single-query path.
3. Keeping the original question in every plan prevented a provider or rewrite failure from
   removing the baseline query. Runtime failures also fall back to that original query.
4. Batched embedding sends all plan queries to BGE-M3 in one request. The dominant extra cost
   is Qwen generation, not four separate embedding round trips.

## Limitations

- Git-history labels are weak supervision and the 30-case test split has not been manually
  reviewed.
- Qwen generation is deterministic at temperature zero but local inference and service load
  still affect latency.
- The experiment evaluates global rewriting. A learned or heuristic complexity router requires
  a separate held-out ablation before it can be presented as an improvement.
- Results are specific to this repository snapshot, local models and hardware.
