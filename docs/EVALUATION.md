# Evaluation

CodeAtlas treats retrieval as an independently measurable subsystem. Generation quality is not used to hide retrieval failures.

## Dataset format

Each JSONL row contains a query and at least one file-level or symbol-level label:

```json
{
  "query": "where is token refresh retried",
  "relevant_files": ["src/auth/refresh.py"],
  "relevant_symbols": ["TokenService.refresh"]
}
```

Paths are repository-relative and use `/`. A retrieved chunk is relevant when its file or symbol matches a label.

## Metrics

- `Hit Rate@K`: fraction of queries with at least one relevant result.
- `Recall@K`: mean fraction of file/symbol labels recovered per query.
- `MRR`: mean reciprocal rank of the first relevant result.
- `nDCG@K`: rank-sensitive binary relevance quality.
- `P50/P95 latency`: end-to-end retrieval latency measured around each query.

Use `--details` to retain per-query retrieved citations and matched labels for failure analysis.

## Commands

```powershell
codeatlas evaluate benchmark.jsonl --repo D:\repo --top-k 10 --details `
  --output reports\hybrid.json

codeatlas benchmark-ann benchmark.jsonl --repo D:\repo --top-k 10 `
  --output reports\ann-vs-exact.json
```

The ANN comparison runs the same hybrid retriever twice. The only changed component is vector candidate generation: persisted USearch/HNSW versus exact cosine scanning. It reports metric deltas, Top-K result overlap and latency speedup.

## Benchmark discipline

1. Build labels before tuning retrieval weights.
2. Keep a held-out test split that is not used for prompt or parameter selection.
3. Report repository commit, file count, chunk count, language distribution and hardware.
4. Report failures, not only averages; ambiguous labels should be reviewed or removed.
5. Never present the bundled smoke dataset as a large-repository benchmark.

