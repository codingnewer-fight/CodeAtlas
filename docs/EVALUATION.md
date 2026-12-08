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

## Paired comparisons and label review

The general ablation command runs one full variant after another. For a closer latency comparison, interleave two variants on each query, alternate their order, and repeat each query after an unmeasured warmup:

```powershell
codeatlas benchmark-paired datasets\git-history.jsonl --repo D:\repo `
  --split validation --baseline hybrid_diverse `
  --candidate hybrid_graph_diverse --repeats 2 `
  --output reports\paired-validation.json
```

The report includes aggregate metrics, paired mean/median latency differences, and each query's outcome (`new_hit`, `lost_hit`, `better_recall`, `worse_recall`, `unchanged`). With `--details` (the default), each query also retains the original labels, missed labels, citations and latency. Per-case latency is the median of its repeated runs. These measurements still depend on local model load; repeat them under controlled conditions before claiming a small speedup.

Git-history labels are suggestions for review, not audited ground truth. Export a review queue from a selected split:

```powershell
codeatlas prepare-review datasets\git-history.jsonl --split validation `
  --output datasets\review-validation.pending.jsonl
```

For every row, inspect the question and source code. Set `decision` to `accept` or `reject`; for accepted rows, fill `relevant_files` and/or `relevant_symbols` with the checked labels. The suggested labels remain in separate fields and are never copied automatically. Once every row has a decision:

```powershell
codeatlas finalize-review datasets\review-validation.pending.jsonl `
  --output datasets\review-validation.jsonl
```

The final file uses the normal evaluation format and marks rows `reviewed: true`. Both commands refuse to overwrite an existing output, protecting manual edits. The tool validates review decisions and file paths but cannot verify whether a human actually inspected the code. Keep a new test split untouched while developing retrieval changes.

## Commands

```powershell
codeatlas evaluate benchmark.jsonl --repo D:\repo --top-k 10 --details `
  --output reports\hybrid.json

codeatlas benchmark-ann benchmark.jsonl --repo D:\repo --top-k 10 `
  --output reports\ann-vs-exact.json

codeatlas benchmark-query-rewrite benchmark.jsonl --repo D:\repo --top-k 10 `
  --output reports\query-rewrite.json
```

The ANN comparison runs the same hybrid retriever twice. The only changed component is vector candidate generation: persisted USearch/HNSW versus exact cosine scanning. It reports metric deltas, Top-K result overlap and latency speedup.

## Git-history dataset generation

CodeAtlas can turn non-merge commits into weak query-to-file labels. The cleaned commit message becomes the query and changed code files become relevance labels:

```powershell
codeatlas generate-git-dataset --repo D:\repo `
  --output datasets\git-history.jsonl `
  --max-commits 2000 --max-cases 300 --max-files 10
```

Each row records `commit`, `parent`, `committed_at` and a chronological `train`, `validation` or `test` split. By default the generator:

- skips merge and root commits;
- excludes documentation/configuration changes and unsupported languages;
- keeps only paths that exist in the checked-out snapshot;
- rejects commits with too few/many changed code files;
- removes common Git trailers and rejects queries that reveal a changed filename.

Use `--since`, `--until` and `--revision` to bound history. Relax `--existing-only` or `--exclude-path-leaks` only for explicit error analysis, not for headline results.

Commit-derived labels are weak supervision: a changed file is not always relevant to the intent, and a relevant file may be unchanged. Manually review the held-out test split before reporting results.

## Retrieval ablations

Run all retrieval variants against exactly the same cases:

```powershell
codeatlas benchmark-ablation datasets\git-history.jsonl --repo D:\repo `
  --split test --top-k 10 --details --diversity `
  --output reports\ablation-test.json
```

The report compares:

- `bm25`: FTS5 lexical retrieval only;
- `vector`: vector retrieval only;
- `hybrid`: BM25 + vector weighted RRF;
- `hybrid_graph`: BM25 + vector + call-graph expansion.
- `hybrid_diverse`: hybrid retrieval with a per-file Top-K cap; included with `--diversity`.
- `hybrid_graph_diverse`: hybrid plus graph expansion and a per-file Top-K cap; included with `--diversity`.

The default cap is 2 (`CODEATLAS_RETRIEVAL_MAX_CHUNKS_PER_FILE`). When too few distinct files are available, remaining high-ranked chunks fill the Top-K. Compare `hybrid_graph` and `hybrid_graph_diverse` on the same split before adopting a different cap.

With `CODEATLAS_QUERY_REWRITE_ENABLED=true`, add `--query-rewrite` to the general
ablation command to include `hybrid_multi_query` and `hybrid_graph_multi_query`.
`benchmark-query-rewrite` is the cheaper controlled experiment: it changes only query
rewriting and the second RRF fusion stage while keeping graph expansion disabled. Report its
end-to-end latency because the LLM rewrite is part of the online path. The original query is
always included, and provider/parse failures fall back to the baseline query.

Disabled components are not executed, so latency comparisons do not include hidden embedding or graph work. The report includes absolute metrics for every variant and deltas against BM25.

## Snapshot and leakage rules

Evaluating historical queries against the current checkout is useful for pipeline validation but can leak post-change code into the index. It must not be presented as a temporal benchmark.

For a rigorous result, record the indexed commit and use one of these protocols:

1. **Frozen-snapshot benchmark:** choose one repository snapshot, collect only later issue/commit queries whose relevant paths already existed at that snapshot, then manually review labels.
2. **Per-change temporal benchmark:** index each row's `parent` commit and evaluate that query before the change. This is stronger but much more expensive.

The current generator preserves `parent` precisely so a future snapshot runner can implement the second protocol.

## Benchmark discipline

1. Build labels before tuning retrieval weights.
2. Keep a held-out test split that is not used for prompt or parameter selection.
3. Report repository commit, file count, chunk count, language distribution and hardware.
4. Report failures, not only averages; ambiguous labels should be reviewed or removed.
5. Never present the bundled smoke dataset as a large-repository benchmark.
6. Do not report metrics from the same split used to choose RRF weights or filters.
7. Treat generated commit labels as candidates until the held-out set is reviewed.

