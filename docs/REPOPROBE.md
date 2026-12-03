# RepoProbe integration

CodeAtlas uses RepoProbe as a catalog of real repository snapshots and code-understanding questions. RepoProbe itself is not treated as the large target repository.

## One-command retrieval benchmark

Keep benchmark repositories and generated indexes outside the CodeAtlas source tree:

```powershell
codeatlas benchmark-repoprobe adk-python `
  --workspace "D:\benchmarks\CodeAtlas" `
  --max-commits 2000 `
  --max-cases 300 `
  --top-k 10
```

On the first run CodeAtlas:

1. clones the official RepoProbe catalog;
2. resolves `google/adk-python` and its recorded snapshot commit;
3. performs a full clone of the upstream repository;
4. refuses to switch snapshots if an existing checkout is dirty;
5. indexes the pinned snapshot in an isolated state directory;
6. exports RepoProbe questions, answers and checklists to JSONL;
7. generates Git-history query-to-file weak labels;
8. runs BM25, vector, hybrid and graph-expanded hybrid retrieval on the requested split;
9. writes a reproducible summary and detailed ablation report.

Use an existing RepoProbe checkout without another catalog clone:

```powershell
codeatlas benchmark-repoprobe adk-python `
  --workspace "D:\benchmarks\CodeAtlas" `
  --catalog "D:\benchmarks\RepoProbe"
```

## Output layout

```text
workspace/
├── sources/RepoProbe/
├── repositories/google__adk-python/
├── state/google__adk-python/<snapshot>/
└── results/google__adk-python/<snapshot>/
    ├── repoprobe-questions.jsonl
    ├── git-history.jsonl
    ├── ablation-test.json
    └── summary.json
```

The summary records the RepoProbe catalog commit, upstream URL and exact repository commit, embedding/vector configuration, whether the run was a cold start, file/language counts, chunks, symbols, edges, index update time, state size, generated dataset statistics and retrieval metrics.

## Interpretation limits

- The Git-history dataset measures retrieval and still requires human review of the held-out split.
- RepoProbe questions are exported but are not converted into file labels; they are intended for the later end-to-end answer benchmark.
- The default hashing embedder validates the pipeline but is not a strong semantic retrieval baseline. Formal results should use one fixed embedding configuration for every ablation.
- RepoProbe questions, reference answers and checklists retain their upstream dataset license and attribution. Generated local benchmark artifacts should not be copied into this repository without reviewing those terms.

## Next integration step

The next stage will feed `repoprobe-questions.jsonl` through `codeatlas ask`, store citations and traces, and return answers in RepoProbe's agent contract for checklist scoring. Retrieval and answer-quality results must remain separate.
