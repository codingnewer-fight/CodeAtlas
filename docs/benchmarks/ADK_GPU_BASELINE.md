# ADK retrieval diagnostics before the CUDA backend comparison

This replay uses CodeAtlas baseline `ad20e37` and the existing ADK index for commit
`56775afc48ee54e9cbea441a6e0fa6c8a12891b9`. The index has 1,203 files and 8,757
chunks. It uses 18 existing regression questions, a warm local Ollama F16
`bge-m3:latest` model, Top 10, and two interleaved repetitions.
Ollama reported that all 1,715,003,392 bytes of its loaded model were in GPU memory.

## Paired replay on the same index

| Group | Questions | Recall@10, hybrid to navigation and calls | P95, hybrid to navigation and calls |
| --- | ---: | ---: | ---: |
| All | 18 | 52.8% → 75.0% | 1,648 → 1,556 ms |
| Navigation | 6 | 66.7% → 100.0% | 1,648 → 16 ms |
| Call relationship | 6 | 25.0% → 58.3% | 1,761 → 1,619 ms |
| Architecture | 6 | 66.7% → 66.7% | 1,560 → 1,520 ms |

Recall matches the v0.21 report. Absolute timings were higher in this replay and are
reported separately from those of the published run. P95 uses each question's median
across the two repetitions.

In a separate pass with stage profiling, the embedding request averaged **1,510 ms**
for call questions and **1,464 ms** for architecture questions. The BM25 stage averaged
136–138 ms and overlapped the embedding request. ANN search averaged 28–30 ms. These
embedding figures include full client request time. Pure CUDA execution and
server-reported processing require separate timing.

## Where the labeled evidence was lost

The `call_sites` candidate trace reports the first rank matching each source line.
Counts in this table are source-line labels and need not equal the macro-averaged
question recall.

| Group | Returned | In candidates below Top 10 | Missing from candidates |
| --- | ---: | ---: | ---: |
| Call relationship | 5 | 3 | 0 |
| Architecture | 6 | 2 | 2 |

- The missed call labels were at fused ranks 25, 32, and 33 before the file limit.
  Rerank based on call evidence before expanding the candidate pool for similar queries.
- Architecture query `adk-26` had both missed labels at rank 52. `adk-27` had both
  missed labels absent across lexical, vector, and scoped call candidates. Use a
  bounded additional source lookup for missing evidence and evaluate on new questions
  before tuning ranking or expansion thresholds.

## Reproduce

Use the environment and dataset in the [v0.21 report](CROSS_REPO_CALLS_V021.md),
with `CODEATLAS_EMBEDDING_PROVIDER=ollama` and `CODEATLAS_EMBEDDING_MODEL=bge-m3`.

```text
codeatlas benchmark-paired examples/evaluation/adk-navigation-v016.jsonl --repo <repo> --baseline hybrid_diverse --candidate navigation_and_calls --split test --repeats 2 --output <paired.json>
codeatlas diagnose-candidates examples/evaluation/adk-navigation-v016.jsonl --repo <repo> --variant call_sites --category call_relationship --split test --output <calls.json>
codeatlas diagnose-candidates examples/evaluation/adk-navigation-v016.jsonl --repo <repo> --variant call_sites --category architecture --split test --output <architecture.json>
codeatlas profile-search <question> --repo <repo> --variant navigation_and_calls --output <profile.json>
```

For the backend comparison on independently built indexes, use the
[CUDA comparison guide](../../integrations/bge_m3/README.md).
