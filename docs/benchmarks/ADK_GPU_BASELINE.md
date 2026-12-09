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

## Loopback HTTP connection reuse

A second paired run used the same `navigation_and_calls` retriever, index, Ollama
server and model on both sides. The legacy call used `httpx.post` per request.
The candidate used CodeAtlas's shared loopback HTTP client. Retrievers had no
query embedding cache and Qwen was idle.

| Group | Questions | Recall@10, both sides | Mean latency, fresh to pooled | P95, fresh to pooled |
| --- | ---: | ---: | ---: | ---: |
| All | 18 | 75.0% | 1,059 → 150 ms | 1,661 → 252 ms |
| Call relationship | 6 | 58.3% | 1,576 → 222 ms | 1,610 → 252 ms |
| Architecture | 6 | 66.7% | 1,589 → 215 ms | 1,671 → 262 ms |
| Navigation | 6 | 100.0% | 11 → 12 ms | 13 → 14 ms |

No question changed its recall or Hit@10 outcome. MRR stayed at 0.478. The speedup
comes from the local HTTP client change under this run's environment. Model weights,
retrieval, and chunking were identical. This measures retrieval, excluding generation.

The same protocol was repeated on the 24-question Flask snapshot in the v0.21 report.
Recall@10 remained **91.7%** and MRR remained **0.823**. Overall mean latency went
from **1,013 to 137 ms**, and P95 from **1,567 to 228 ms**. Call-relationship P95 was
1,567 → 246 ms at 100.0% Recall@10. Architecture P95 was 1,581 → 228 ms at 75.0%
Recall@10. None of the 24 questions gained or lost recall.

To reproduce the paired comparison in the updated checkout, configure the pinned
Ollama index as above. Run the following in the CodeAtlas Python environment with
two existing paths substituted. The wrapper restores the previous transport for
the duration of each baseline request. For Flask, use its checkout and index and
change the dataset to `examples/evaluation/flask-cross-repo-v021.jsonl`.

```python
from pathlib import Path
from unittest.mock import patch

import httpx

from codeatlas.evaluation import benchmark_paired
from codeatlas.retrieval import build_ablation_retrievers
from codeatlas.runtime import build_runtime

runtime = build_runtime()
retriever = build_ablation_retrievers(
    runtime.storage, runtime.embedder, vector_index=runtime.vector_index,
    max_chunks_per_file=2,
)["navigation_and_calls"]


class FreshClient:
    def search_with_route(self, *args, **kwargs):
        with patch("codeatlas.embeddings._post_embedding", httpx.post):
            return retriever.search_with_route(*args, **kwargs)

    def search(self, *args, **kwargs):
        return self.search_with_route(*args, **kwargs)[1]


report = benchmark_paired(
    FreshClient(), retriever, Path("<repo>"),
    Path("examples/evaluation/adk-navigation-v016.jsonl"),
    baseline_name="fresh_http_client", candidate_name="pooled_http_client",
    top_k=10, split="test", repeats=2,
)
print(report.to_dict(include_cases=False))
```
