# Focused source evidence for complex code queries

This experiment compares the existing `navigation_and_calls` retriever with
`navigation_and_focused_module_evidence`. Both use the same local Ollama BGE-M3,
SQLite/USearch snapshots, frozen question files, Top 10, one warmup, and two interleaved
repetitions. Timings report the P95 of per-question median retrieval times. They include
embedding but exclude answer generation. Recall@10 measures the fraction of labeled
source lines retrieved, averaged per question.

## What changed

- A natural-language call question can recover up to two source passages from candidates
  already retrieved. The rule compares query terms against the candidate's path, symbol
  and lines with call-like syntax. It preserves the existing named caller/callee route.
- An explanatory or action-location question can fetch a bounded amount of source from
  at most three runtime files already among the strongest candidates. SQLite returns up
  to 48 chunks per file through one connection, without reading embeddings. Symbol and
  source-text overlap determine which one to add. The first hit and scoped call evidence
  are protected. If a file is already at its cap, a lower-ranked hit from that file can
  be replaced.
- The earlier graph-only supplement remains available as a separate ablation. It made
  the ADK regression set better but did not improve recall on the first 16 new questions.
  The module-scoped pass addresses a different failure mode seen in that replay. Several
  missed evidence spans were in the correct file but in the wrong function or window.

The focused variant is opt-in. Use it only after validating the result quality and
latency on the intended repository and query mix.

## Results

| Dataset | Questions | Recall@10, baseline to candidate | P95, baseline to candidate |
| --- | ---: | ---: | ---: |
| ADK v0.16 regression | 18 | 75.0% → 94.4% | 337 → 399 ms |
| ADK complex cases | 8 | 37.5% → 62.5% | 335 → 345 ms |
| ADK call relationships v0.17 | 6 | 33.3% → 83.3% | 304 → 323 ms |
| ADK explicit call sites v0.18 | 6 | 83.3% → 83.3% | 332 → 319 ms |
| Flask v0.21 regression | 24 | 91.7% → 91.7% | 260 → 258 ms |
| Flask complex cases | 8 | 75.0% → 95.8% | 155 → 150 ms |

On the ADK regression set, call recall went from 58.3% to 100.0% and architecture
recall went from 66.7% to 83.3%. The new ADK set is harder. The gain came from
recovering the sequential workflow resume helper and the parallel child context
helper within files already identified by first-pass retrieval. Call recall on
those four ADK complex call questions stayed at 50.0%.

On the Flask complex cases, call recall rose from 50.0% to 100.0%, and
architecture recall fell from 100.0% to 91.7%. The module pass recovered two
call questions and displaced one of three labels on a template-loader question.
The Flask regression set had both a recovered two-item view-return question and
a lost WSGI lifecycle question. Its MRR went from 0.823 to 0.806.

Stage timing on the two complex sets showed that the module pass ran for seven
queries in each repository and averaged 16.4 ms on ADK and 15.3 ms on Flask. The
embedding request averaged 253.4 ms on these eight ADK queries. The P95 samples
in the table are small, and ADK's 300 ms goal remains open. Report these numbers
as retrieval measurements for the corresponding workloads.

The 16 authored complex cases were written against pinned source and fixed before
the first graph-supplement evaluation. Their failures informed the same-file
strategy, so the reported same-file results on these cases are diagnostic replays.
They remain separate from the original regression and additional call datasets.
The two older ADK call datasets were run after the current variant was fixed.

The remaining misses in the ADK complex cases point to two different changes.
The agent-as-tool source was already present in BM25 candidates on two questions
but outside the top file shortlist and Top 10. The parallel generator cleanup
was absent from the first-pass candidates and the same-file probe.

## Reproduce

Use the Ollama settings and pinned snapshots described in
[the v0.21 cross-repository report](CROSS_REPO_CALLS_V021.md). Point the state
directory at the corresponding existing index and compare with:

```powershell
codeatlas benchmark-paired examples/evaluation/adk-navigation-v016.jsonl `
  --repo <repo> --baseline navigation_and_calls `
  --candidate navigation_and_focused_module_evidence --split test `
  --top-k 10 --repeats 2 --output <results.json>
```

Use the corresponding checkout and dataset from `examples/evaluation/` for the
other runs: `adk-complex-recall.jsonl`, `adk-calls-v017.jsonl`,
`adk-call-sites-v018.jsonl`, `flask-cross-repo-v021.jsonl`, and
`flask-complex-recall.jsonl`.
The ablation names are `navigation_and_call_evidence`, `navigation_and_architecture_evidence`,
`navigation_and_focused_evidence` (call and graph), and `navigation_and_module_evidence`.
To enable the call and same-file variant in the app with the same baseline behavior:

```text
CODEATLAS_EXACT_NAVIGATION_ENABLED=true
CODEATLAS_CALL_SOURCE_RERANK_ENABLED=true
CODEATLAS_SCOPED_CALLS_ENABLED=true
CODEATLAS_RETRIEVAL_GRAPH_ENABLED=false
CODEATLAS_FOCUSED_EVIDENCE_ENABLED=true
```
