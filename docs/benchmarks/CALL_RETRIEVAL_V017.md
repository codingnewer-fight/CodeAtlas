# Call relationship retrieval (v0.17)

## Candidate diagnosis

The ADK snapshot is `56775afc48ee54e9cbea441a6e0fa6c8a12891b9` (1,203 indexed files, 8,757 chunks). `diagnose-candidates` reports the first rank of each labeled line in the same BM25 and ANN candidate lists used for normal retrieval, optional graph candidates, the fused order before applying file diversity, and the returned hits. The numbers count labeled lines. One question can have multiple labels.

| `hybrid_diverse` call-relationship stratum | Questions | Labeled lines | Returned | Below Top 10 before file limit | Displaced by file limit | Absent from candidates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior validation split | 4 | 5 | 1 | 4 | 0 | 0 |
| Prior test split | 6 | 8 | 2 | 5 | 0 | 1 |

The first four questions informed the experimental ranker. All five of their labeled lines reached at least one retrieval channel's first 50 candidates. The baseline returned one line. The other four were outside the fused Top 10 before applying the file limit. Sample and test chunks appeared above the runtime code for some questions.

## Paired experiment

The candidate `call_source` applies a 0.4 multiplier to scores from test, example, documentation and similar directories on short queries with call cues. Queries explicitly asking about tests, examples or docs preserve their scores. This pilot holds candidate counts, BM25, ANN, RRF and the per-file limit constant. It uses the same warm local BGE-M3 index and interleaves two repetitions per question at Top 10. Latencies summarize per-question medians. The previous test split was replayed as a regression check. The [six additional call questions](../../examples/evaluation/adk-calls-v017.jsonl) were authored and source-checked after the rule was fixed and before their first measurement.

| Set | Questions | Recall@10 | MRR | Mean retrieval latency | P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior validation, call relationships | 4 | 0.250 → 0.500 | 0.042 → 0.115 | 1,379 → 1,373 ms | 1,462 → 1,418 ms |
| Prior test replay, all questions | 18 | 0.528 → 0.611 | 0.364 → 0.402 | 1,364 → 1,369 ms | 1,456 → 1,486 ms |
| Prior test replay, call relationships | 6 | 0.250 → 0.500 | 0.111 → 0.224 | 1,373 → 1,376 ms | 1,456 → 1,451 ms |
| New call questions | 6 | 0.333 → 0.333 | 0.208 → 0.250 | 1,351 → 1,433 ms | 1,402 → 1,473 ms |

On the new questions, the two systems hit the same questions. MRR improved as relevant evidence moved up. On the replay, the candidate recovered one previously missed question and one additional line on an already-hit question. The baseline candidate pool missed the Runner session lookup call site, so reranking alone could not recover it. All results describe one repository and small authored sets. Wall-time differences also include Ollama service variation. The ranking option ships disabled by default.

## Reproduce

Use the same pinned checkout, its existing index for `CODEATLAS_STATE_DIR`, and Ollama BGE-M3. The comparison is graph-free. If testing the application, set `CODEATLAS_CALL_SOURCE_RERANK_ENABLED=true` and `CODEATLAS_RETRIEVAL_GRAPH_ENABLED=false` to match it.

```text
codeatlas diagnose-candidates examples/evaluation/adk-navigation-v016.jsonl --repo <repo> --variant hybrid_diverse --category call_relationship --split test --output <diagnostic.json>
codeatlas benchmark-paired examples/evaluation/adk-calls-v017.jsonl --repo <repo> --baseline hybrid_diverse --candidate call_source --split test --repeats 2 --output <paired.json>
```
