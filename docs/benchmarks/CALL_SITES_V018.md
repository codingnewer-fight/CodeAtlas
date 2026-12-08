# Scoped call-site retrieval (v0.18)

## What changed

The `call_sites` variant extends `call_source`. For outgoing call questions, it looks for an explicitly named caller among the first 12 fused candidates. It resolves that caller only if a single definition exists, examines up to 256 indexed call edges in that definition's file and line range, and selects up to three chunks covering matching call lines. It can reach the line of a call inside a later chunk of a function or a nested helper. The lookup uses the existing Tree-sitter graph's call names and lines. It does not resolve dynamic dispatch or the true runtime target of an invocation. General queries, inbound questions and ambiguous caller names keep their original results.

## Results

Both variants used the pinned `google/adk-python` revision `56775afc48ee54e9cbea441a6e0fa6c8a12891b9`, local Ollama BGE-M3, the same index of 1,203 files and 8,757 chunks, Top-10, a warmup and two alternating repetitions. Latencies summarize per-question medians. The old split is a regression replay, and adk-15 was examined to design the approach. The [new questions](../../examples/evaluation/adk-call-sites-v018.jsonl) were authored after the approach was fixed and target explicit callers within the same repository.

| Set | Questions | Recall@10 | MRR | Mean retrieval latency | P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replay, all | 18 | 0.611 → 0.639 | 0.402 → 0.421 | 887 → 873 ms | 956 → 945 ms |
| Replay, call relationships | 6 | 0.500 → 0.583 | 0.224 → 0.279 | 920 → 860 ms | 1,056 → 921 ms |
| Replay, navigation | 6 | 0.667 → 0.667 | 0.583 → 0.583 | 885 → 883 ms | 945 → 945 ms |
| Replay, architecture | 6 | 0.667 → 0.667 | 0.399 → 0.399 | 855 → 876 ms | 918 → 971 ms |
| New explicit call questions | 6 | 0.500 → 0.833 | 0.417 → 0.667 | 1,115 → 1,107 ms | 1,160 → 1,190 ms |

On the known Runner case, the line for the session lookup was absent from BM25 and ANN and appears at position 1 in expansion and rank 3 in the returned Top 10. The other required line in the in-memory session implementation remains outside Top 10. Replay counts include 1 new hit and 0 lost hits. Expansion returned candidates on 6 of 6 new queries. The small single-repository runs measure retrieval only. The feature remains opt-in while coverage and latency are checked on more repositories.

## Reproduce

Point `CODEATLAS_STATE_DIR` to the pinned index and use Ollama BGE-M3. The two variants use the same source reranking and disable broad graph expansion to isolate the change.

```text
codeatlas benchmark-paired examples/evaluation/adk-call-sites-v018.jsonl --repo <repo> --baseline call_source --candidate call_sites --split test --repeats 2 --output <paired.json>
codeatlas diagnose-candidates examples/evaluation/adk-navigation-v016.jsonl --repo <repo> --variant call_sites --category call_relationship --split test --output <diagnostic.json>
```

Set `CODEATLAS_SCOPED_CALLS_ENABLED=true` to try the feature in the application. Set `CODEATLAS_CALL_SOURCE_RERANK_ENABLED=true` and `CODEATLAS_RETRIEVAL_GRAPH_ENABLED=false` to match the candidate in the benchmark.
