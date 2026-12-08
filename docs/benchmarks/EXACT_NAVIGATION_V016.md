# Exact navigation and source-checked retrieval (v0.16)

The benchmark covers an ADK snapshot at `56775afc48ee54e9cbea441a6e0fa6c8a12891b9` with 1,203 indexed files and 8,757 chunks. The [dataset](../../examples/evaluation/adk-navigation-v016.jsonl) contains 30 project-authored questions and 38 source-line labels. The 12 validation and 18 test questions were assigned before running either variant. Each split includes navigation, call relationships and architecture. A result receives credit only when a retrieved chunk includes a labeled line in the specified file. These line-based scores use a different protocol from the previous Git-history file-label results.

## Method

Both variants used the same existing index, local Ollama BGE-M3, and RTX 4060 Laptop GPU (8 GB). The candidate runs exact lookup on explicit location requests and otherwise uses the same `hybrid_diverse` retriever as the baseline. Exact lookup returns a definition or file only when the name resolves uniquely in the indexed repository. The paired runs warmed up both variants, alternated order, and repeated each case twice. Latencies are based on the median measurement per question and cover retrieval only.

| Split and group | Questions | Recall@10 baseline → candidate | MRR baseline → candidate | Mean latency baseline → candidate | P95 baseline → candidate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation, all | 12 | 0.500 → 0.667 | 0.292 → 0.472 | 1,002 → 655 ms | 1,101 → 1,036 ms |
| Test, all | 18 | 0.528 → 0.639 | 0.364 → 0.422 | 939 → 616 ms | 1,020 → 1,000 ms |
| Test, navigation | 6 | 0.667 → 1.000 | 0.583 → 0.756 | 899 → 5.8 ms | 989 → 8.5 ms |
| Test, call relationships | 6 | 0.250 → 0.250 | 0.111 → 0.111 | 980 → 913 ms | 1,087 → 999 ms |
| Test, architecture | 6 | 0.667 → 0.667 | 0.399 → 0.399 | 937 → 930 ms | 1,011 → 1,054 ms |

The candidate used exact lookup on six test queries (four symbols and two files), and the shared hybrid path on the other 12. Two test questions gained a hit and none lost one. Latency differences within the shared hybrid path reflect observed measurement variability. The reported tail latency for six navigation questions is based on a very small sample. This single-repository dataset intentionally balances question types, so the overall timing depends on that mix and should not be treated as production throughput.

Call-relationship Recall was 0.250 on both splits for the baseline and candidate. For that category, the next evaluation should compare whether more relevant call sites appear in the candidate set before deciding between graph expansion and changes to ranking.

## Reproduce

Use the pinned checkout and its index as `CODEATLAS_STATE_DIR`, with `CODEATLAS_EMBEDDING_PROVIDER=ollama` and `CODEATLAS_EMBEDDING_MODEL=bge-m3`. Run once per split:

```text
codeatlas benchmark-paired examples/evaluation/adk-navigation-v016.jsonl --repo <repository> --baseline hybrid_diverse --candidate exact_navigation --split test --top-k 10 --repeats 2 --output <report.json>
```

The complete reports include actual per-question routes, per-category metrics, missing labels and latency samples. In the application, `CODEATLAS_EXACT_NAVIGATION_ENABLED=true` enables the path. The UI now displays evidence and progress until the stream supplies the final citation-audited result. This benchmark measures retrieval. Factual answer quality needs a separate reviewed evaluation.
