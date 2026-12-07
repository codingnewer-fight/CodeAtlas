# google/adk-python reproducible local benchmark

This report records one reproducible local CodeAtlas v0.8 run. It is not directly comparable with RepoProbe paper results because the agent scaffolding, local models and judge differ.

## Reproducibility

- CodeAtlas release: `v0.8.0`
- Repository snapshot: `56775afc48ee54e9cbea441a6e0fa6c8a12891b9`
- RepoProbe catalog: `5ac4212c5e26f9d0104d16f379cff727d9c35a1e`
- Embedding: `ollama:http://127.0.0.1:11434:bge-m3`
- Answer model: `qwen2.5:7b-instruct`
- Judge model: `qwen2.5:14b-instruct`
- Top-K: 10; checklist judge iterations: 1

## Indexed scale

- Files: 1,203
- Chunks: 8,757
- Symbols: 7,823
- Graph edges: 44,576
- State size: 257.2 MB
- Cold index time: 2,001.7 s

## Git-history retrieval ablation

| Variant | HitRate@10 | Recall@10 | MRR | nDCG@10 | Mean latency | P95 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.800 | 0.647 | 0.695 | 0.594 | 162.6 ms | 214.4 ms |
| Vector | 0.767 | 0.594 | 0.689 | 0.564 | 1,534.9 ms | 1,644.9 ms |
| Hybrid | 0.833 | 0.670 | 0.694 | 0.599 | 1,674.7 ms | 1,873.5 ms |
| Hybrid + graph | 0.833 | 0.637 | 0.698 | 0.587 | 1,876.0 ms | 2,020.1 ms |

Hybrid retrieval improved HitRate@10 and Recall@10 over BM25, while unrestricted graph expansion reduced recall. Local BGE-M3 inference dominates vector latency.

## RepoProbe question run

- Questions: 30
- Retrieve-only latency: mean 996.1 ms, P95 1,209.8 ms
- Answer latency: mean 24,283.2 ms, P95 35,273.4 ms
- Citation-grounded answers: 50.0%
- Checklist score: 62.6%
- Judge-marked hallucination rate: 6.7%
- Answer or judge failures after retry: 0

## Automatic failure taxonomy

- Strong answers (>=80%): 15
- Partial answers (40%-79%): 8
- Low-score answers (<40%): 7
- Grounding refusals: 15
- Hallucination flags: 2
- Answer errors: 0
- Judge failures: 0

### By taxonomy

| Group | Questions | Checklist score | Grounded | Hallucination |
|---|---:|---:|---:|---:|
| Business Logic | 11 | 50.0% | 36.4% | 18.2% |
| Implementation Details | 14 | 70.7% | 50.0% | 0.0% |
| Project Architecture | 5 | 70.0% | 80.0% | 0.0% |

## Interpretation

1. Hybrid retrieval is the best current default on the weak-label test split.
2. Half of generated answers were blocked by the strict citation guard, so answer prompting and evidence selection remain the main application-quality bottleneck.
3. Alternating BGE-M3 and Qwen on one GPU increases retrieval latency because models are swapped; production deployment should isolate or keep both services resident.
4. Business-logic questions are the weakest category and should be the first target for query rewriting and multi-query retrieval.
5. Two judge hallucination flags show that valid citations alone do not guarantee semantic correctness; checklist scoring must remain separate from grounding.

## Limitations

- Git-history labels are weak supervision and the 30-case test split was not manually reviewed.
- Checklist scoring used one local Qwen 14B judge pass, so judge variance is not estimated.
- RepoProbe answers and checklists are not copied into this repository; only aggregate results are reported.
