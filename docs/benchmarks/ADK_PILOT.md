# google/adk-python pilot benchmark

This pilot validates the RepoProbe integration and the complete CodeAtlas retrieval experiment pipeline on a real repository. It is not yet a headline benchmark: the held-out set contains only 10 automatically generated weak-label queries and has not been manually reviewed.

## Reproducibility

- Date: 2026-12-04
- Repository: `google/adk-python`
- RepoProbe snapshot: `56775afc48ee54e9cbea441a6e0fa6c8a12891b9`
- Embedding: `hashing-v1-384`
- Vector backend: USearch/HNSW
- Retrieval cutoff: 10
- Git-history candidates: 100 (`80 train / 10 validation / 10 test`)

```powershell
codeatlas benchmark-repoprobe adk-python `
  --workspace "D:\benchmarks\CodeAtlas" `
  --max-commits 300 --max-cases 100 --max-files 10 `
  --top-k 10 --details
```

## Repository scale

| Measurement | Value |
|---|---:|
| Indexed files | 1,203 |
| Python files | 1,032 |
| Chunks | 8,757 |
| Symbols | 7,823 |
| Edges | 44,576 |
| Cold index time | 42.3 s |
| Index state size | 75.5 MB |

## Retrieval results

| Variant | Recall@10 | MRR | nDCG@10 | P95 latency |
|---|---:|---:|---:|---:|
| BM25 | 0.460 | 0.600 | 0.474 | 185.4 ms |
| Vector | 0.335 | 0.411 | 0.290 | 44.6 ms |
| Hybrid | **0.507** | 0.463 | 0.402 | 209.6 ms |
| Hybrid + Graph | 0.374 | 0.500 | 0.403 | 373.1 ms |

## Interpretation

- Hybrid retrieval improved Recall@10 by 0.048 absolute over BM25 on this pilot split.
- The zero-configuration hashing embedder is a pipeline baseline, not a strong semantic embedding model; its vector-only quality is expected to be limited.
- Unfiltered call-graph expansion reduced recall and increased tail latency. The next experiment should gate graph expansion by query intent and cap expansion per seed.
- MRR and nDCG do not move in the same direction as recall, so RRF weights must be tuned only on the validation split and then frozen before the test run.

## Validity limits

The test labels come from changed files in Git history. They may omit relevant unchanged files or include files that are incidental to a commit. These numbers demonstrate a reproducible system run, not a final research claim or resume metric. The next formal report requires manual review of the held-out cases and a fixed semantic embedding configuration.

RepoProbe questions, reference answers and checklists are kept in the local benchmark workspace under their upstream dataset terms; only aggregate measurements are recorded here.

## RepoProbe question trace

All 30 ADK RepoProbe questions were also passed through the retrieval pipeline without an LLM:

| Measurement | Value |
|---|---:|
| Questions | 30 |
| Evidence hits | 300 |
| Mean distinct files per question | 8.77 |
| Mean retrieval latency | 300.1 ms |
| P95 retrieval latency | 370.6 ms |
| Evidence with lexical rank | 269 |
| Evidence with vector rank | 269 |
| Evidence with graph rank | 31 |

This confirms that the end-to-end question set can be traced through CodeAtlas, but it does not measure answer correctness. No LLM answers or checklist scores are included in this pilot.
