# Cross-repository code retrieval and direct call answers (v0.21)

## Retrieval

ADK reuses the [18-question test split](../../examples/evaluation/adk-navigation-v016.jsonl) from earlier development at `56775afc48ee54e9cbea441a6e0fa6c8a12891b9`. The [24 Flask questions](../../examples/evaluation/flask-cross-repo-v021.jsonl) were authored against `2c1b30d0503cfb064f1cb252e6614a06915a362a` before the run. Flask has eight questions each for definition navigation, named call relationships, and architecture. The Flask index covers 181 files and 1,633 chunks. The ADK index covers 1,203 files and 8,757 chunks.

Both implementations use the same local BGE-M3 index per repository, warmup, Top 10, and two interleaved repetitions. The baseline is `hybrid_diverse`. The candidate combines existing exact navigation and scoped call-site retrieval (`navigation_and_calls`). Recall@10 averages coverage of labeled source lines per question. Timings summarize each question's median retrieval time.

| Repository and question type | Questions | Recall@10 | MRR | Mean latency | P95 latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| ADK, all | 18 | 52.8% → 75.0% | 0.364 → 0.478 | 735 → 490 ms | 781 → 781 ms |
| ADK, architecture | 6 | 66.7% → 66.7% | 0.399 → 0.399 | 743 → 730 ms | 782 → 781 ms |
| ADK, call relationship | 6 | 25.0% → 58.3% | 0.111 → 0.279 | 715 → 735 ms | 733 → 849 ms |
| ADK, navigation | 6 | 66.7% → 100.0% | 0.583 → 0.756 | 748 → 4 ms | 781 → 7 ms |
| Flask, all | 24 | 83.3% → 91.7% | 0.686 → 0.823 | 722 → 481 ms | 780 → 747 ms |
| Flask, architecture | 8 | 75.0% → 75.0% | 0.578 → 0.578 | 719 → 721 ms | 780 → 758 ms |
| Flask, call relationship | 8 | 100.0% → 100.0% | 0.875 → 1.000 | 721 → 720 ms | 796 → 741 ms |
| Flask, navigation | 8 | 75.0% → 100.0% | 0.604 → 0.891 | 725 → 4 ms | 757 → 6 ms |

The aggregate speed is sensitive to how often questions take the exact navigation route. The Flask call-relationship baseline already recalled all eight labels. The candidate moved all of them to rank one. Flask architecture recall stayed at 75%.

## Answers

The answer experiment shares a single `call_sites` retrieval across each pair. It compares v0.20 focused model answering with the same answering configuration plus the Python direct call path. The model is Qwen2.5 7B with temperature zero and a 256-token budget. The direct path activates for a narrow named-caller query with an indexed, parseable caller body and an explicit call match. It prints the syntactic callee expression, including its receiver, with the original excerpt citation. Runtime dispatch and questions about conditions require the normal answer route.

Codex reviewed delivered answers against the pinned source with the v0.19 rubric. The ADK answer set has seven cases from development. Flask has eight previously unseen named-call cases, separate from ADK development. Neither review has been independently replicated.

| Repository | Cases | Direct path activations | Fully supported | Unsupported delivered | Abstentions |
| --- | ---: | ---: | ---: | ---: | ---: |
| ADK | 7 | 1 | 3 → 4 | 2 → 2 | 2 → 1 |
| Flask | 8 | 8 | 3 → 8 | 0 → 0 | 5 → 0 |

- ADK: 1/1 activated answers were fully supported. The paired median answer time on these cases changed from 2.00 s to 0.40 ms. These times start after retrieval.
- Flask: 8/8 activated answers were fully supported. The paired median answer time on these cases changed from 1.86 s to 0.35 ms. These times start after retrieval.

The direct path fixed the ADK CallbackContext same-name delegation error. Two unsupported ADK answers still came through model fallback. The timing comparison for direct answers uses only the cases that reached that path. The retrieval timing table includes all questions in each test set. Both corpora are Python projects, and the question sets are small and deliberately stratified.

## Reproduce

Index one pinned checkout at a time with `CODEATLAS_EMBEDDING_PROVIDER=ollama` and `CODEATLAS_EMBEDDING_MODEL=bge-m3`. Select its separate state directory and use the corresponding dataset above.

```text
codeatlas benchmark-paired <retrieval-dataset> --repo <repo> --baseline hybrid_diverse --candidate navigation_and_calls --split test --top-k 10 --repeats 2 --output <retrieval.json>
codeatlas trace-answer-audit <answer-dataset> --repo <repo> --category call_relationship --baseline call_sites --candidate call_sites --candidate-direct-call-sites --top-k 10 --output <trace.json>
codeatlas prepare-answer-review <trace.json> --output <review.json>
codeatlas summarize-answer-audit <trace.json> --review <review.json> --output <summary.json>
```

For the answer experiment, enable `CODEATLAS_FOCUS_CALL_SITES=true` and set the model, temperature, and token limit as above. To try the new application path, enable `CODEATLAS_DIRECT_CALL_SITES` and `CODEATLAS_SCOPED_CALLS_ENABLED`. They default to off.
