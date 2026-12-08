# Same-evidence prompt ablation (v0.14)

## Setup

This is a four-question diagnostic pilot, not an answer-quality benchmark. Both runs used the pinned `google/adk-python` commit `56775afc48ee54e9cbea441a6e0fa6c8a12891b9`, RepoProbe catalog commit `5ac4212c5e26f9d0104d16f379cff727d9c35a1e`, Ollama BGE-M3, Qwen2.5 7B Instruct, temperature 0, `hybrid_diverse`, and top 10. The only intended intervention was `CODEATLAS_ANSWER_PROMPT_STYLE` (`baseline` versus `citation_map`). Each run has a separate tag and checkpoint. The paired comparator verified identical question text, ordered retrieved citation/preview pairs, and context citation lists for all four questions. It cannot verify full excerpt bytes because the trace records a preview.

| Prompt | Citation-valid final answers | Format-repairable raw answers |
| --- | ---: | ---: |
| baseline | 3/4 | 0/4 |
| citation_map | 1/4 | 1/4 |

One question gained a citation-valid answer with `citation_map`; three lost one. “Citation-valid” means the final answer contains an exact citation marker from the supplied context and no invalid markers. It does **not** mean the claim is supported, complete, or safe. The default remains `baseline` because this pilot does not justify changing it.

## Manual review

- `adk-python-0`: the baseline answer cites a real excerpt but invents `require_task_augmented_execution=True` and a `ToolContext(task_id=...)` configuration. The citation check accepts the marker but does not establish the proposed fix.
- `adk-python-1`: baseline says the excerpts are insufficient for the requested architecture comparison; citations point to related callback examples. Its citation-valid status is not an answer to the main question.
- `adk-python-2`: the baseline answer proposes `jwt.decode(..., options={"verify_signature": False})` for an authenticated CRUD flow. That is unsafe as authorization guidance, even though the answer contains an exact source citation. Do not use this example as implementation advice.
- `adk-python-3`: `citation_map` gives a cited answer about Runner reuse. Its sample global dictionary lacks lifecycle and concurrency handling, so it still needs engineering review.

## Reproduce

Set `CODEATLAS_EMBEDDING_PROVIDER=ollama`, `CODEATLAS_EMBEDDING_MODEL=bge-m3`, `CODEATLAS_CHAT_PROVIDER=ollama`, `CODEATLAS_CHAT_MODEL=qwen2.5:7b-instruct`, and `CODEATLAS_CHAT_TEMPERATURE=0`. Run twice, changing only the prompt style and run tag:

```text
CODEATLAS_ANSWER_PROMPT_STYLE=baseline
codeatlas trace-repoprobe adk-python --workspace <workspace> --catalog <catalog> --max-questions 4 --top-k 10 --answer --variant hybrid_diverse --run-tag baseline_t0_v014
CODEATLAS_ANSWER_PROMPT_STYLE=citation_map
codeatlas trace-repoprobe adk-python --workspace <workspace> --catalog <catalog> --max-questions 4 --top-k 10 --answer --variant hybrid_diverse --run-tag citation_map_t0_v014
codeatlas compare-answer-traces --baseline-answers <baseline.jsonl> --candidate-answers <citation_map.jsonl> --output <comparison.json>
```

Traces and generated answers remain in the local benchmark workspace; this repository stores only the method and summary. The next gate is a larger reviewed answer set and an evidence-entailment/safety check before presenting answer quality on a resume.
