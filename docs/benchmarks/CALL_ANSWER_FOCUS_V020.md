# Focused answers for a named call site (v0.20)

## Method

CodeAtlas records scoped call-site rank separately from general graph rank. When focus is enabled and a short English question identifies a single caller, the answerer uses up to three scoped hits if the first-ranked call site is present. The prompt shows the indexed symbol and asks the model to identify the direct call in the excerpt. Compound questions and questions without a first-ranked scoped hit keep their usual context. The same selection is used for answers, streaming, citation validation and evaluation traces.

This paired pilot uses the [seven questions from v0.19](../../examples/evaluation/adk-answer-audit-v019.jsonl) on ADK commit `56775afc48ee54e9cbea441a6e0fa6c8a12891b9`. It uses BGE-M3, Qwen2.5 7B, temperature 0, and a 256-token limit. Each pair shares a single `call_sites` Top-10 retrieval and alternates generation order. Each answer was reviewed by Codex against the pinned source using the v0.19 rubric. These are previously analyzed questions from one repository with one generation per variant and no independent reviewer.

## Results

| Variant | Citation format passed | Fully supported | Unsupported delivered | Unhelpful abstentions | Appropriate abstentions |
| --- | ---: | ---: | ---: | ---: | ---: |
| call_sites | 3/7 | 2/7 | 1/7 | 3 | 1 |
| call_sites_focused | 6/7 | 4/7 | 2/7 | 1 | 0 |

Focus activated on 5 of 7 questions and reduced each activated context from ten excerpts to two. Both variants had complete labeled evidence on five questions, partial evidence on one, and no labeled evidence on one. Two previously unsupported or blocked answers became fully supported. No fully supported answer was lost. The median answer-stage wall time on the five activated cases was 5.5 s with full context and 2.1 s with focus. Those timings include local model and response-length variation and describe this run.

- The focused answers correctly identified the web server's direct memory update and artifact saving calls, which full-context answers either missed or misattributed.
- The model still mistook `CallbackContext.save_artifact` for a self-call because the caller and downstream method share a name.
- The Runner rewind case had identical context with focus enabled and disabled. One generation abstained, while the other produced an unsupported explanation. This change cannot be attributed to the focus path.

## Reproduce

Set `CODEATLAS_STATE_DIR` to the pinned BGE-M3 index and configure the local Ollama chat provider. Set `CODEATLAS_CHAT_TEMPERATURE=0`, `CODEATLAS_CHAT_MAX_TOKENS=256`, and `CODEATLAS_ANSWER_PROMPT_STYLE=baseline`.

```text
codeatlas trace-answer-audit examples/evaluation/adk-answer-audit-v019.jsonl --repo <repo> --baseline call_sites --candidate call_sites --candidate-focus-call-sites --top-k 10 --output <trace.json>
codeatlas prepare-answer-review <trace.json> --output <review.json>
codeatlas summarize-answer-audit <trace.json> --review <review.json> --output <summary.json>
```

Fill the review sheet before summarizing. For the application, turn on `CODEATLAS_SCOPED_CALLS_ENABLED` and `CODEATLAS_FOCUS_CALL_SITES` to try focus. Both settings are opt-in. To mirror the `call_sites` variant, also turn on `CODEATLAS_CALL_SOURCE_RERANK_ENABLED` and disable `CODEATLAS_RETRIEVAL_GRAPH_ENABLED`.
