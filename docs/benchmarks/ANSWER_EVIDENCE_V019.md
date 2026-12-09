# Answer evidence review (v0.19)

## Method

We compare `call_source` with `call_sites` on [seven ADK questions](../../examples/evaluation/adk-answer-audit-v019.jsonl) at commit `56775afc48ee54e9cbea441a6e0fa6c8a12891b9`. Both use Ollama BGE-M3, Qwen2.5 7B Instruct, temperature 0, a 384-token generation limit, the baseline prompt and Top-10 retrieval. One answer was generated per variant and question. Pair order alternates. The six explicit calls reuse v0.18 retrieval questions. The seventh case asks about Runner's session lookup and already informed call-site development.

The trace distinguishes the original retrieval set from the excerpts selected for generation. Its ordered context records exact citation markers and a SHA-256 digest of the JSON-encoded content string for each excerpt. The review ID binds the repository commit, case, labels, variant, context and delivered answer. Context coverage counts preselected source lines and is a diagnostic proxy for evidence availability. Equivalent evidence in a different location may also support an answer.

Review the delivered answer against the question and cited source:

| Verdict | Apply when |
| --- | --- |
| `supported` | The answer completes the request, and its material claims follow from the cited excerpts. |
| `partial` | It answers a meaningful part with supported claims and leaves material details unresolved. |
| `unsupported` | It presents a material false or unsupported claim. Use this even if other claims are correct. |
| `appropriate_abstention` | The relevant evidence is missing, and the user receives no claimed answer. |
| `unhelpful_abstention` | Evidence sufficient for the question is present, but the user receives no useful answer. |

Mark generation errors separately. Exclude pending reviews and generation errors from the count of fully reviewed pairs. The review sheet requires an explanation for each completed verdict.

## Results

The source review was performed case by case by Codex against the pinned checkout. It has not been independently reviewed. Results below use the originally delivered answers before the fenced-citation fix.

| Variant | Questions | Complete context | Partial context | No labeled context | Citation format passed | Fully supported | Unsupported delivered | Unhelpful abstention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `call_source` | 7 | 3 | 0 | 4 | 6 | 2 | 4 | 1 |
| `call_sites` | 7 | 5 | 1 | 1 | 6 | 2 | 4 | 1 |

All 7 pairs were reviewed. Ordered model contexts changed in 5 pairs. No labeled line that reached retrieval was dropped by context assembly in either variant. Neither variant had a provider error.

- On the Runner question, scoped retrieval supplies the normal async session lookup at `runners.py:408`. The expanded version still cited the rewind method at lines 479–527 and labeled it as the normal async handler. The in-memory session service implementation line remained outside the context.
- On the web server's memory update and artifact save questions, the expanded context includes the required lines, but the answers cite different methods and make claims unsupported by those excerpts.
- Both variants blocked the CallbackContext save answer because the model cited a marker outside its supplied excerpts, even though the correct call appeared in both contexts.

The expanded variant made more labeled evidence available. It did not increase the number of fully supported delivered answers in this one-model, seven-question pilot. The outcomes point to evidence selection during generation and to missing evidence on specific questions.

### Fence guard follow-up

The citation parser now ignores markers in Markdown code fences, and the web UI leaves those markers as literal text. Offline replay of all 14 saved model outputs changed one delivered answer: the expanded Runner answer was blocked because its only citation was inside a code fence. The expanded variant then has 5/7 citation-valid and 3/7 unsupported delivered answers. The number of supported answers stays at 2/7. This replay measured a validation change without running generation again.

## Reproduce

Index the pinned checkout with BGE-M3, set `CODEATLAS_STATE_DIR` to that index, enable Ollama for embeddings and chat, and use `CODEATLAS_CHAT_MODEL=qwen2.5:7b-instruct`, `CODEATLAS_CHAT_TEMPERATURE=0`, `CODEATLAS_CHAT_MAX_TOKENS=384` and `CODEATLAS_ANSWER_PROMPT_STYLE=baseline`.

```text
codeatlas trace-answer-audit examples/evaluation/adk-answer-audit-v019.jsonl --repo <repo> --baseline call_source --candidate call_sites --top-k 10 --output <trace.json>
codeatlas prepare-answer-review <trace.json> --output <review.json>
codeatlas summarize-answer-audit <trace.json> --review <review.json> --output <summary.json>
```

Fill in the review verdict and notes before generating a final summary. The trace and reviewed output contain model responses or review details and are written to local paths chosen by the operator.
