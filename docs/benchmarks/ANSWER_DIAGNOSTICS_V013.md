# Answer evidence diagnostics (v0.13)

This stage investigates why the four-question v0.12 answer pilot produced citation refusals. It does not establish an answer-quality gain.

## Findings on the pinned ADK snapshot

- Repository: `google/adk-python` at `56775afc48ee54e9cbea441a6e0fa6c8a12891b9`; Ollama `bge-m3` retrieval and `qwen2.5:7b-instruct` generation.
- All ten retrieved chunks entered the LLM context for each of the four inspected questions. Context truncation did not explain their refusals.
- In a separate tagged pilot, a more explicit citation prompt at temperature 0 produced valid cited answers for 1/4 questions. The older prompt at temperature 0.1 had 2/4. Both prompt and temperature changed, so this is not a controlled comparison. The more explicit prompt was not adopted as the default.
- Raw output inspection separated three causes: an unsupported answer without citations; an evidence-insufficient response; and an answer that used single brackets around two exact supplied citation markers. The fourth answer included valid citations.

The single-bracket case demonstrates a formatting issue, but its raw answer also contains code advice that needs factual review. CodeAtlas therefore records `format_repairable` without automatically releasing the answer. A citation marker proves only that a cited excerpt was provided, not that every claim follows from it.

## Implementation

- Local RepoProbe traces now retain `generated_answer` separately from the guarded, user-visible `answer`. The public answer API continues to return only the guarded answer.
- A strict diagnostic recognizes a single-bracket `path:start-end` marker only when it exactly matches a citation in the supplied context and appears outside a fenced code block. It does not rewrite or approve the delivered answer.
- `trace-repoprobe --run-tag` isolates prompt and temperature experiments without overwriting earlier checkpoints. Summary output counts answers with repairable citation formatting.
- The answer comparison view exposes raw output and the formatting flag for per-question review.

## Next gate

Review the pending weak-label questions, then compare prompts with the same model, temperature, evidence and question set. Track citation refusals, factual correctness and judge failures independently. The four-question pilot and its raw outputs remain in the local benchmark workspace, not in this source repository.
