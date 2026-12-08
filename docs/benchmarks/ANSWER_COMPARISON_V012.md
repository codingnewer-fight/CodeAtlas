# End-to-end answer comparison pilot (v0.12)

This pilot validates CodeAtlas's new variant-isolated answer traces, judge checkpoints, and per-question comparison. It is a pipeline check, not evidence that one retrieval strategy produces better answers overall.

## Setup

- Repository: `google/adk-python` snapshot `56775afc48ee54e9cbea441a6e0fa6c8a12891b9`; existing index: 1,203 files and 8,757 chunks.
- Retriever variants: `hybrid_diverse` and `hybrid_graph_diverse`, Top-K=10, two chunks per file.
- Retrieval-only diagnostic: the same 30 RepoProbe questions. The Top-10 evidence list changed for 20/30 questions; the first two questions had identical evidence.
- Answer pilot: the first four RepoProbe questions, local `qwen2.5:7b-instruct` with the then-default temperature 0.1. The first two answer checkpoints were resumed from the initial two-question run; questions 3 and 4 were newly generated for both variants.
- Judge: local `qwen2.5:14b-instruct`, one checklist pass per answer. The judge is separate from the answer model but is still a local model and may vary.

## Pilot observations

| Metric | Hybrid + diversity | Hybrid + graph + diversity |
| --- | ---: | ---: |
| Questions with an answer | 4/4 | 4/4 |
| Answers passing citation validation | 2/4 | 1/4 |
| Valid checklist judgments | 3/4 | 4/4 |

Three questions had a valid score in both variants. On these paired questions, the mean raw checklist score difference (graph minus no graph) was -0.033; the mean `grounded_score` difference was -0.100. Raw judge outcomes were one improvement, one regression, one tie, and one unscored question. After requiring citation grounding, the outcomes were zero improvements, one regression, two ties, and one unscored question. One answer became grounded and two lost grounding.

The raw judge considered one graph answer better even though CodeAtlas blocked that answer for failing citation validation. The new `grounded_score` retains the judge's raw score separately and assigns zero to blocked answers. This is a diagnostic metric for delivered answers, not a replacement for human correctness review.

The first two questions retrieved exactly the same evidence in both variants but produced different Qwen answers. Their answer differences cannot be attributed to graph expansion. Across all four questions, the evidence and LLM context changed for the last two only. The sample is too small and too variable for a general conclusion. The local results, including upstream question text and per-case traces, remain outside this source repository.

## Reliability fixes

- `trace-repoprobe --variant` and `score-repoprobe --output-tag` keep variant checkpoints independent. Score resume now requires the saved answer text to match the current trace.
- Answer traces record both retrieved citations and citations actually included in the LLM context. Citation validation now checks only the latter, preventing a truncated excerpt from legitimizing a citation.
- `compare-repoprobe-answers` checks question IDs, question text and scored answer text before comparing. Judge failures remain `unscored`.
- `CODEATLAS_CHAT_TEMPERATURE` is configurable. Future controlled comparisons should use 0 and restart old answer checkpoints when changing it.

## Next gate

Run repeated answers at temperature 0 on a larger, reviewed question set; use separate model or human review for correctness; and repeat on a second repository. Report retrieval, context inclusion, citation validity, judge failures and answer correctness separately. Do not present this four-question pilot as a resume performance claim.
