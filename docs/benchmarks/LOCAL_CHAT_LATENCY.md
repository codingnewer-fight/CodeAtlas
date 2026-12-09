# Local chat latency and answer review

The Web workspace reports elapsed time at three points in `/ask/stream`. The
`evidence` event carries `retrieval_ms`, the first text `delta` carries
`first_token_ms`, and `done` or `error` carries `total_ms`. All three use the same
server-side clock starting before retrieval. The browser displays the final
answer after citation validation. Requests completed without model text omit
the first-token measurement.

## Generation spot check

The comparison used the local ADK and Flask snapshots from
[the retrieval benchmark](LEXICAL_MODULE_RECALL.md), with both repositories in
the Web workspace catalog. Each pair used the same first eight retrieval hits,
no prior conversation, `qwen2.5:7b-instruct` at temperature 0.1, and the same
citation validation. Retrieval was performed before timing. The laptop's
Ollama runner was warmed before each pass, with the alternate prompt evaluated
in a separate pass after refinement. The baseline used a 40,000-character
source budget and a 2,048-token output limit. The compact pass used an
8,000-character source budget and a 512-token output limit.

To repeat the comparison, retrieve each question once from the pinned indexes
and reuse its first eight hits with `RepositoryAnswerer.stream_from_hits`.
Compare `baseline` with `compact` using the settings above. Measure from
generator iteration to the first `delta` and to the `done` event, and compare
the answer's claims with the cited source. The broad ADK question was
`这个仓库的核心执行流程是什么？`. The other two are the cases
`flask-lexical-holdout-5` and `adk-lexical-holdout-6` under `examples/evaluation`.

| Question | Baseline first text | Compact first text | Baseline total | Compact total |
| --- | ---: | ---: | ---: | ---: |
| ADK execution overview | 3.09 s | 2.65 s | 48.15 s | 20.37 s |
| Flask JSON response formatting | 1.68 s | 2.75 s | 14.96 s | 6.23 s |
| ADK no-candidate response | 2.20 s | 2.21 s | 30.78 s | 15.47 s |

All six answers passed the citation marker check. Manual review found that the
compact Flask answer reversed the formatting branch. The ADK no-candidate
question received a test excerpt without the runtime branch that returns
`UNKNOWN_ERROR`. The ADK overview also described an agent transfer without
stating its condition. Compact remains opt-in. These samples describe generation
time with a loaded model. General answer accuracy and cold-start time require
separate measurements.

## Retrieval in the combined catalog

Replaying the existing 12 holdout questions on the combined ADK and Flask Web
catalog produced 75.0% source-line Recall@10. ADK recovered four of six
questions and Flask recovered five of six. The catalog replay measures the
existing holdout on the demo indexes.
