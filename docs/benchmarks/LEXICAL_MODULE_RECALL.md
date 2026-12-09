# Lexical module recall and cross-repository performance

## Change

The focused module pass normally reads source from three files near the top of the fused
ranking. The lexical variant can use one slot for a runtime file outside that shortlist if
every term in its compound filename appears in the question and BM25 retrieved the file.
An ambiguous filename is ignored. The pass still reads at most 48 chunks per file and
adds at most one source chunk. It uses the existing embedding and index. The extra rule
can activate a file lookup for an explanatory call query with a clear filename match.

## Test protocol

The three-way comparison uses the same ready ADK and Flask SQLite/USearch snapshots,
Ollama BGE-M3, Top 10, and three rotated repetitions. Each repository's embedding and
semantic query route are warmed before measurement. Results use one median retrieval
latency per question. Aggregate percentiles are recalculated from those medians.
Overall relevance metrics weight each question equally. BM25, embedding, SQLite
reads, and ranking are included in retrieval time.

The 70 existing questions are regression and diagnostic datasets used in prior work.
The 12 new questions were fixed before the lexical variant was tested and are reported
separately. They cover fresh source locations on the same two repositories, and
include six call and six architecture questions. This suite measures source-line
coverage rather than answer correctness.

| Label | Benchmark variant |
| --- | --- |
| v0.21 baseline | `navigation_and_calls` |
| Prior focused evidence | `navigation_and_focused_module_evidence` |
| Lexical file supplement | `navigation_and_lexical_module_evidence` |

## Overall retrieval results

| Variant | Questions | Hit@10 | Recall@10 | MRR | nDCG@10 | Mean | P50 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.21 baseline | 82 | 72.0% | 71.3% | 0.563 | 0.523 | 149.5 ms | 174.1 ms | 198.1 ms |
| Prior focused evidence | 82 | 86.6% | 86.2% | 0.573 | 0.559 | 167.5 ms | 193.1 ms | 227.7 ms |
| Lexical file supplement | 82 | 89.0% | 88.6% | 0.576 | 0.564 | 167.5 ms | 192.9 ms | 226.7 ms |

The candidate recovered two ADK questions that the previous variant missed, with
no per-question recall losses against that variant in this run. Both questions
needed source from `AgentTool.run_async`, whose file was present in BM25 but outside
the fused file shortlist. The 1 ms aggregate P95 difference between the two
focused variants is timing variation at this sample size.

The suite covers 1,203 files and 8,757 chunks in ADK, plus 181 files and 1,633 chunks
in Flask. Ollama reported the 567M BGE-M3 F16 model fully resident on a laptop RTX
4060 GPU. Times cover one sequential query at a time, with the existing HTTP
connection pool active in all three variants. They do not measure throughput,
cold indexing, or time to generate an answer.

### Dataset and question-type breakdown

| Dataset | Questions | Baseline recall | Prior recall | Lexical recall | Lexical P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ADK, all | 44 | 60.2% | 81.8% | 86.4% | 231 ms |
| ADK navigation regression | 18 | 75.0% | 94.4% | 94.4% | 225 ms |
| ADK call relationships v0.17 | 6 | 33.3% | 83.3% | 83.3% | 218 ms |
| ADK explicit calls v0.18 | 6 | 83.3% | 83.3% | 83.3% | 231 ms |
| ADK complex diagnostic set | 8 | 37.5% | 62.5% | 87.5% | 259 ms |
| ADK new holdout | 6 | 50.0% | 66.7% | 66.7% | 227 ms |
| Flask, all | 38 | 84.2% | 91.2% | 91.2% | 221 ms |
| Flask v0.21 regression | 24 | 91.7% | 91.7% | 91.7% | 201 ms |
| Flask complex diagnostic set | 8 | 75.0% | 95.8% | 95.8% | 230 ms |
| Flask new holdout | 6 | 66.7% | 83.3% | 83.3% | 219 ms |
| New holdout, both repositories | 12 | 58.3% | 75.0% | 75.0% | 223 ms |

Across both repositories, the lexical variant reached 100.0% recall for 14
navigation questions, 90.0% for 40 call questions, and 81.0% for 28 architecture
questions. Their P95 timings were 12, 225, and 246 ms. ADK architecture recall is
still 76.9% across its 13 architecture questions. The lexical rule did not improve
recall over prior focused evidence on the new holdout.

## End-to-end answer spot check

Four questions from the new holdout were run with the lexical variant, Top 8, the
standard streaming answer and citation guard, and local `qwen2.5:7b-instruct`
at temperature 0 with a 192-token output budget. Each row is one request.
First text includes retrieval and time to the first provisional token. Total time
ends when CodeAtlas sends the guarded result.

| Question | Retrieval | First text | Total | Citation guard |
| --- | ---: | ---: | ---: | --- |
| `adk-lexical-holdout-3` | 0.78 s | 18.81 s | 28.28 s | Passed |
| `adk-lexical-holdout-4` | 4.42 s | 21.01 s | 28.52 s | Blocked, missing citations |
| `flask-lexical-holdout-2` | 0.22 s | 16.61 s | 29.88 s | Blocked, invalid citations |
| `flask-lexical-holdout-5` | 4.01 s | 21.39 s | 44.53 s | Passed, response cut off at its end |

The artifact retry question's labeled source lines were missing from the
generation context. The session transaction question's labeled source line
was present despite the rejected citation. The two delivered responses had
source excerpts supporting their main conclusions. Four cases are a diagnostic
sample, with no estimate of general answer accuracy.

Ollama repeatedly loaded the BGE-M3 and Qwen runners during these requests, and
only 20 of Qwen's 29 layers were on the GPU. The timings include this mixed-model
behavior on the 8 GB laptop GPU. The separate retrieval-only test keeps BGE-M3
resident without Qwen. Both models were stopped after the measurements.

## Recreate the measurements

Use the pinned checkouts in the [v0.21 report](CROSS_REPO_CALLS_V021.md) and their
existing BGE-M3 indexes. Start Ollama when ready to measure.

```powershell
$root = 'D:\项目目录\CodeAtlas基准数据'
python integrations/benchmarks/lexical_recall.py `
  --adk-repo "$root\repositories\google__adk-python" `
  --adk-state "$root\state\google__adk-python\56775afc48ee" `
  --flask-repo "$root\repositories\pallets__flask" `
  --flask-state "$root\state\pallets__flask\2c1b30d0503c" `
  --repeats 3 --output .codeatlas/lexical-module-overall.json
```

The output contains dataset hashes, index sizes, model residency, metric slices,
and per-question timing samples. Application opt-in requires the same
[focused evidence settings](FOCUSED_EVIDENCE.md) plus:

```text
CODEATLAS_LEXICAL_MODULE_ANCHOR_ENABLED=true
```
