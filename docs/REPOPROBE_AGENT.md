# RepoProbe Agent and checklist evaluation

CodeAtlas supports the official RepoProbe container contract:

- repository: `/app/repo`;
- question: `/tmp/prompt/prompt.txt`;
- final answer: stdout only;
- diagnostics: stderr;
- success: exit code `0`.

The adapter uses CodeAtlas hybrid retrieval, calls RepoProbe's in-container model gateway, and applies the normal citation guard before printing the final answer. It does not claim comparability with RepoProbe paper numbers: agent scaffolding, tool budget, model and judge must all be reported with results.

## 1. Install the adapter in RepoProbe

Copy [`integrations/repoprobe/agent.json`](../integrations/repoprobe/agent.json) over RepoProbe's `agent_configs/agent.json`.

Append [`Dockerfile.base.fragment`](../integrations/repoprobe/Dockerfile.base.fragment) to `agent_configs/Dockerfile.base`. Pin `CODEATLAS_REF` to the exact commit being evaluated rather than leaving it at `main` for a formal run.

Append [`Dockerfile.fragment`](../integrations/repoprobe/Dockerfile.fragment) after `COPY . /app` in `agent_configs/Dockerfile`. This builds the hashing/USearch index into the per-repository image once. Every question container then performs only an incremental freshness check before retrieval.

Build and smoke-test the official harness:

```bash
cd agent_configs
bash build_base_image.sh
cd ..

MODELS=<model> \
DATASET_DIR=./dataset/adk-python.csv \
bash scripts_agent/eval_models_multi_repo.sh
```

`repoprobe-agent` sends progress and index diagnostics to stderr. Stdout contains only the answer and therefore needs no `stdout_filters` rules.

## 2. Run the adapter outside Docker

The same contract can be tested locally against any repository:

```powershell
$env:REPOPROBE_MODEL = "qwen2.5:14b-instruct"
$env:REPOPROBE_GATEWAY_URL = "http://127.0.0.1:8730/api/chat"

codeatlas repoprobe-agent `
  --prompt-file .\question.txt `
  --repo D:\path\to\repository `
  --state-dir D:\benchmarks\state
```

Use `--no-index` only when the state directory already contains the exact repository snapshot. Formal results must record the repository commit, CodeAtlas commit, embedding configuration, top-k, model and agent configuration.

## 3. Score CodeAtlas answer traces

First generate answers against the pinned RepoProbe snapshot:

```powershell
$env:CODEATLAS_CHAT_PROVIDER = "ollama"
$env:CODEATLAS_CHAT_MODEL = "qwen2.5:14b-instruct"

codeatlas trace-repoprobe adk-python `
  --workspace "D:\benchmarks\CodeAtlas" `
  --top-k 12 --answer --resume --answer-attempts 2
```

Configure a judge separately. A different judge model is preferred; using the answer model as its own judge must be disclosed.

```powershell
$env:CODEATLAS_SCORING_MODEL = "qwen2.5:14b-instruct"
$env:CODEATLAS_SCORING_BASE_URL = "http://localhost:11434/v1"
$env:CODEATLAS_SCORING_API_KEY = "ollama"

codeatlas score-repoprobe adk-python `
  --workspace "D:\benchmarks\CodeAtlas" `
  --iterations 3 --resume
```

Outputs are written beside the answer traces:

```text
results/google__adk-python/<snapshot>/
├── repoprobe-question-answers.jsonl
├── repoprobe-checklist-scores.jsonl
├── repoprobe-checklist-summary.json
├── repoprobe-failure-analysis.json
└── repoprobe-benchmark-report.md
```

Each judge response must be strict JSON with integer component scores. CodeAtlas rejects fractional values, inconsistent totals, missing reasons and invalid boolean hallucination flags. Failed judge calls remain visible and do not silently become zero-score answers.

Answer and scoring runs atomically rewrite their JSONL checkpoint after every question. `--resume` skips completed rows and retries failed rows; use `--restart` when changing the model, Top-K or prompt configuration. Long local generations can be bounded with `CODEATLAS_CHAT_MAX_TOKENS`, `CODEATLAS_CHAT_TIMEOUT_SECONDS`, `CODEATLAS_SCORING_MAX_TOKENS` and `CODEATLAS_SCORING_TIMEOUT_SECONDS`.

### Compare two retrieval strategies through answers

Use the same pinned repository, question set, Top-K, answer model and prompt settings for both variants. `--variant` creates independent answer checkpoints. `--output-tag` creates independent judge checkpoints, and `--answers` selects the matching answer file:

For controlled comparisons set `CODEATLAS_CHAT_TEMPERATURE=0` for both answer runs. A changed answer model, temperature, Top-K or retrieval variant requires `--restart`; the answer runner rejects incompatible completed checkpoints.

Use `--run-tag <name>` on `trace-repoprobe` to keep prompt or temperature experiments in separate files. Answer traces retain the delivered answer and the raw model output locally. A `format_repairable` flag identifies single-bracket references to an exact supplied citation, but CodeAtlas still blocks the answer until it has valid citations; syntax alone does not establish factual support. Do not publish raw model output as a verified answer.

```powershell
$workspace = "D:\benchmarks\CodeAtlas"
$results = "$workspace\results\google__adk-python\<snapshot>"

codeatlas trace-repoprobe adk-python --workspace $workspace --answer `
  --variant hybrid_diverse --top-k 10 --restart
codeatlas trace-repoprobe adk-python --workspace $workspace --answer `
  --variant hybrid_graph_diverse --top-k 10 --restart

codeatlas score-repoprobe adk-python --workspace $workspace `
  --answers "$results\repoprobe-question-answers-hybrid_diverse.jsonl" `
  --output-tag hybrid_diverse --restart
codeatlas score-repoprobe adk-python --workspace $workspace `
  --answers "$results\repoprobe-question-answers-hybrid_graph_diverse.jsonl" `
  --output-tag hybrid_graph_diverse --restart

codeatlas compare-repoprobe-answers `
  --baseline-answers "$results\repoprobe-question-answers-hybrid_diverse.jsonl" `
  --candidate-answers "$results\repoprobe-question-answers-hybrid_graph_diverse.jsonl" `
  --baseline-scores "$results\repoprobe-checklist-scores-hybrid_diverse.jsonl" `
  --candidate-scores "$results\repoprobe-checklist-scores-hybrid_graph_diverse.jsonl" `
  --output "$results\answer-comparison.json"
```

The comparison checks matching question IDs, question text and scored answer text before computing a score delta. It reports which evidence was retrieved, which citations reached the LLM context, whether the answer passed citation checks, and whether Checklist scores improved or regressed. It preserves the raw judge score and also reports a `grounded_score`, which is zero for answers blocked by citation validation. If either judge call fails, that question is marked `unscored` rather than zero. The output is diagnostic: answer generation can vary even when both strategies retrieve identical evidence. Use a judge distinct from the answer model for substantive claims.

Generate an aggregate failure taxonomy and Markdown report after scoring:

```powershell
codeatlas analyze-repoprobe adk-python `
  --workspace "D:\benchmarks\CodeAtlas" `
  --catalog "D:\benchmarks\CodeAtlas\sources\RepoProbe"
```

## 4. Interpret the metrics separately

| Layer | Metric | Meaning |
|---|---|---|
| Retrieval | Recall/MRR/nDCG, latency | Whether useful files or chunks were retrieved efficiently |
| Grounding | Citation validity | Whether answer citations point to retrieved evidence |
| Correctness | Checklist normalized score | Whether the answer covers the benchmark's required facts |
| Reliability | Judge failures, hallucination rate | Whether evaluation completed and fabricated repository facts were detected |

A valid citation does not prove the claim is correct, and a high checklist score does not prove the retrieval stage was efficient. Report all layers together.
