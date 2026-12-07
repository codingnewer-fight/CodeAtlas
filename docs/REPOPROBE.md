# RepoProbe integration

CodeAtlas uses RepoProbe as a catalog of real repository snapshots and code-understanding questions. RepoProbe itself is not treated as the large target repository.

## One-command retrieval benchmark

Keep benchmark repositories and generated indexes outside the CodeAtlas source tree:

```powershell
codeatlas benchmark-repoprobe adk-python `
  --workspace "D:\benchmarks\CodeAtlas" `
  --max-commits 2000 `
  --max-cases 300 `
  --top-k 10
```

On the first run CodeAtlas:

1. clones the official RepoProbe catalog;
2. resolves `google/adk-python` and its recorded snapshot commit;
3. performs a full clone of the upstream repository;
4. refuses to switch snapshots if an existing checkout is dirty;
5. indexes the pinned snapshot in an isolated state directory;
6. exports RepoProbe questions, answers and checklists to JSONL;
7. generates Git-history query-to-file weak labels;
8. runs BM25, vector, hybrid and graph-expanded hybrid retrieval on the requested split;
9. writes a reproducible summary and detailed ablation report.

Use an existing RepoProbe checkout without another catalog clone:

```powershell
codeatlas benchmark-repoprobe adk-python `
  --workspace "D:\benchmarks\CodeAtlas" `
  --catalog "D:\benchmarks\RepoProbe"
```

## Output layout

```text
workspace/
├── sources/RepoProbe/
├── repositories/google__adk-python/
├── state/google__adk-python/<snapshot>/
└── results/google__adk-python/<snapshot>/
    ├── repoprobe-questions.jsonl
    ├── git-history.jsonl
    ├── ablation-test.json
    └── summary.json
```

The summary records the RepoProbe catalog commit, upstream URL and exact repository commit, embedding/vector configuration, whether the run was a cold start, file/language counts, chunks, symbols, edges, index update time, state size, generated dataset statistics and retrieval metrics.

## Interpretation limits

- The Git-history dataset measures retrieval and still requires human review of the held-out split.
- RepoProbe questions are exported but are not converted into file labels; they are intended for the later end-to-end answer benchmark.
- The default hashing embedder validates the pipeline but is not a strong semantic retrieval baseline. Formal results should use one fixed embedding configuration for every ablation.
- RepoProbe questions, reference answers and checklists retain their upstream dataset license and attribution. Generated local benchmark artifacts should not be copied into this repository without reviewing those terms.

## Question retrieval traces

Run every RepoProbe question through the indexed repository without calling an LLM:

```powershell
codeatlas trace-repoprobe adk-python `
  --workspace "D:\benchmarks\CodeAtlas" `
  --top-k 10 --retrieve-only
```

Each JSONL row contains question metadata, the reference answer and checklist, retrieval latency, distinct-file count, and ranked evidence with lexical/vector/graph ranks, citations, symbols and previews. The summary reports aggregate latency and component participation. These are trace statistics, not answer-correctness scores.

After configuring an OpenAI-compatible chat endpoint, reuse the same evidence to generate citation-grounded answers:

```powershell
$env:CODEATLAS_CHAT_BASE_URL = "https://your-endpoint.example/v1"
$env:CODEATLAS_CHAT_API_KEY = "..."
$env:CODEATLAS_CHAT_MODEL = "your-chat-model"

codeatlas trace-repoprobe adk-python `
  --workspace "D:\benchmarks\CodeAtlas" `
  --top-k 10 --answer --resume --answer-attempts 2
```

Answer mode audits every `[[path:start-end]]` marker against the retrieved evidence and reports missing or invented citations. Citation validity does not imply factual correctness; RepoProbe checklist scoring remains a separate stage.

## Agent contract and checklist scoring

CodeAtlas now includes a stdout-only `repoprobe-agent` entrypoint compatible with RepoProbe's container contract and an `integrations/repoprobe/agent.json` declaration. The per-repository Docker image should prebuild `/app/.codeatlas` once so question containers reuse the same index instead of indexing the repository for every question.

After producing grounded answer traces, configure a separate OpenAI-compatible judge and run:

```powershell
$env:CODEATLAS_SCORING_MODEL = "qwen2.5:14b-instruct"
$env:CODEATLAS_SCORING_BASE_URL = "http://localhost:11434/v1"
$env:CODEATLAS_SCORING_API_KEY = "ollama"

codeatlas score-repoprobe adk-python `
  --workspace "D:\benchmarks\CodeAtlas" `
  --iterations 3 --resume
```

The scorer writes per-question attempts plus aggregate normalized score, failure count, hallucination rate and citation-grounded rate. Both answer and scoring jobs checkpoint after every question and can resume failed runs.

Run `analyze-repoprobe` after scoring to generate an automatic failure taxonomy and aggregate Markdown report. Retrieval quality, citation validity and answer correctness remain separate metrics. Full container setup and interpretation guidance are in [REPOPROBE_AGENT.md](REPOPROBE_AGENT.md); the first complete local run is documented in [ADK_LARGE_REPO_V080.md](benchmarks/ADK_LARGE_REPO_V080.md).
