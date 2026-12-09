# BGE-M3 CUDA backend comparison

CodeAtlas can call a local CUDA embedding service using its existing OpenAI-compatible provider.
The optional service runs in a separate Python environment. PyTorch and Transformers are only
needed in that environment. Start the service when indexing or benchmarking, then stop it with
Ctrl+C. Qwen is unnecessary for these retrieval comparisons.

## Start the embedding service

The service uses the upstream BGE-M3 [safetensors revision](https://huggingface.co/BAAI/bge-m3/tree/694b61558aea4ae2512ed8d0e189d5cf8adc2259).
It uses CUDA FP16 with SDPA, CLS pooling, and L2 normalization. It groups texts by token length
within a request, maintains input order, and warms up before accepting requests. It listens only
on `127.0.0.1` and keeps the model loaded while running.

From the repository root in PowerShell, using the existing CUDA-enabled Python environment:

```powershell
$gpuPython = 'D:\anaconda\envs\python312\python.exe'
$env:HF_HOME = 'D:\llm\hf_cache'
& $gpuPython integrations/bge_m3/serve.py --cache-dir 'D:\llm\hf_cache\hub'
```

If the official files are already in a local directory, pass `--model-dir <directory>` in
place of `--cache-dir`. The service verifies the local weight hash against the pinned file.
To use the backend directly from CodeAtlas, set `CODEATLAS_EMBEDDING_PROVIDER=openai`,
`CODEATLAS_EMBEDDING_BASE_URL=http://127.0.0.1:8765/v1`, and
`CODEATLAS_EMBEDDING_API_KEY=local`. Get the model ID from `GET /health` and set
`CODEATLAS_EMBEDDING_MODEL` to that value. Use a new `CODEATLAS_STATE_DIR` and index the
repository there. The local service model ID includes the revision and token limit.

## Run a paired comparison

Start Ollama with `bge-m3` available, then run the benchmark in the CodeAtlas environment, with
the backend service ready. Use the repository revisions listed in the
[v0.21 report](../../docs/benchmarks/CROSS_REPO_CALLS_V021.md).

```powershell
$base = 'D:\项目目录\CodeAtlas基准数据'
$codeatlasPython = '.\.venv\Scripts\python.exe'
& $codeatlasPython integrations/bge_m3/benchmark.py `
  --repo "$base\repositories\google__adk-python" `
  --dataset examples/evaluation/adk-navigation-v016.jsonl `
  --state-root .codeatlas/embedding-comparison/adk `
  --output .codeatlas/embedding-comparison/adk-hybrid.json
```

Repeat for `pallets__flask` with `examples/evaluation/flask-cross-repo-v021.jsonl` and a new
state root. Add `--variant navigation_and_calls` and choose a new output file to also measure the
production-style routing mix. An installed CodeAtlas package from this checkout or `PYTHONPATH=src`
is required.

Use an empty state root to measure cold indexing time. A repeat run with the same path reuses
both indexes and reports incremental index preparation. Each backend has its own SQLite database
and vector index. Results include the repository commit, dataset hash, backend identifiers,
indexing statistics, paired Recall@10 and latency, and independent stage profiles. The comparison
warms both models, alternates backend order, and uses a single outstanding query at a time.
It includes tokenization and HTTP overhead but excludes application-level query caching and
LLM generation. BM25 and embedding overlap, so stage timings should be read individually.

Record the installed Ollama model digest and context length with the result. The two services use
the same BGE-M3 model family, but may tokenize and truncate differently. Check source-line
recall and per-question differences before using results on a resume. Both models need enough
GPU memory during the paired test. Inspect `ollama ps` to confirm the Ollama placement and
use `nvidia-smi` to record the GPU and memory use.
