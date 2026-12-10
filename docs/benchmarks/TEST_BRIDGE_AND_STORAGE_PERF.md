# Test-to-implementation graph bridge, storage read optimization, and answer grounding

Baseline commit: `078d65d` (`main`). Hardware: Intel Core i7-13700H, 16 GB RAM, NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM). Local Ollama `bge-m3:latest` (F16, resident on GPU) and `qwen2.5:7b-instruct` (Q4_K_M).

## What changed

1. **Test-to-implementation graph bridge (`focused_evidence.py`, `storage.py`, `retrieval.py`)**:
   When a runtime behavior question (not explicitly asking about tests/examples) retrieves a top-ranked unit test chunk (e.g., `tests/unittests/models/test_llm_response.py:91-107` at Vector Rank 1 on `adk-lexical-holdout-6`), CodeAtlas follows its indexed Tree-sitter `call` edges to runtime definitions, scores structural affinity (module-name stem alignment + qualified symbol invocation in the test body), and swaps a high-confidence runtime implementation chunk into the test chunk's slot without evicting runtime hits.
2. **Retrieval storage & runtime fast-path (`storage.py`, `retrieval.py`, `exact_navigation.py`, `service.py`, `answering.py`)**:
   - All retrieval queries (`lexical_search`, `chunks_by_vector_keys`, `exact_symbol`, `exact_file`, `scoped_call_sites`, `graph_neighbors`, `test_implementation_targets`) omit `embedding_json` and skip per-row JSON deserialization while remaining 100% compatible with existing v4 indexes.
   - Thread-local persistent SQLite connections with `WAL`, `synchronous=NORMAL`, `temp_store=MEMORY`, `cache_size=64MB`, `mmap_size=256MB`, and commit-free read paths.
   - Process-shared `ThreadPoolExecutor` for overlapping BM25/embedding, cached `repository_id` lookups, FastAPI `Runtime` caching keyed by `Settings`, and loopback `httpx.Client` reuse for chat requests.
3. **Conditional branch grounding & sub-range citation audit (`answering.py`, `grounding.py`, `scripts/Start-CodeAtlas.ps1`)**:
   - `SYSTEM_PROMPT` and `compact` instructions pair exact `if`/`else` conditions inline with their body action so 7B models do not flip negated flags (`compact is False`, `is None`, `not`).
   - `audit_citations` accepts line sub-ranges strictly contained within a supplied context chunk (e.g. `path:182-193` inside `path:139-193`) while still rejecting out-of-bounds or unretrieved citations.
   - `Start-CodeAtlas.ps1` sets `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` so `qwen2.5:7b-instruct` fits 100% in 8 GB VRAM (29/29 layers on GPU, 5.35 GiB VRAM, zero CPU offload).

## 82-question cross-repository retrieval benchmark

Same pinned checkouts (`google/adk-python@56775afc48ee`, 1,203 files / 8,757 chunks; `pallets/flask@2c1b30d0503c`, 181 files / 1,633 chunks), same v4 BGE-M3 indexes, Top-10, warmup, and 3 rotated repetitions (`navigation_and_lexical_module_evidence`):

| Slice | Questions | Hit@10 (Before → After) | Recall@10 (Before → After) | MRR (Before → After) | Mean (Before → After) | P50 (Before → After) | P95 (Before → After) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All (ADK + Flask)** | 82 | 89.0% → **90.2%** | 88.6% → **89.8%** | 0.576 → **0.580** | 167.5 → **131.9 ms** | 192.9 → **149.6 ms** | 226.7 → **191.3 ms** |
| **12-question replay split**\* | 12 | 75.0% → **83.3%** | 75.0% → **83.3%** | — → **0.511** | — → **153.6 ms** | — → **151.2 ms** | 223.0 → **173.4 ms** |
| ADK, all | 44 | — → **88.6%** | 86.4% → **88.6%** | — → **0.486** | — → **138.4 ms** | — → **154.5 ms** | 231.0 → **184.4 ms** |
| Flask, all | 38 | — → **92.1%** | 91.2% → **91.2%** | — → **0.688** | — → **124.4 ms** | — → **139.2 ms** | 221.0 → **202.4 ms** |
| Navigation | 14 | 100.0% → **100.0%** | 100.0% → **100.0%** | — → **0.833** | — → **0.6 ms** | — → **0.5 ms** | 12.0 → **0.8 ms** |
| Call relationship | 40 | 90.0% → **90.0%** | 90.0% → **90.0%** | — → **0.580** | — → **154.3 ms** | — → **152.3 ms** | 225.0 → **182.7 ms** |
| Architecture | 28 | — → **85.7%** | 81.0% → **84.5%** | — → **0.454** | — → **165.7 ms** | — → **160.0 ms** | 246.0 → **210.3 ms** |

\* Because `adk-lexical-holdout-6` and `flask-lexical-holdout-5` were diagnosed in this iteration, treat the 12-question split as a regression replay rather than an untouched holdout.

### Per-stage retrieval profile (same v4 indexes, no re-indexing)

| Stage | `adk-lexical-holdout-6` (Before → After) | `flask-lexical-holdout-5` (Before → After) |
| --- | ---: | ---: |
| `repository_lookup_ms` | 2.08 → **0.00 ms** | 3.37 → **0.00 ms** |
| `lexical_ms` | 74.08 → **25.49 ms** | 48.71 → **16.26 ms** |
| `vector_search_ms` | 29.62 → **1.54 ms** | 26.50 → **1.31 ms** |
| `test_bridge_ms` | — → **1.36 ms** | — → **0.37 ms** |
| `module_evidence_ms` | 30.27 → **22.29 ms** | 13.52 → **9.22 ms** |
| `total_ms` (incl. Ollama BGE-M3) | 187.88 → **156.70 ms** | 192.22 → **142.48 ms** |

## Failure case verification (`adk-lexical-holdout-6` & `flask-lexical-holdout-5`)

1. **`adk-lexical-holdout-6`**:
   - **Before**: `src/google/adk/models/llm_response.py:139-193` was absent from Top-200 BM25 and Top-200 Vector; Rank 3 (Vector Rank 1) was `tests/unittests/models/test_llm_response.py:91-107`, so answers missed the `UNKNOWN_ERROR` branch.
   - **After**: Test-to-implementation graph bridge resolves `LlmResponse.create` at **Rank 3** in both Top-10 and Top-8 (covering lines 179, 182, 189). Both `baseline` and `compact` accurately state the `prompt_feedback` (`block_reason` / `block_reason_message`) and `UNKNOWN_ERROR` branches with verified citations.
2. **`flask-lexical-holdout-5`**:
   - **Before**: `compact` flipped the branch condition (`compact is False` / `debug` → "compact separators").
   - **After**: Both `baseline` and `compact` accurately state that `(self.compact is None and self._app.debug) or self.compact is False` sets `indent=2`, and `else` sets `separators=(",", ":")`, with `grounded=true` and `precision=1.0`.
3. **End-to-end latency breakdown (8 GB RTX 4060)**:
   - With Qwen 7B resident (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, 29/29 layers on GPU): `compact` generation drops to **139–169 ms first token / 2.09–2.49 s total** (vs `baseline` 5.78–25.07 s).
   - Under alternating single-GPU `/ask/stream` requests where Ollama swaps `bge-m3` (1.7 GB) and `qwen2.5:7b-instruct` (5.35 GB), each request still pays ~4.1 s embedding load + ~13.5 s chat load (total ~19–25 s). Full co-residency without swapping requires either a separate lightweight/quantized embedding runtime or >10 GB VRAM.

## Remaining unresolved cases in the 12-question split

- `adk-lexical-holdout-4` (`load_artifacts_tool.py:114-120`, retry in user namespace): still missed in Top-10 retrieval.
- `flask-lexical-holdout-1` (`app.py:804,809`, exception handler dispatch & blueprint lookup): still missed in Top-10 retrieval.

## Reproduce

```powershell
$root = 'D:\项目目录\CodeAtlas基准数据'
python integrations/benchmarks/lexical_recall.py `
  --adk-repo "$root\repositories\google__adk-python" `
  --adk-state "$root\state\google__adk-python\56775afc48ee" `
  --flask-repo "$root\repositories\pallets__flask" `
  --flask-state "$root\state\pallets__flask\2c1b30d0503c" `
  --repeats 3 --output .codeatlas/lexical-module-after-fix.json
pytest
ruff check .
```
