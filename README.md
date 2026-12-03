# CodeAtlas

面向大型代码仓库的增量索引、混合检索与可溯源智能问答系统。

CodeAtlas 的目标不是把代码简单切块后丢进向量库，而是建立一条可评测、可扩展的代码检索链路：

- Tree-sitter 多语言结构解析（Python、JS/TS、Java、Go、C/C++、Rust）
- SQLite FTS5/BM25 与向量检索
- 符号定义、调用边与代码图谱扩展
- BM25、向量、图谱三路 Reciprocal Rank Fusion（RRF）
- USearch/HNSW 持久化近似向量索引与增量同步
- 基于文件内容哈希的增量索引与删除同步
- 文件路径和行号级引用
- OpenAI 兼容 Embedding/Chat API
- CLI、FastAPI 与离线评测共用同一检索内核

当前版本已经完成 `v0.2` 的结构检索与持久化 ANN 基础：索引、检索、代码图谱、问答和评测共用同一存储与运行时。下一阶段将重点加入 Reranker、ANN 对照实验和真实大型仓库评测。

## 1. 快速开始

Windows PowerShell：

```powershell
D:\anaconda\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

对任意本地 Git 仓库建立索引：

```powershell
codeatlas index "D:\path\to\repository"
codeatlas search "认证失败后在哪里刷新 token" --repo "D:\path\to\repository" --top-k 8
```

默认使用零配置的 hashing embedding 和持久化 USearch 索引，适合跑通流程和单元测试。使用真实语义向量时：

```powershell
$env:CODEATLAS_EMBEDDING_PROVIDER = "openai"
$env:CODEATLAS_EMBEDDING_BASE_URL = "https://your-endpoint.example/v1"
$env:CODEATLAS_EMBEDDING_API_KEY = "..."
$env:CODEATLAS_EMBEDDING_MODEL = "your-embedding-model"
codeatlas index "D:\path\to\repository"
```

配置支持图片以外的 OpenAI 兼容 Chat API 后进行可溯源问答：

```powershell
$env:CODEATLAS_CHAT_BASE_URL = "https://your-endpoint.example/v1"
$env:CODEATLAS_CHAT_API_KEY = "..."
$env:CODEATLAS_CHAT_MODEL = "your-chat-model"
codeatlas ask "用户登录失败时系统会如何重试？" --repo "D:\path\to\repository"
```

启动 API：

```powershell
codeatlas serve --host 127.0.0.1 --port 8000
```

## 2. 系统架构

```text
Repository
   │  Git-aware discovery + content hash
   ▼
Language detection ──▶ Tree-sitter / symbol-aware chunking
   │
   ├──▶ SQLite FTS5 (BM25)
   └──▶ Embedding store ──▶ persistent USearch/HNSW
   └──▶ Symbol + call graph
              │
Query ────────┴──▶ Three-way RRF retrieval
                         │
                         ├──▶ Search results with path:line citations
                         └──▶ Context builder ─▶ LLM ─▶ grounded answer
```

详细设计见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)，评测规范见 [docs/EVALUATION.md](docs/EVALUATION.md)，后续计划见 [docs/ROADMAP.md](docs/ROADMAP.md)。

## 3. 离线评测

数据集为 JSONL，每行包含查询以及相关文件或符号：

```json
{"query":"token refresh retry", "relevant_files":["src/auth/refresh.py"], "relevant_symbols":["TokenService.refresh"]}
```

运行：

```powershell
codeatlas evaluate examples/eval.sample.jsonl --repo "D:\path\to\repository" `
  --top-k 10 --details --output reports\evaluation.json

codeatlas benchmark-ann examples/eval.sample.jsonl --repo "D:\path\to\repository" `
  --top-k 10 --output reports\ann-vs-exact.json
```

输出 Hit Rate@K、Recall@K、MRR、nDCG@K、P50/P95延迟和逐查询失败详情；`benchmark-ann`使用相同数据对比HNSW与精确余弦检索。

## 4. 开发与验证

```powershell
pytest
ruff check .
```

## 5. 设计原则

1. **检索先于生成**：搜索功能不依赖 LLM，可以独立评测。
2. **默认可运行**：没有模型 API 时仍可使用 BM25 + hashing embedding。
3. **结果可追溯**：所有上下文携带仓库相对路径和行号。
4. **增量优先**：重复索引只处理新增、修改和删除的文件。
5. **算法可替换**：Embedding、Chunker、Retriever 和生成模型均通过接口隔离。

小型数据集可切换为精确余弦扫描，便于进行 ANN 召回率对照实验：

```powershell
$env:CODEATLAS_VECTOR_BACKEND = "exact"
```

