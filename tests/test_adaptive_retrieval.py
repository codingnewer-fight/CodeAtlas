from pathlib import Path

import pytest

from codeatlas.adaptive_retrieval import AdaptiveRetriever
from codeatlas.embeddings import HashingEmbedder
from codeatlas.indexer import RepositoryIndexer
from codeatlas.query_rewrite import MultiQueryRetriever
from codeatlas.retrieval import HybridRetriever
from codeatlas.runtime import build_runtime
from codeatlas.settings import Settings
from codeatlas.storage import Storage


class FakeRetriever:
    def __init__(self, label: str, *, empty: bool = False) -> None:
        self.label = label
        self.empty = empty
        self.calls: list[tuple[str, ...]] = []

    def search(self, repository: Path, query: str, *, top_k: int = 10):
        del repository, query, top_k
        self.calls.append(("single",))
        return [] if self.empty else [self.label]

    def search_many(self, repository: Path, queries, *, top_k: int = 10):
        del repository, top_k
        self.calls.append(tuple(queries))
        return [[] if self.empty else [self.label] for _ in queries]


def test_adaptive_routes_queries_and_falls_back() -> None:
    lexical = FakeRetriever("lexical", empty=True)
    hybrid = FakeRetriever("hybrid")
    graph = FakeRetriever("graph")
    retriever = AdaptiveRetriever(lexical, hybrid, graph)
    assert retriever.route("Where is `Runner` defined?") == "lexical"
    assert retriever.route("谁调用 `Runner.run_async`？") == "graph"
    assert retriever.route("How does authentication work?") == "hybrid"
    assert retriever.route("Where is `Runner` defined? " + "x" * 240) == "hybrid"
    route, hits = retriever.search_with_route(Path("repo"), "Where is `Runner`?", top_k=3)
    assert route == "hybrid_fallback"
    assert hits == ["hybrid"]


def test_adaptive_batches_queries_by_route() -> None:
    lexical = FakeRetriever("lexical", empty=True)
    hybrid = FakeRetriever("hybrid")
    graph = FakeRetriever("graph")
    retriever = AdaptiveRetriever(lexical, hybrid, graph)
    queries = (
        "Where is `Runner` defined?",
        "How does auth work?",
        "Where is `Session` defined?",
        "Who calls `Runner.run_async`?",
    )
    assert retriever.search_many(Path("repo"), queries) == [
        ["hybrid"],
        ["hybrid"],
        ["hybrid"],
        ["graph"],
    ]
    assert lexical.calls == [(queries[0], queries[2])]
    assert hybrid.calls == [(queries[1],), (queries[0], queries[2])]
    assert graph.calls == [(queries[3],)]
    with pytest.raises(ValueError, match="Top-K"):
        retriever.search_many(Path("repo"), queries, top_k=0)


def test_profile_records_stages_without_changing_hits(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "sample.py").write_text("def refresh_token():\n    return 1\n", encoding="utf-8")
    storage = Storage(tmp_path / "index.db")
    embedder = HashingEmbedder()
    RepositoryIndexer(storage, embedder).index(repository)
    retriever = HybridRetriever(storage, embedder, enable_graph=False)
    normal = retriever.search(repository, "refresh_token", top_k=1)
    hits, timings = retriever.search_with_profile(repository, "refresh_token", top_k=1)
    assert [hit.chunk.id for hit in hits] == [hit.chunk.id for hit in normal]
    assert {"total_ms", "embedding_ms", "lexical_ms", "vector_search_ms", "fusion_ms"} <= set(
        timings
    )
    assert all(value >= 0 for value in timings.values())


def test_runtime_opt_in_routes_queries_without_breaking_multi_query(tmp_path: Path) -> None:
    settings = Settings(
        state_dir=tmp_path,
        vector_backend="exact",
        embedding_provider="hashing",
        embedding_model="hashing",
        embedding_base_url="",
        embedding_api_key="",
        chat_provider="ollama",
        chat_model="qwen2.5:7b-instruct",
        chat_base_url="http://localhost:11434/v1",
        chat_api_key="ollama",
        adaptive_retrieval_enabled=True,
        query_rewrite_enabled=True,
    )
    runtime = build_runtime(settings)
    assert isinstance(runtime.query_retriever, MultiQueryRetriever)
    assert isinstance(runtime.query_retriever.retriever, AdaptiveRetriever)
    assert runtime.retriever is not runtime.query_retriever.retriever
