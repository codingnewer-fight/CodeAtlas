import hashlib
from pathlib import Path

from codeatlas.embeddings import HashingEmbedder
from codeatlas.focused_evidence import lexical_module_anchor, reserve_evidence_slots
from codeatlas.models import CodeChunk, SymbolDefinition
from codeatlas.retrieval import HybridRetriever
from codeatlas.storage import Storage


def _chunk(name: str, content: str, *, path: str | None = None) -> CodeChunk:
    return CodeChunk(
        id=hashlib.sha256(name.encode()).hexdigest(),
        relative_path=path or f"{name}.py",
        language="python",
        symbol=name,
        kind="function",
        start_line=1,
        end_line=4,
        content=content,
        content_hash=name,
        embedding=(1.0, 0.0),
    )


def test_call_evidence_brings_back_action_without_a_retrieval_round(tmp_path, monkeypatch) -> None:
    storage = Storage(tmp_path / "state.db")
    repo = Path(tmp_path / "repo")
    storage.ensure_repository(str(repo.resolve()), "test")
    seed = _chunk("dispatcher", "def dispatch():")
    filler = _chunk("other", "def other():")
    target = _chunk("session_history", "    await history.append_event(event)")
    monkeypatch.setattr(storage, "lexical_search", lambda *_: [seed, filler, target])
    single_pass = HybridRetriever(
        storage,
        HashingEmbedder(),
        enable_vector=False,
        enable_graph=False,
        enable_call_evidence=True,
    )
    hits, stages = single_pass.search_with_candidates(
        repo, "What hands execution events to session history?", top_k=2
    )
    assert [hit.chunk.id for hit in hits] == [seed.id, target.id]
    assert stages["call_evidence"] == [target]
    assert hits[-1].lexical_rank == 3
    _, stages = single_pass.search_with_candidates(
        repo, "Where does Runner.run_async call append_event?", top_k=2
    )
    assert "call_evidence" not in stages


def test_architecture_supplements_one_graph_hit_on_explanation(tmp_path, monkeypatch) -> None:
    storage = Storage(tmp_path / "state.db")
    repo = tmp_path / "repo"
    storage.ensure_repository(str(repo.resolve()), "test")
    seed = _chunk("workflow", "async def workflow():")
    filler = _chunk("other", "def other():")
    unrelated = _chunk("network", "def network(): return ip")
    target = _chunk("pause_workflow", "    if child.paused: pause_workflow()")
    lookups = []

    def graph(_repository_id, seed_ids, *, limit):
        lookups.append((seed_ids, limit))
        return [unrelated, target]

    monkeypatch.setattr(storage, "lexical_search", lambda *_: [seed, filler])
    monkeypatch.setattr(storage, "graph_neighbors", graph)
    retriever = HybridRetriever(
        storage,
        HashingEmbedder(),
        enable_vector=False,
        enable_graph=False,
        enable_architecture_evidence=True,
    )
    result, stages = retriever.search_with_candidates(
        repo, "How does a workflow pause when a child is paused?", top_k=2
    )
    assert [hit.chunk.id for hit in result] == [seed.id, target.id]
    assert result[-1].graph_rank == 2
    assert stages["architecture_evidence"] == [target]
    retriever.search(repo, "Where does Workflow.run call pause_workflow?", top_k=2)
    assert lookups == [([seed.id, filler.id], 16)]


def test_evidence_slots_do_not_displace_top_hit_or_bypass_file_limit() -> None:
    seed = _chunk("seed", "start", path="workflow.py")
    tail = _chunk("tail", "end")
    same_file = _chunk("same_file", "extra", path=seed.relative_path)
    other_file = _chunk("other_file", "useful")
    ranked, added = reserve_evidence_slots(
        [seed.id, tail.id],
        [same_file, other_file],
        {seed.id: seed, tail.id: tail},
        slots=2,
        max_chunks_per_file=1,
    )
    assert ranked == [seed.id, other_file.id]
    assert added == [other_file.id]


def test_module_evidence_fetches_source_without_vectors(tmp_path, monkeypatch) -> None:
    storage = Storage(tmp_path / "state.db")
    repo = Path(tmp_path / "repo")
    repository_id = storage.ensure_repository(str(repo.resolve()), "test")
    seed = _chunk("workflow", "def workflow():", path="workflow.py")
    filler = _chunk("restart", "def restart():", path="workflow.py")
    snippet = _chunk("resume_child", "    return workflow.resume(child)", path="workflow.py")
    storage.replace_file(
        repository_id=repository_id,
        relative_path="workflow.py",
        language="python",
        content_hash="file",
        size_bytes=200,
        chunks=[seed, filler, snippet],
        definitions=[SymbolDefinition("workflow", "workflow", "function", 1, 4)],
        edges=[],
    )
    monkeypatch.setattr(storage, "lexical_search", lambda *_: [seed, filler])
    retriever = HybridRetriever(
        storage,
        HashingEmbedder(),
        enable_vector=False,
        enable_graph=False,
        enable_module_evidence=True,
        max_chunks_per_file=2,
    )
    hits, stages = retriever.search_with_candidates(
        repo, "How does the workflow resume its child?", top_k=2
    )
    assert [hit.chunk.id for hit in hits] == [seed.id, snippet.id]
    assert stages["module_evidence"][0].id == snippet.id
    assert snippet.embedding == (1.0, 0.0)
    assert not hits[-1].chunk.embedding


def test_lexical_file_anchor_requires_a_complete_unambiguous_runtime_name() -> None:
    target = _chunk("tool", "", path="src/task_gateway.py")
    test = _chunk("test", "", path="tests/task_gateway.py")
    unrelated = _chunk("service", "", path="src/task_gateway_cache.py")
    query = "How does the task gateway open a session?"
    assert lexical_module_anchor(query, [test, unrelated, target], set()) == target.relative_path
    assert lexical_module_anchor(query, [target], {target.relative_path}) is None
    assert lexical_module_anchor("How does the task run?", [target], set()) is None
    duplicate = _chunk("duplicate", "", path="legacy/task_gateway.py")
    assert lexical_module_anchor(query, [target, duplicate], set()) is None


def test_lexical_anchor_replaces_only_one_bounded_source_file(tmp_path, monkeypatch) -> None:
    storage = Storage(tmp_path / "state.db")
    repo = tmp_path / "repo"
    storage.ensure_repository(str(repo.resolve()), "test")
    head = [_chunk(f"seed_{index}", "def seed():") for index in range(10)]
    anchor = _chunk("gateway", "    open_session()", path="src/task_gateway.py")
    source = _chunk("open_session", "    open_session()", path=anchor.relative_path)
    queries = []

    def source_chunks(_repository_id, paths, *, limit_per_file):
        queries.append((paths, limit_per_file))
        return [source]

    monkeypatch.setattr(storage, "lexical_search", lambda *_: [*head, anchor])
    monkeypatch.setattr(storage, "source_chunks_in_files", source_chunks)
    retriever = HybridRetriever(
        storage,
        HashingEmbedder(),
        enable_vector=False,
        enable_graph=False,
        enable_module_evidence=True,
        enable_lexical_module_anchor=True,
    )
    hits = retriever.search(repo, "How does the task gateway invoke its session handler?", top_k=10)
    assert queries == [([head[0].relative_path, head[1].relative_path, anchor.relative_path], 48)]
    assert hits[0].chunk.id == head[0].id
    assert hits[-1].chunk.id == source.id


def test_test_bridge_swaps_top_test_chunk_for_invoked_runtime_implementation(
    tmp_path, monkeypatch
) -> None:
    from codeatlas.models import SymbolEdge

    storage = Storage(tmp_path / "state.db")
    repo = tmp_path / "repo"
    repo_id = storage.ensure_repository(str(repo.resolve()), "test")

    impl = CodeChunk(
        id=hashlib.sha256(b"impl").hexdigest(),
        relative_path="src/models/llm_response.py",
        language="python",
        symbol="LlmResponse.create",
        kind="method",
        start_line=10,
        end_line=25,
        content=(
            "    @classmethod\n"
            "    def create(cls, resp):\n"
            "        return cls(error_code='UNKNOWN_ERROR')"
        ),
        content_hash="impl",
        embedding=(1.0, 0.0),
    )
    test_chunk = CodeChunk(
        id=hashlib.sha256(b"test").hexdigest(),
        relative_path="tests/models/test_llm_response.py",
        language="python",
        symbol="test_llm_response_create_no_candidates",
        kind="function",
        start_line=5,
        end_line=12,
        content=(
            "def test_llm_response_create_no_candidates():\n"
            "    return LlmResponse.create(resp)"
        ),
        content_hash="test",
        embedding=(1.0, 0.0),
    )
    other = _chunk("other", "def other(): pass", path="src/other.py")

    storage.replace_file(
        repository_id=repo_id,
        relative_path=impl.relative_path,
        language="python",
        content_hash="h1",
        size_bytes=100,
        chunks=[impl],
        definitions=[SymbolDefinition("create", "LlmResponse.create", "method", 10, 25)],
        edges=[],
    )
    storage.replace_file(
        repository_id=repo_id,
        relative_path=test_chunk.relative_path,
        language="python",
        content_hash="h2",
        size_bytes=100,
        chunks=[test_chunk],
        definitions=[
            SymbolDefinition(
                "test_llm_response_create_no_candidates",
                "test_llm_response_create_no_candidates",
                "function",
                5,
                12,
            )
        ],
        edges=[SymbolEdge("test_llm_response_create_no_candidates", "create", "call", 6)],
    )
    monkeypatch.setattr(storage, "lexical_search", lambda *_: [other, test_chunk])
    retriever = HybridRetriever(
        storage,
        HashingEmbedder(),
        enable_vector=False,
        enable_graph=False,
        enable_module_evidence=True,
    )

    hits, stages = retriever.search_with_candidates(
        repo, "LLM 响应没有候选结果时返回什么错误？", top_k=2
    )
    assert [hit.chunk.id for hit in hits] == [other.id, impl.id]
    assert stages["test_bridge"][0].id == impl.id
    assert not hits[-1].chunk.embedding

    # Explicit test queries must preserve the test chunk instead of swapping it.
    test_hits, test_stages = retriever.search_with_candidates(
        repo, "Where is the test for LlmResponse.create?", top_k=2
    )
    assert [hit.chunk.id for hit in test_hits] == [other.id, test_chunk.id]
    assert "test_bridge" not in test_stages
