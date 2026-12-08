from pathlib import Path

from codeatlas.embeddings import HashingEmbedder
from codeatlas.models import CodeChunk, SymbolDefinition, SymbolEdge
from codeatlas.retrieval import HybridRetriever
from codeatlas.storage import Storage


def test_scoped_call_expansion_returns_late_call_line_and_rejects_ambiguity(
    tmp_path: Path,
    monkeypatch,
) -> None:
    storage = Storage(tmp_path / "state.db")
    repo = tmp_path / "repo"
    repository_id = storage.ensure_repository(str(repo.resolve()), "hashing-v1-384")

    def add_file(path: str, number: int) -> CodeChunk:
        head = CodeChunk(
            id=f"{number * 2:016x}",
            relative_path=path,
            language="python",
            symbol="Worker.fetch#1",
            kind="function",
            start_line=1,
            end_line=40,
            content="def fetch():",
            content_hash="a",
        )
        later = CodeChunk(
            id=f"{number * 2 + 1:016x}",
            relative_path=path,
            language="python",
            symbol="Worker.fetch#2",
            kind="function",
            start_line=41,
            end_line=90,
            content="load_record()",
            content_hash="b",
        )
        storage.replace_file(
            repository_id=repository_id,
            relative_path=path,
            language="python",
            content_hash=str(number),
            size_bytes=300,
            chunks=[head, later],
            definitions=[SymbolDefinition("Worker", "Worker", "class", 1, 90)],
            edges=[SymbolEdge("Worker.fetch", "load_record", "call", 80)],
        )
        return head

    seed = add_file("worker.py", 1)
    monkeypatch.setattr(storage, "lexical_search", lambda *_args: [seed])
    retriever = HybridRetriever(
        storage,
        HashingEmbedder(),
        enable_vector=False,
        enable_graph=False,
        enable_scoped_calls=True,
        max_chunks_per_file=2,
    )
    query = "Where does Worker call load_record?"
    hits, stages = retriever.search_with_candidates(repo, query, top_k=2)
    assert stages["lexical"] == [seed]
    assert [chunk.id for chunk in stages["call_sites"]] == ["0000000000000003"]
    assert hits[0].chunk.start_line <= 80 <= hits[0].chunk.end_line
    assert hits[0].lexical_rank is None
    for query_without_scope in (
        "Who calls Worker.fetch?",
        "Which module calls Worker.fetch?",
        "Explain Worker behavior",
    ):
        _, stages = retriever.search_with_candidates(repo, query_without_scope, top_k=2)
        assert stages["call_sites"] == []
    add_file("other.py", 2)
    hits, stages = retriever.search_with_candidates(repo, query, top_k=2)
    assert stages["call_sites"] == []
    assert [hit.chunk.id for hit in hits] == [seed.id]
