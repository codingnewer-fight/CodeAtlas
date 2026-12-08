from pathlib import Path

from codeatlas.candidate_diagnostics import diagnose_candidates
from codeatlas.embeddings import HashingEmbedder
from codeatlas.models import CodeChunk
from codeatlas.retrieval import HybridRetriever


class CandidateStorage:
    def repository_id(self, path: str) -> int:
        return 1

    def lexical_search(self, repository_id: int, query: str, limit: int) -> list[CodeChunk]:
        return [
            CodeChunk(
                id=str(rank),
                relative_path=path,
                language="python",
                symbol="caller",
                kind="function",
                start_line=line,
                end_line=line + 2,
                content="target()",
                content_hash=str(rank),
            )
            for rank, (path, line) in enumerate(
                [("tests/test_caller.py", 5), ("src/caller.py", 10), ("src/caller.py", 20)]
            )
        ]


def test_call_ranking_exempts_requests_for_tests_and_preserves_candidates() -> None:
    retriever = HybridRetriever(
        CandidateStorage(),
        HashingEmbedder(),
        enable_vector=False,
        enable_graph=False,
        prefer_runtime_calls=True,
    )
    repo = Path("repo")
    hits, stages = retriever.search_with_candidates(repo, "Who calls target?", top_k=1)
    assert hits[0].chunk.relative_path == "src/caller.py"
    assert len(stages["lexical"]) == 3
    assert stages["lexical"][0].relative_path == "tests/test_caller.py"
    assert retriever.search(repo, "Which test calls target?", top_k=1)[0].chunk.relative_path == (
        "tests/test_caller.py"
    )


def test_diagnostics_distinguish_absent_candidate_and_file_limit(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        '{"query":"who calls target","category":"call_relationship",'
        '"relevant_locations":["src/caller.py:10","src/caller.py:21",'
        '"src/missing.py:1","tests/test_caller.py:7"]}\n',
        encoding="utf-8",
    )
    retriever = HybridRetriever(
        CandidateStorage(),
        HashingEmbedder(),
        enable_vector=False,
        enable_graph=False,
        prefer_runtime_calls=True,
        max_chunks_per_file=1,
    )
    result = diagnose_candidates(retriever, tmp_path, dataset, top_k=2)
    assert result["counts"] == {
        "returned": 2,
        "absent_from_candidates": 1,
        "displaced_by_file_limit": 1,
    }
    displaced = result["cases"][0]["labels"][1]
    assert displaced["label"] == "line:src/caller.py:21"
    assert displaced["ranks"] == {"lexical": 3, "before_file_limit": 2}
