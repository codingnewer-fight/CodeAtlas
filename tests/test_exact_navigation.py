from pathlib import Path

from codeatlas.embeddings import HashingEmbedder
from codeatlas.evaluation import benchmark_paired
from codeatlas.exact_navigation import ExactNavigationRetriever
from codeatlas.indexer import RepositoryIndexer
from codeatlas.storage import Storage


class Fallback:
    def __init__(self):
        self.queries: list[str] = []

    def search(self, repository, query, *, top_k):
        self.queries.append(query)
        return []


def test_navigation_requires_unique_definition_or_file(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    (repository / "a").mkdir(parents=True)
    (repository / "b").mkdir()
    (repository / "a" / "module.py").write_text(
        "class Worker:\n    def run(self):\n        return 1\n", encoding="utf-8"
    )
    (repository / "b" / "module.py").write_text(
        "def run():\n    return 2\n", encoding="utf-8"
    )
    storage = Storage(tmp_path / "index.sqlite")
    RepositoryIndexer(storage, HashingEmbedder()).index(repository)
    fallback = Fallback()
    retriever = ExactNavigationRetriever(storage, fallback)

    route, hits = retriever.search_with_route(repository, "Where is Worker.run defined?")
    assert route == "exact_symbol"
    assert hits[0].chunk.relative_path == "a/module.py"
    assert hits[0].chunk.start_line <= 2 <= hits[0].chunk.end_line
    route, hits = retriever.search_with_route(repository, "定位 a/module.py", top_k=1)
    assert route == "exact_file"
    assert len(hits) == 1
    assert not fallback.queries
    for query in ("Where is run defined?", "Find missing_fn", "Find module.py"):
        assert retriever.search_with_route(repository, query) == ("fallback", [])
    assert fallback.queries == ["Where is run defined?", "Find missing_fn", "Find module.py"]
    assert retriever.search_with_route(repository, "Where is Worker.run called?") == (
        "hybrid", []
    )


def test_paired_metrics_require_the_labeled_line(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "worker.py").write_text(
        "def work():\n    return 1\n", encoding="utf-8"
    )
    storage = Storage(tmp_path / "idx.db")
    RepositoryIndexer(storage, HashingEmbedder()).index(repository)
    baseline = Fallback()
    candidate = ExactNavigationRetriever(storage, baseline)
    dataset = tmp_path / "questions.jsonl"
    dataset.write_text(
        '{"id":"one","query":"Find work","category":"navigation",'
        '"relevant_locations":["worker.py:1","worker.py:10"]}\n',
        encoding="utf-8",
    )
    result = benchmark_paired(
        baseline, candidate, repository, dataset,
        baseline_name="baseline", candidate_name="candidate", top_k=10, repeats=1,
    )
    assert result.candidate.recall_at_k == 0.5
    assert result.by_category["navigation"]["candidate"]["recall_at_k"] == 0.5
    assert result.cases[0].candidate_missed_labels == ("line:worker.py:10",)
    assert result.cases[0].candidate.route == "exact_symbol"
