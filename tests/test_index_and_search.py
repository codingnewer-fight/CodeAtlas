from pathlib import Path

from codeatlas.embeddings import HashingEmbedder
from codeatlas.indexer import RepositoryIndexer
from codeatlas.retrieval import HybridRetriever
from codeatlas.storage import Storage


def test_index_search_and_incremental_update(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    auth = repository / "auth.py"
    auth.write_text(
        "def refresh_access_token(refresh_token: str):\n"
        "    \"\"\"Retry authentication using a refresh token.\"\"\"\n"
        "    return request_new_access_token(refresh_token)\n",
        encoding="utf-8",
    )
    (repository / "billing.py").write_text(
        "def calculate_invoice_total(items):\n    return sum(item.price for item in items)\n",
        encoding="utf-8",
    )

    storage = Storage(tmp_path / "state" / "index.db")
    embedder = HashingEmbedder()
    indexer = RepositoryIndexer(storage, embedder)
    retriever = HybridRetriever(storage, embedder)

    first = indexer.index(repository)
    assert first.added_files == 2
    assert first.indexed_chunks == 2
    hits = retriever.search(repository, "retry authentication refresh token", top_k=2)
    assert hits[0].chunk.relative_path == "auth.py"

    second = indexer.index(repository)
    assert second.unchanged_files == 2
    assert second.indexed_chunks == 0

    auth.write_text(
        "def rotate_session_secret(session_id: str):\n"
        "    \"\"\"Rotate the secret after a suspected credential leak.\"\"\"\n"
        "    return save_new_secret(session_id)\n",
        encoding="utf-8",
    )
    third = indexer.index(repository)
    assert third.changed_files == 1
    hits = retriever.search(repository, "rotate secret credential leak", top_k=2)
    assert hits[0].chunk.symbol == "rotate_session_secret"


def test_deleted_files_are_removed(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    obsolete = repository / "obsolete.py"
    obsolete.write_text("def legacy_parser():\n    return 'old format'\n", encoding="utf-8")
    storage = Storage(tmp_path / "index.db")
    embedder = HashingEmbedder()
    indexer = RepositoryIndexer(storage, embedder)
    retriever = HybridRetriever(storage, embedder)

    indexer.index(repository)
    obsolete.unlink()
    stats = indexer.index(repository)
    assert stats.deleted_files == 1
    assert retriever.search(repository, "legacy parser old format", top_k=5) == []

