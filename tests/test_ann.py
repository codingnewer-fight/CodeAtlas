from pathlib import Path

from codeatlas.ann import PersistentVectorIndex, vector_key_for
from codeatlas.models import CodeChunk
from codeatlas.storage import Storage


def make_chunk(chunk_id: str, embedding: tuple[float, ...]) -> CodeChunk:
    return CodeChunk(
        id=chunk_id,
        relative_path=f"{chunk_id}.py",
        language="python",
        symbol=chunk_id,
        kind="function",
        start_line=1,
        end_line=2,
        content=f"def {chunk_id}(): pass",
        content_hash=chunk_id,
        embedding=embedding,
    )


def test_persistent_ann_add_search_remove(tmp_path: Path) -> None:
    index = PersistentVectorIndex(tmp_path / "中文向量索引")
    first = make_chunk("1" * 64, (1.0, 0.0, 0.0))
    second = make_chunk("2" * 64, (0.0, 1.0, 0.0))

    initial = index.sync(7, [first, second])
    assert initial.added == 2
    assert initial.total == 2
    assert index.search(7, (1.0, 0.0, 0.0), 2)[0] == vector_key_for(first.id)

    reopened = PersistentVectorIndex(tmp_path / "中文向量索引")
    updated = reopened.sync(7, [second])
    assert updated.removed == 1
    assert updated.total == 1
    assert reopened.search(7, (0.0, 1.0, 0.0), 5) == [vector_key_for(second.id)]


def test_storage_resolves_vector_key_collisions(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "index.db")
    repository_id = storage.ensure_repository("repo", "test-embedding")
    first = make_chunk("1" * 64, (1.0, 0.0))
    second = make_chunk("9" + "1" * 63, (0.0, 1.0))
    assert vector_key_for(first.id) == vector_key_for(second.id)

    storage.replace_file(
        repository_id=repository_id,
        relative_path="first.py",
        language="python",
        content_hash="first",
        size_bytes=1,
        chunks=[first],
    )
    storage.replace_file(
        repository_id=repository_id,
        relative_path="second.py",
        language="python",
        content_hash="second",
        size_bytes=1,
        chunks=[second],
    )

    stored = storage.all_chunks(repository_id)
    keys = {chunk.vector_key for chunk in stored}
    assert len(keys) == 2
    assert vector_key_for(first.id) in keys

    index = PersistentVectorIndex(tmp_path / "vectors")
    stats = index.sync(repository_id, stored)
    assert stats.total == 2

