from pathlib import Path

from codeatlas.ann import PersistentVectorIndex, vector_key_for
from codeatlas.models import CodeChunk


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

