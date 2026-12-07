from __future__ import annotations

from codeatlas.indexer import IndexProgress
from codeatlas.models import IndexStats
from codeatlas.progress import index_progress_reporter


def event(
    phase: str,
    *,
    discovered: int = 100,
    processed: int = 0,
    current: str | None = None,
    elapsed: float = 0.0,
) -> IndexProgress:
    stats = IndexStats(
        repository="repo",
        indexed_chunks=42,
        elapsed_seconds=elapsed,
    )
    return IndexProgress(
        phase=phase,
        discovered_files=discovered,
        processed_files=processed,
        current_file=current,
        stats=stats,
    )


def test_reports_index_milestones_without_per_file_noise() -> None:
    messages: list[str] = []
    report = index_progress_reporter(messages.append, every_files=25)

    report(event("discovering", discovered=0))
    report(event("indexing", processed=0, current="a.py"))
    for processed in range(1, 25):
        report(event("indexing", processed=processed, current=f"{processed}.py"))
    report(event("indexing", processed=25, current="25.py"))
    report(event("vector_sync", processed=100))
    report(event("completed", processed=100, elapsed=12.5))

    assert messages == [
        "Index progress: discovering repository files",
        "Index progress: 0/100 files (a.py)",
        "Index progress: 25/100 files (25.py)",
        "Index progress: synchronizing the persistent vector index",
        "Index progress: complete; 100/100 files, 42 changed chunks, 12.5s",
    ]


def test_rejects_invalid_progress_interval() -> None:
    try:
        index_progress_reporter(lambda message: None, every_files=0)
    except ValueError as error:
        assert "at least one" in str(error)
    else:
        raise AssertionError("expected invalid interval to fail")
