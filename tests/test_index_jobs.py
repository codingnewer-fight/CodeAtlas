from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from codeatlas import service
from codeatlas.ann import PersistentVectorIndex
from codeatlas.embeddings import HashingEmbedder
from codeatlas.index_jobs import IndexJobManager
from codeatlas.indexer import IndexingCancelled, IndexProgress, RepositoryIndexer
from codeatlas.models import IndexStats
from codeatlas.storage import Storage


def _wait_for_terminal(manager: IndexJobManager, job_id: str, timeout: float = 3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = manager.get(job_id)
        if job.status in {"completed", "failed", "cancelled"}:
            return job
        time.sleep(0.01)
    raise AssertionError(f"Index job {job_id} did not finish")


def test_indexer_reports_file_and_vector_progress(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "auth.py").write_text("def login():\n    return True\n", encoding="utf-8")
    (repository / "cache.py").write_text("def clear():\n    return None\n", encoding="utf-8")
    storage = Storage(tmp_path / "state" / "index.db")
    vectors = PersistentVectorIndex(tmp_path / "state" / "vectors")
    indexer = RepositoryIndexer(storage, HashingEmbedder(), vector_index=vectors)
    events: list[IndexProgress] = []

    stats = indexer.index(repository, progress=events.append)

    assert stats.added_files == 2
    assert events[0].phase == "discovering"
    assert events[-1].phase == "completed"
    assert events[-1].processed_files == 2
    assert events[-1].discovered_files == 2
    assert "vector_sync" in {event.phase for event in events}
    assert events[-1].stats.vector_index_added == 2


def test_cancelled_update_invalidates_stale_ann_and_can_resume(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    first = repository / "a.py"
    second = repository / "b.py"
    first.write_text("def alpha():\n    return 1\n", encoding="utf-8")
    second.write_text("def beta():\n    return 2\n", encoding="utf-8")
    storage = Storage(tmp_path / "state" / "index.db")
    vectors = PersistentVectorIndex(tmp_path / "state" / "vectors")
    indexer = RepositoryIndexer(storage, HashingEmbedder(), vector_index=vectors)
    indexer.index(repository)
    repository_id = storage.repository_id(str(repository.resolve()))
    assert vectors.exists(repository_id)

    first.write_text("def alpha_changed():\n    return 10\n", encoding="utf-8")
    second.write_text("def beta_changed():\n    return 20\n", encoding="utf-8")
    cancel = threading.Event()

    def on_progress(event: IndexProgress) -> None:
        if event.processed_files == 1:
            cancel.set()

    with pytest.raises(IndexingCancelled) as captured:
        indexer.index(repository, progress=on_progress, should_cancel=cancel.is_set)

    assert captured.value.stats.changed_files == 1
    assert not vectors.exists(repository_id)

    resumed = indexer.index(repository)
    assert resumed.changed_files == 1
    assert resumed.unchanged_files == 1
    assert vectors.exists(repository_id)


class _FailingOnSecondEmbed:
    def __init__(self) -> None:
        self.delegate = HashingEmbedder()
        self.calls = 0

    @property
    def identity(self) -> str:
        return self.delegate.identity

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("embedding service offline")
        return self.delegate.embed(texts)


def test_failed_partial_update_invalidates_stale_ann(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    first = repository / "a.py"
    second = repository / "b.py"
    first.write_text("def alpha():\n    return 1\n", encoding="utf-8")
    second.write_text("def beta():\n    return 2\n", encoding="utf-8")
    storage = Storage(tmp_path / "state" / "index.db")
    vectors = PersistentVectorIndex(tmp_path / "state" / "vectors")
    RepositoryIndexer(storage, HashingEmbedder(), vector_index=vectors).index(repository)
    repository_id = storage.repository_id(str(repository.resolve()))

    first.write_text("def alpha_changed():\n    return 10\n", encoding="utf-8")
    second.write_text("def beta_changed():\n    return 20\n", encoding="utf-8")
    failing = RepositoryIndexer(storage, _FailingOnSecondEmbed(), vector_index=vectors)

    with pytest.raises(RuntimeError, match="embedding service offline"):
        failing.index(repository)

    assert not vectors.exists(repository_id)


class _BlockingIndexer:
    def __init__(self) -> None:
        self.started = threading.Event()

    def index(self, repository: Path, *, progress, should_cancel):
        stats = IndexStats(repository=str(repository), discovered_files=10)
        progress(IndexProgress("indexing", 10, 0, "first.py", stats))
        self.started.set()
        while not should_cancel():
            time.sleep(0.005)
        raise IndexingCancelled(stats)


class _FailingIndexer:
    def index(self, repository: Path, *, progress, should_cancel):
        raise RuntimeError("embedding service offline")


def test_job_manager_deduplicates_and_cancels_active_repository(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    indexer = _BlockingIndexer()
    manager = IndexJobManager(
        runtime_factory=lambda: SimpleNamespace(indexer=indexer),
        max_workers=1,
    )
    try:
        first = manager.submit(repository)
        assert indexer.started.wait(timeout=1)
        duplicate = manager.submit(repository)
        assert duplicate.id == first.id

        requested = manager.cancel(first.id)
        assert requested.cancel_requested is True
        finished = _wait_for_terminal(manager, first.id)
        assert finished.status == "cancelled"
        assert finished.finished_at is not None
    finally:
        manager.shutdown()


def test_job_manager_exposes_background_failure_reason(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    manager = IndexJobManager(
        runtime_factory=lambda: SimpleNamespace(indexer=_FailingIndexer()),
        max_workers=1,
    )
    try:
        submitted = manager.submit(repository)
        finished = _wait_for_terminal(manager, submitted.id)
        assert finished.status == "failed"
        assert finished.phase == "failed"
        assert finished.error == "RuntimeError: embedding service offline"
        latest = manager.latest_for(repository)
        assert latest is not None
        assert latest.id == submitted.id
        assert latest.status == "failed"
    finally:
        manager.shutdown()


def test_background_index_api_returns_pollable_job(tmp_path: Path, monkeypatch) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "main.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    indexer = RepositoryIndexer(
        Storage(tmp_path / "state" / "index.db"),
        HashingEmbedder(),
    )
    manager = IndexJobManager(
        runtime_factory=lambda: SimpleNamespace(indexer=indexer),
        max_workers=1,
    )
    monkeypatch.setattr(service, "index_jobs", manager)
    try:
        submitted = service.start_index_job(service.IndexRequest(repository=str(repository)))
        job_id = str(submitted["id"])

        finished = _wait_for_terminal(manager, job_id)
        polled = service.get_index_job(job_id)
        assert polled["status"] == "completed"
        assert polled["progress"] == 1.0
        assert polled["stats"]["added_files"] == 1
        assert finished.stats is not None

        listed = service.list_index_jobs()
        assert listed["jobs"][0]["id"] == job_id
        with pytest.raises(HTTPException) as captured:
            service.get_index_job("missing")
        assert captured.value.status_code == 404

        routes = {route.path for route in service.app.routes}
        assert "/index/jobs" in routes
        assert "/index/jobs/{job_id}" in routes
        assert "/index/jobs/{job_id}/cancel" in routes
    finally:
        manager.shutdown()
