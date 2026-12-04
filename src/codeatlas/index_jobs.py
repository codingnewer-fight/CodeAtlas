from __future__ import annotations

import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from codeatlas.indexer import IndexingCancelled, IndexProgress
from codeatlas.runtime import build_runtime

TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(slots=True, frozen=True)
class IndexJobSnapshot:
    id: str
    repository: str
    status: str
    phase: str
    progress: float
    discovered_files: int
    processed_files: int
    current_file: str | None
    cancel_requested: bool
    created_at: str
    started_at: str | None
    finished_at: str | None
    stats: dict[str, object] | None
    error: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class _IndexJobRecord:
    id: str
    repository: str
    status: str = "queued"
    phase: str = "queued"
    discovered_files: int = 0
    processed_files: int = 0
    current_file: str | None = None
    cancel_requested: bool = False
    created_at: str = field(default_factory=_timestamp)
    started_at: str | None = None
    finished_at: str | None = None
    stats: dict[str, object] | None = None
    error: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    future: Future[None] | None = None


class IndexJobManager:
    """Run repository indexing outside request threads with bounded concurrency."""

    def __init__(self, *, runtime_factory=build_runtime, max_workers: int = 1) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        self.runtime_factory = runtime_factory
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="codeatlas-index",
        )
        self._jobs: dict[str, _IndexJobRecord] = {}
        self._active_by_repository: dict[str, str] = {}
        self._lock = threading.RLock()

    def submit(self, repository: Path) -> IndexJobSnapshot:
        repository = repository.resolve()
        if not repository.is_dir():
            raise ValueError(f"Repository does not exist or is not a directory: {repository}")
        canonical = str(repository)
        with self._lock:
            active_id = self._active_by_repository.get(canonical)
            if active_id is not None:
                return self._snapshot(self._jobs[active_id])

            job_id = uuid.uuid4().hex
            record = _IndexJobRecord(id=job_id, repository=canonical)
            self._jobs[job_id] = record
            self._active_by_repository[canonical] = job_id
            record.future = self._executor.submit(self._run, job_id)
            return self._snapshot(record)

    def get(self, job_id: str) -> IndexJobSnapshot:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(job_id)
            return self._snapshot(record)

    def list(self, *, limit: int = 50) -> list[IndexJobSnapshot]:
        with self._lock:
            records = sorted(
                self._jobs.values(),
                key=lambda record: record.created_at,
                reverse=True,
            )[:limit]
            return [self._snapshot(record) for record in records]

    def active_for(self, repository: Path) -> IndexJobSnapshot | None:
        canonical = str(repository.resolve())
        with self._lock:
            job_id = self._active_by_repository.get(canonical)
            return self._snapshot(self._jobs[job_id]) if job_id is not None else None

    def latest_for(self, repository: Path) -> IndexJobSnapshot | None:
        canonical = str(repository.resolve())
        with self._lock:
            matches = [
                record for record in self._jobs.values() if record.repository == canonical
            ]
            if not matches:
                return None
            latest = max(matches, key=lambda record: record.created_at)
            return self._snapshot(latest)

    def cancel(self, job_id: str) -> IndexJobSnapshot:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(job_id)
            if record.status in TERMINAL_STATUSES:
                return self._snapshot(record)
            record.cancel_requested = True
            record.cancel_event.set()
            if record.status == "queued" and record.future is not None:
                if record.future.cancel():
                    record.status = "cancelled"
                    record.phase = "cancelled"
                    record.finished_at = _timestamp()
                    self._active_by_repository.pop(record.repository, None)
            return self._snapshot(record)

    def shutdown(self, *, wait: bool = True) -> None:
        with self._lock:
            for record in self._jobs.values():
                if record.status in TERMINAL_STATUSES:
                    continue
                record.cancel_requested = True
                record.cancel_event.set()
                if record.status == "queued" and record.future is not None:
                    if record.future.cancel():
                        record.status = "cancelled"
                        record.phase = "cancelled"
                        record.finished_at = _timestamp()
                        self._active_by_repository.pop(record.repository, None)
        self._executor.shutdown(wait=wait, cancel_futures=True)

    def _run(self, job_id: str) -> None:
        with self._lock:
            record = self._jobs[job_id]
            if record.status == "cancelled":
                return
            record.status = "running"
            record.phase = "starting"
            record.started_at = _timestamp()

        def on_progress(event: IndexProgress) -> None:
            with self._lock:
                current = self._jobs[job_id]
                current.phase = event.phase
                current.discovered_files = event.discovered_files
                current.processed_files = event.processed_files
                current.current_file = event.current_file
                current.stats = asdict(event.stats)

        try:
            runtime = self.runtime_factory()
            stats = runtime.indexer.index(
                Path(record.repository),
                progress=on_progress,
                should_cancel=record.cancel_event.is_set,
            )
        except IndexingCancelled as error:
            self._finish(
                job_id,
                status="cancelled",
                stats=asdict(error.stats),
            )
        except Exception as error:
            self._finish(job_id, status="failed", error=f"{type(error).__name__}: {error}")
        else:
            self._finish(job_id, status="completed", stats=asdict(stats))

    def _finish(
        self,
        job_id: str,
        *,
        status: str,
        stats: dict[str, object] | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            record = self._jobs[job_id]
            record.status = status
            record.phase = status
            record.current_file = None
            record.finished_at = _timestamp()
            record.error = error
            if stats is not None:
                record.stats = stats
            self._active_by_repository.pop(record.repository, None)

    @staticmethod
    def _snapshot(record: _IndexJobRecord) -> IndexJobSnapshot:
        if record.status == "completed":
            progress = 1.0
        elif record.discovered_files:
            progress = min(record.processed_files / record.discovered_files, 0.99)
        else:
            progress = 0.0
        return IndexJobSnapshot(
            id=record.id,
            repository=record.repository,
            status=record.status,
            phase=record.phase,
            progress=round(progress, 4),
            discovered_files=record.discovered_files,
            processed_files=record.processed_files,
            current_file=record.current_file,
            cancel_requested=record.cancel_requested,
            created_at=record.created_at,
            started_at=record.started_at,
            finished_at=record.finished_at,
            stats=dict(record.stats) if record.stats is not None else None,
            error=record.error,
        )
