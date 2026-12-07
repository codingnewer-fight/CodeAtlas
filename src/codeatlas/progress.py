from __future__ import annotations

from collections.abc import Callable

from codeatlas.indexer import IndexProgress


def index_progress_reporter(
    notify: Callable[[str], None],
    *,
    every_files: int = 25,
) -> Callable[[IndexProgress], None]:
    """Turn high-frequency index events into concise human-readable milestones."""

    if every_files < 1:
        raise ValueError("Index progress interval must be at least one file")
    last_processed = -1
    last_phase = ""

    def report(event: IndexProgress) -> None:
        nonlocal last_phase, last_processed
        if event.phase == "discovering":
            if last_phase != event.phase:
                notify("Index progress: discovering repository files")
        elif event.phase in {"indexing", "deleting"}:
            should_report = (
                last_processed < 0
                or event.processed_files == event.discovered_files
                or event.processed_files >= last_processed + every_files
            )
            if should_report:
                current = f" ({event.current_file})" if event.current_file else ""
                notify(
                    "Index progress: "
                    f"{event.processed_files}/{event.discovered_files} files{current}"
                )
                last_processed = event.processed_files
        elif event.phase == "vector_sync":
            if last_phase != event.phase:
                notify("Index progress: synchronizing the persistent vector index")
        elif event.phase == "completed":
            notify(
                "Index progress: complete; "
                f"{event.processed_files}/{event.discovered_files} files, "
                f"{event.stats.indexed_chunks} changed chunks, "
                f"{event.stats.elapsed_seconds:.1f}s"
            )
        elif event.phase in {"failed", "cancelled"}:
            notify(
                f"Index progress: {event.phase} after "
                f"{event.processed_files}/{event.discovered_files} files"
            )
        last_phase = event.phase

    return report
