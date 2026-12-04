from __future__ import annotations

from pathlib import Path

from codeatlas.index_jobs import IndexJobSnapshot
from codeatlas.models import RepositoryRecord


def repository_payload(
    record: RepositoryRecord,
    active_job: IndexJobSnapshot | None = None,
    latest_job: IndexJobSnapshot | None = None,
) -> dict[str, object]:
    root = Path(record.root_path)
    if not root.exists():
        status = "missing"
    elif active_job is not None:
        status = active_job.status
    elif latest_job is not None and latest_job.status == "failed":
        status = "failed"
    elif record.file_count:
        status = "ready"
    else:
        status = "registered"
    return {
        "id": record.id,
        "name": root.name or record.root_path,
        "root_path": record.root_path,
        "source_exists": root.is_dir(),
        "status": status,
        "embedding_identity": record.embedding_identity,
        "index_version": record.index_version,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        "file_count": record.file_count,
        "chunk_count": record.chunk_count,
        "symbol_count": record.symbol_count,
        "edge_count": record.edge_count,
        "total_bytes": record.total_bytes,
        "languages": record.languages,
        "active_job": active_job.to_dict() if active_job is not None else None,
        "latest_job": latest_job.to_dict() if latest_job is not None else None,
    }


def source_excerpt(
    record: RepositoryRecord,
    relative_path: str,
    *,
    start_line: int,
    end_line: int,
    context_lines: int = 3,
    max_file_bytes: int = 2_000_000,
) -> dict[str, object]:
    root = Path(record.root_path).resolve()
    requested = Path(relative_path.replace("\\", "/"))
    if requested.is_absolute():
        raise ValueError("Source path must be repository-relative")
    target = (root / requested).resolve()
    try:
        target.relative_to(root)
    except ValueError as error:
        raise ValueError("Source path escapes the repository root") from error
    if not target.is_file():
        raise FileNotFoundError(f"Source file does not exist: {relative_path}")
    if target.stat().st_size > max_file_bytes:
        raise ValueError("Source file is too large to preview")

    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    total_lines = len(lines)
    requested_start = max(1, start_line)
    requested_end = max(requested_start, end_line)
    excerpt_start = max(1, requested_start - max(0, context_lines))
    excerpt_end = min(total_lines, requested_end + max(0, context_lines))
    numbered = [
        {"number": number, "text": lines[number - 1]}
        for number in range(excerpt_start, excerpt_end + 1)
    ]
    return {
        "path": requested.as_posix(),
        "start_line": excerpt_start,
        "end_line": excerpt_end,
        "highlight_start": requested_start,
        "highlight_end": min(requested_end, total_lines),
        "total_lines": total_lines,
        "lines": numbered,
    }
