from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

from codeatlas.evaluation import load_cases


def _write_jsonl(rows: list[dict[str, object]], output: Path) -> None:
    if output.exists():
        raise ValueError(f"Refusing to overwrite an existing review file: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(output)


def prepare_review(
    dataset: Path, output: Path, *, split: str | None = None
) -> dict[str, object]:
    if dataset.resolve() == output.resolve():
        raise ValueError("Review output must differ from the source dataset")
    cases = load_cases(dataset, split=split)
    if not cases:
        raise ValueError("Dataset contains no cases to review")
    rows: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for index, case in enumerate(cases, start=1):
        case_id = case.case_id or f"row-{index:04d}"
        if case_id in seen_ids:
            raise ValueError(f"Duplicate case ID in review source: {case_id}")
        seen_ids.add(case_id)
        rows.append(
            {
                "id": case_id,
                "query": case.query,
                "split": case.split,
                "commit": case.commit,
                "suggested_relevant_files": list(case.relevant_files),
                "suggested_relevant_symbols": list(case.relevant_symbols),
                "decision": "pending",
                "relevant_files": [],
                "relevant_symbols": [],
                "notes": "",
            }
        )
    _write_jsonl(rows, output)
    return {"total": len(rows), "pending": len(rows), "output": str(output.resolve())}


def _reviewed_labels(row: dict[str, object], name: str, line_number: int) -> list[str]:
    values = row.get(name)
    if not isinstance(values, list) or any(
        not isinstance(value, str) or not value.strip() for value in values
    ):
        raise ValueError(f"Line {line_number}: {name} must be a list of nonempty strings")
    cleaned = [value.strip() for value in values]
    if name == "relevant_files":
        cleaned = [path.replace("\\", "/") for path in cleaned]
        for normalized in cleaned:
            parts = PurePosixPath(normalized).parts
            if (
                normalized.startswith("/")
                or ":" in normalized
                or ".." in parts
                or normalized == "."
                or normalized != PurePosixPath(normalized).as_posix()
            ):
                raise ValueError(
                    f"Line {line_number}: invalid repository-relative path: {normalized}"
                )
    return sorted(set(cleaned))


def finalize_review(review: Path, output: Path) -> dict[str, object]:
    if review.resolve() == output.resolve():
        raise ValueError("Final dataset must differ from the review file")
    rows: list[dict[str, object]] = []
    rejected = 0
    seen_ids: set[str] = set()
    for line_number, line in enumerate(review.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON on line {line_number}: {error.msg}") from error
        if not isinstance(row, dict):
            raise ValueError(f"Line {line_number}: expected a JSON object")
        decision = row.get("decision")
        if decision == "pending":
            raise ValueError(f"Line {line_number}: review is still pending")
        if decision not in {"accept", "reject"}:
            raise ValueError(f"Line {line_number}: decision must be accept or reject")
        if decision == "reject":
            rejected += 1
            continue
        case_id = str(row.get("id", "")).strip()
        query = str(row.get("query", "")).strip()
        if not case_id or not query:
            raise ValueError(f"Line {line_number}: accepted case needs an ID and query")
        if case_id in seen_ids:
            raise ValueError(f"Line {line_number}: duplicate case ID: {case_id}")
        seen_ids.add(case_id)
        files = _reviewed_labels(row, "relevant_files", line_number)
        symbols = _reviewed_labels(row, "relevant_symbols", line_number)
        if not files and not symbols:
            raise ValueError(f"Line {line_number}: accepted case needs reviewed labels")
        rows.append(
            {
                "id": case_id,
                "query": query,
                "split": str(row.get("split", "")),
                "commit": str(row.get("commit", "")),
                "relevant_files": files,
                "relevant_symbols": symbols,
                "reviewed": True,
            }
        )
    if not rows:
        raise ValueError("Review contains no accepted cases")
    _write_jsonl(rows, output)
    return {
        "accepted": len(rows),
        "rejected": rejected,
        "output": str(output.resolve()),
    }
