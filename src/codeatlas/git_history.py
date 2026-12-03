from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from codeatlas.discovery import LANGUAGE_BY_SUFFIX

NON_CODE_LANGUAGES = {"config", "markdown", "rst"}
TRAILER_PREFIXES = (
    "change-id:",
    "co-authored-by:",
    "reviewed-by:",
    "reviewed-on:",
    "signed-off-by:",
    "tested-by:",
)


@dataclass(slots=True, frozen=True)
class GitHistoryCase:
    query: str
    relevant_files: tuple[str, ...]
    commit: str
    parent: str
    committed_at: str
    split: str = "train"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class GenerationStats:
    repository: str
    revision: str
    scanned_commits: int
    generated_cases: int
    split_counts: dict[str, int]
    language_counts: dict[str, int]
    skipped: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _git(repository: Path, *arguments: str) -> bytes:
    try:
        result = subprocess.run(
            ["git", "-C", str(repository), *arguments],
            check=True,
            capture_output=True,
            timeout=60,
        )
    except FileNotFoundError as error:
        raise ValueError("Git is not installed or is not available on PATH") from error
    except subprocess.CalledProcessError as error:
        message = error.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"Git command failed: {message or error}") from error
    except subprocess.TimeoutExpired as error:
        raise ValueError("Git command timed out") from error
    return result.stdout


def _clean_query(message: str, *, max_characters: int) -> str:
    lines: list[str] = []
    for line in message.replace("\r\n", "\n").splitlines():
        stripped = line.strip()
        if stripped.lower().startswith(TRAILER_PREFIXES):
            continue
        lines.append(stripped)
    return " ".join(" ".join(lines).split())[:max_characters].strip()


def _query_units(query: str) -> int:
    return len(re.findall(r"[A-Za-z0-9_]+|[\u3400-\u9fff]", query))


def _contains_path_leak(query: str, paths: tuple[str, ...]) -> bool:
    lowered = query.casefold()
    return any(
        candidate.casefold() in lowered
        for path in paths
        for candidate in (path, Path(path).name)
        if len(candidate) >= 4
    )


def _code_paths(
    repository: Path,
    raw_paths: list[str],
    *,
    existing_only: bool,
) -> tuple[tuple[str, ...], Counter[str]]:
    paths: list[str] = []
    languages: Counter[str] = Counter()
    for raw_path in raw_paths:
        path = Path(raw_path).as_posix()
        language = LANGUAGE_BY_SUFFIX.get(Path(path).suffix.lower())
        if language is None or language in NON_CODE_LANGUAGES:
            continue
        if existing_only and not (repository / path).is_file():
            continue
        paths.append(path)
        languages[language] += 1
    return tuple(sorted(set(paths))), languages


def _assign_chronological_splits(
    cases: list[GitHistoryCase],
    *,
    train_ratio: float,
    validation_ratio: float,
) -> list[GitHistoryCase]:
    if train_ratio < 0 or validation_ratio < 0 or train_ratio + validation_ratio > 1:
        raise ValueError("Split ratios must be non-negative and sum to at most 1")
    ordered = sorted(cases, key=lambda case: (case.committed_at, case.commit))
    assigned: list[GitHistoryCase] = []
    count = len(ordered)
    for index, case in enumerate(ordered):
        position = (index + 1) / count
        if position <= train_ratio:
            split = "train"
        elif position <= train_ratio + validation_ratio:
            split = "validation"
        else:
            split = "test"
        assigned.append(replace(case, split=split))
    return assigned


def generate_git_history_cases(
    repository: Path,
    *,
    revision: str = "HEAD",
    max_commits: int = 1000,
    max_cases: int = 200,
    min_files: int = 1,
    max_files: int = 10,
    min_query_units: int = 3,
    max_query_characters: int = 1000,
    since: str | None = None,
    until: str | None = None,
    existing_only: bool = True,
    exclude_path_leaks: bool = True,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
) -> tuple[list[GitHistoryCase], GenerationStats]:
    repository = repository.resolve()
    if not repository.is_dir():
        raise ValueError(f"Repository does not exist: {repository}")
    if _git(repository, "rev-parse", "--is-inside-work-tree").strip() != b"true":
        raise ValueError(f"Not a Git worktree: {repository}")
    if min_files < 1 or max_files < min_files:
        raise ValueError("File limits must satisfy 1 <= min_files <= max_files")
    if max_commits < 1 or max_cases < 1:
        raise ValueError("Commit and case limits must be positive")

    rev_list = ["rev-list", "--no-merges", f"--max-count={max_commits}"]
    if since:
        rev_list.append(f"--since={since}")
    if until:
        rev_list.append(f"--until={until}")
    rev_list.append(revision)
    commits = [
        item for item in _git(repository, *rev_list).decode("ascii").splitlines() if item
    ]

    cases: list[GitHistoryCase] = []
    skipped: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    scanned_commits = 0
    for commit in commits:
        scanned_commits += 1
        metadata = _git(
            repository,
            "show",
            "-s",
            "--format=%H%x00%P%x00%aI%x00%B",
            commit,
        ).decode("utf-8", errors="replace")
        sha, parents, committed_at, message = metadata.split("\0", maxsplit=3)
        parent_items = parents.split()
        if not parent_items:
            skipped["root_commit"] += 1
            continue
        if len(parent_items) > 1:
            skipped["merge_commit"] += 1
            continue

        changed = _git(
            repository,
            "diff-tree",
            "--root",
            "--no-commit-id",
            "--name-only",
            "-r",
            "-z",
            "--diff-filter=AMR",
            "-M",
            commit,
        ).decode("utf-8", errors="replace")
        raw_paths = [item for item in changed.split("\0") if item]
        paths, languages = _code_paths(
            repository,
            raw_paths,
            existing_only=existing_only,
        )
        if len(paths) < min_files:
            skipped["no_eligible_code_files"] += 1
            continue
        if len(paths) > max_files:
            skipped["too_many_files"] += 1
            continue

        query = _clean_query(message, max_characters=max_query_characters)
        if _query_units(query) < min_query_units:
            skipped["query_too_short"] += 1
            continue
        if exclude_path_leaks and _contains_path_leak(query, paths):
            skipped["path_leak"] += 1
            continue

        cases.append(
            GitHistoryCase(
                query=query,
                relevant_files=paths,
                commit=sha,
                parent=parent_items[0],
                committed_at=committed_at.strip(),
            )
        )
        language_counts.update(languages)
        if len(cases) >= max_cases:
            break

    assigned = _assign_chronological_splits(
        cases,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
    )
    split_counts = Counter(case.split for case in assigned)
    stats = GenerationStats(
        repository=str(repository),
        revision=revision,
        scanned_commits=scanned_commits,
        generated_cases=len(assigned),
        split_counts=dict(sorted(split_counts.items())),
        language_counts=dict(sorted(language_counts.items())),
        skipped=dict(sorted(skipped.items())),
    )
    return assigned, stats


def write_git_history_dataset(cases: list[GitHistoryCase], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    rendered = "".join(
        json.dumps(case.to_dict(), ensure_ascii=False) + "\n" for case in cases
    )
    temporary = output.with_name(f"{output.name}.tmp")
    temporary.write_text(rendered, encoding="utf-8")
    temporary.replace(output)
