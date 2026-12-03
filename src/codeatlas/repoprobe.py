from __future__ import annotations

import csv
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_REPOPROBE_URL = "https://github.com/Tencent-Hunyuan/RepoProbe.git"


@dataclass(slots=True, frozen=True)
class RepoProbeRepository:
    name: str
    url: str
    primary_language: str
    snapshot_commit: str
    snapshot_branch: str

    @property
    def short_name(self) -> str:
        return self.name.rsplit("/", maxsplit=1)[-1]

    @property
    def storage_name(self) -> str:
        return self.name.replace("/", "__")


@dataclass(slots=True, frozen=True)
class RepoProbeQuestion:
    repo_name: str
    question_id: str
    discussion_id: str
    taxonomy: str
    difficulty: str
    question: str
    answer: str
    checklist: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


class RepoProbeCatalog:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        metadata_path = self.root / "repos_info.json"
        dataset_dir = self.root / "dataset"
        if not metadata_path.is_file() or not dataset_dir.is_dir():
            raise ValueError(
                f"Not a RepoProbe catalog: expected repos_info.json and dataset/ in {self.root}"
            )
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.repositories = tuple(self._parse_repository(item) for item in payload)

    @staticmethod
    def _parse_repository(item: dict[str, object]) -> RepoProbeRepository:
        snapshot = item.get("snapshot")
        if not isinstance(snapshot, dict) or not isinstance(snapshot.get("git"), dict):
            raise ValueError(f"Invalid RepoProbe snapshot metadata for {item.get('name')}")
        git = snapshot["git"]
        assert isinstance(git, dict)
        return RepoProbeRepository(
            name=str(item["name"]),
            url=str(item["url"]),
            primary_language=str(item.get("primary_language", "")),
            snapshot_commit=str(git["head"]),
            snapshot_branch=str(git.get("branch", "")),
        )

    def find_repository(self, name: str) -> RepoProbeRepository:
        normalized = name.casefold().removesuffix(".csv")
        matches = [
            repository
            for repository in self.repositories
            if normalized
            in {
                repository.name.casefold(),
                repository.short_name.casefold(),
                repository.storage_name.casefold(),
            }
        ]
        if not matches:
            raise ValueError(f"Repository is not present in RepoProbe: {name}")
        if len(matches) > 1:
            options = ", ".join(repository.name for repository in matches)
            raise ValueError(f"Ambiguous RepoProbe repository '{name}': {options}")
        return matches[0]

    def load_questions(
        self, repository: RepoProbeRepository
    ) -> list[RepoProbeQuestion]:
        dataset_path = self.root / "dataset" / f"{repository.short_name}.csv"
        if not dataset_path.is_file():
            raise ValueError(f"RepoProbe dataset is missing: {dataset_path}")
        with dataset_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {
                "repo_name",
                "question_id",
                "discussion_id",
                "taxonomy",
                "difficulty",
                "question",
                "answer",
                "checklist",
            }
            missing = required - set(reader.fieldnames or ())
            if missing:
                raise ValueError(
                    f"RepoProbe dataset {dataset_path} is missing columns: "
                    f"{', '.join(sorted(missing))}"
                )
            questions = [
                RepoProbeQuestion(**{field: str(row.get(field, "")) for field in required})
                for row in reader
            ]
        if not questions:
            raise ValueError(f"RepoProbe dataset contains no questions: {dataset_path}")
        return questions


def _run_git(
    *arguments: str,
    cwd: Path | None = None,
    timeout: int = 600,
) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=cwd,
            check=True,
            capture_output=True,
            timeout=timeout,
        )
    except FileNotFoundError as error:
        raise ValueError("Git is not installed or is not available on PATH") from error
    except subprocess.CalledProcessError as error:
        message = error.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"Git command failed: {message or error}") from error
    except subprocess.TimeoutExpired as error:
        raise ValueError("Git command timed out") from error
    return result.stdout.decode("utf-8", errors="replace").strip()


def prepare_repoprobe_catalog(
    workspace: Path,
    *,
    source_url: str = DEFAULT_REPOPROBE_URL,
) -> Path:
    target = workspace.resolve() / "sources" / "RepoProbe"
    if target.exists():
        if not (target / ".git").exists():
            raise ValueError(f"RepoProbe target exists but is not a Git repository: {target}")
        return RepoProbeCatalog(target).root
    target.parent.mkdir(parents=True, exist_ok=True)
    _run_git("clone", "--depth", "1", source_url, str(target))
    return RepoProbeCatalog(target).root


def catalog_revision(catalog_root: Path) -> str:
    if not (catalog_root / ".git").exists():
        return ""
    return _run_git("rev-parse", "HEAD", cwd=catalog_root)


def prepare_pinned_repository(
    repository: RepoProbeRepository,
    workspace: Path,
) -> Path:
    target = workspace.resolve() / "repositories" / repository.storage_name
    if target.exists():
        if not (target / ".git").exists():
            raise ValueError(f"Benchmark target exists but is not a Git repository: {target}")
        actual_origin = _run_git("remote", "get-url", "origin", cwd=target)
        if actual_origin.rstrip("/").removesuffix(".git") != repository.url.rstrip(
            "/"
        ).removesuffix(".git"):
            raise ValueError(
                f"Benchmark target origin mismatch: expected {repository.url}, "
                f"found {actual_origin}"
            )
        if _run_git("status", "--porcelain", cwd=target):
            raise ValueError(f"Refusing to switch a dirty benchmark repository: {target}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        _run_git("clone", "--no-checkout", repository.url, str(target))

    try:
        _run_git("cat-file", "-e", f"{repository.snapshot_commit}^{{commit}}", cwd=target)
    except ValueError:
        _run_git("fetch", "origin", repository.snapshot_commit, cwd=target)
    _run_git("checkout", "--detach", repository.snapshot_commit, cwd=target)
    actual_commit = _run_git("rev-parse", "HEAD", cwd=target)
    if actual_commit != repository.snapshot_commit:
        raise ValueError(
            f"Snapshot checkout mismatch: expected {repository.snapshot_commit}, "
            f"found {actual_commit}"
        )
    return target


def write_questions_jsonl(
    questions: list[RepoProbeQuestion],
    output: Path,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    rendered = "".join(
        json.dumps(question.to_dict(), ensure_ascii=False) + "\n"
        for question in questions
    )
    temporary = output.with_name(f"{output.name}.tmp")
    temporary.write_text(rendered, encoding="utf-8")
    temporary.replace(output)
