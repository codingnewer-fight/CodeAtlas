from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from codeatlas.evaluation import benchmark_ablation
from codeatlas.git_history import generate_git_history_cases, write_git_history_dataset
from codeatlas.models import IndexStats
from codeatlas.progress import index_progress_reporter
from codeatlas.repoprobe import (
    DEFAULT_REPOPROBE_URL,
    RepoProbeCatalog,
    RepoProbeRepository,
    catalog_revision,
    prepare_pinned_repository,
    prepare_repoprobe_catalog,
    write_questions_jsonl,
)
from codeatlas.retrieval import build_ablation_retrievers
from codeatlas.runtime import build_runtime
from codeatlas.settings import Settings


@dataclass(slots=True, frozen=True)
class RepositoryScale:
    files: int
    chunks: int
    symbols: int
    edges: int
    language_files: dict[str, int]
    state_bytes: int


@dataclass(slots=True, frozen=True)
class QuestionStats:
    total: int
    taxonomy_counts: dict[str, int]
    difficulty_counts: dict[str, int]


@dataclass(slots=True, frozen=True)
class RepoProbeBenchmarkResult:
    generated_at: str
    repository: dict[str, str]
    configuration: dict[str, object]
    cold_start: bool
    paths: dict[str, str]
    index_update: dict[str, object]
    scale: RepositoryScale
    git_dataset: dict[str, object]
    repoprobe_questions: QuestionStats
    ablation: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _write_json(payload: dict[str, object], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)


def _repository_metadata(repository: RepoProbeRepository) -> dict[str, str]:
    return {
        "name": repository.name,
        "url": repository.url,
        "primary_language": repository.primary_language,
        "snapshot_commit": repository.snapshot_commit,
        "snapshot_branch": repository.snapshot_branch,
    }


def run_repoprobe_benchmark(
    repository_name: str,
    workspace: Path,
    *,
    catalog_root: Path | None = None,
    catalog_url: str = DEFAULT_REPOPROBE_URL,
    max_commits: int = 2000,
    max_cases: int = 300,
    max_files: int = 10,
    top_k: int = 10,
    split: str = "test",
    include_details: bool = True,
    progress: Callable[[str], None] | None = None,
) -> RepoProbeBenchmarkResult:
    workspace = workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    notify = progress or (lambda message: None)

    notify("Preparing RepoProbe catalog")
    catalog_path = (
        catalog_root.resolve()
        if catalog_root is not None
        else prepare_repoprobe_catalog(workspace, source_url=catalog_url)
    )
    catalog = RepoProbeCatalog(catalog_path)
    repository = catalog.find_repository(repository_name)
    questions = catalog.load_questions(repository)

    notify(f"Preparing pinned repository {repository.name}@{repository.snapshot_commit[:12]}")
    repository_path = prepare_pinned_repository(repository, workspace)
    snapshot_name = repository.snapshot_commit[:12]
    result_dir = workspace / "results" / repository.storage_name / snapshot_name
    state_dir = workspace / "state" / repository.storage_name / snapshot_name
    result_dir.mkdir(parents=True, exist_ok=True)

    base_settings = Settings.from_env()
    cold_start = not (state_dir / "codeatlas.db").exists()
    runtime = build_runtime(replace(base_settings, state_dir=state_dir))
    notify("Indexing pinned repository snapshot")
    index_stats: IndexStats = runtime.indexer.index(
        repository_path,
        progress=index_progress_reporter(notify),
    )

    repository_id = runtime.storage.repository_id(str(repository_path.resolve()))
    symbols, edges = runtime.storage.graph_counts(repository_id)
    scale = RepositoryScale(
        files=len(runtime.storage.indexed_files(repository_id)),
        chunks=len(runtime.storage.all_chunks(repository_id)),
        symbols=symbols,
        edges=edges,
        language_files=runtime.storage.language_counts(repository_id),
        state_bytes=_directory_size(state_dir),
    )

    questions_path = result_dir / "repoprobe-questions.jsonl"
    write_questions_jsonl(questions, questions_path)
    question_stats = QuestionStats(
        total=len(questions),
        taxonomy_counts=dict(sorted(Counter(item.taxonomy for item in questions).items())),
        difficulty_counts=dict(
            sorted(Counter(item.difficulty for item in questions).items())
        ),
    )

    notify("Generating Git-history query-to-file labels")
    cases, generation_stats = generate_git_history_cases(
        repository_path,
        revision="HEAD",
        max_commits=max_commits,
        max_cases=max_cases,
        max_files=max_files,
    )
    dataset_path = result_dir / "git-history.jsonl"
    write_git_history_dataset(cases, dataset_path)

    notify(f"Running retrieval ablations on split '{split}'")
    retrievers = build_ablation_retrievers(
        runtime.storage,
        runtime.embedder,
        vector_index=runtime.vector_index,
    )
    ablation = benchmark_ablation(
        retrievers,
        repository_path,
        dataset_path,
        top_k=top_k,
        split=split,
    )
    ablation_path = result_dir / f"ablation-{split}.json"
    _write_json(ablation.to_dict(include_cases=include_details), ablation_path)

    result = RepoProbeBenchmarkResult(
        generated_at=datetime.now(UTC).isoformat(),
        repository=_repository_metadata(repository),
        configuration={
            "embedding_provider": runtime.settings.embedding_provider,
            "embedding_identity": runtime.embedder.identity,
            "vector_backend": runtime.settings.vector_backend,
            "repoprobe_catalog_commit": catalog_revision(catalog_path),
            "top_k": top_k,
            "split": split,
            "max_commits": max_commits,
            "max_cases": max_cases,
            "max_files": max_files,
        },
        cold_start=cold_start,
        paths={
            "workspace": str(workspace),
            "catalog": str(catalog_path),
            "repository": str(repository_path),
            "state": str(state_dir),
            "questions": str(questions_path),
            "git_dataset": str(dataset_path),
            "ablation": str(ablation_path),
            "summary": str(result_dir / "summary.json"),
        },
        index_update=asdict(index_stats),
        scale=scale,
        git_dataset=generation_stats.to_dict(),
        repoprobe_questions=question_stats,
        ablation=ablation.to_dict(include_cases=False),
    )
    summary_path = result_dir / "summary.json"
    _write_json(result.to_dict(), summary_path)
    notify(f"Wrote benchmark summary to {summary_path}")
    return result
