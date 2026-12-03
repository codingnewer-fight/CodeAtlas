import csv
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from codeatlas.repoprobe import RepoProbeCatalog, prepare_pinned_repository
from codeatlas.repoprobe_benchmark import run_repoprobe_benchmark


def git(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=True,
        capture_output=True,
    )
    return result.stdout.decode().strip()


def create_source_repository(root: Path) -> tuple[Path, str]:
    repository = root / "adk-python-source"
    repository.mkdir()
    git(repository, "init")
    git(repository, "config", "user.name", "CodeAtlas Test")
    git(repository, "config", "user.email", "test@example.com")
    auth = repository / "auth.py"
    auth.write_text("def login():\n    return True\n", encoding="utf-8")
    git(repository, "add", ".")
    git(repository, "commit", "-m", "initialize authentication module")

    auth.write_text("def login():\n    return validate_session()\n", encoding="utf-8")
    git(repository, "add", ".")
    git(repository, "commit", "-m", "validate active sessions during login")

    auth.write_text("def login():\n    return refresh_session()\n", encoding="utf-8")
    git(repository, "add", ".")
    git(repository, "commit", "-m", "refresh expired sessions during login")
    return repository, git(repository, "rev-parse", "HEAD")


def create_catalog(root: Path, source: Path, snapshot: str) -> Path:
    catalog = root / "RepoProbe"
    dataset = catalog / "dataset"
    dataset.mkdir(parents=True)
    (catalog / "repos_info.json").write_text(
        json.dumps(
            [
                {
                    "name": "google/adk-python",
                    "url": str(source.resolve()),
                    "primary_language": "Python",
                    "snapshot": {
                        "git": {
                            "head": snapshot,
                            "branch": "main",
                        }
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    with (dataset / "adk-python.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "repo_name",
                "question_id",
                "discussion_id",
                "taxonomy",
                "difficulty",
                "question",
                "answer",
                "checklist",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "repo_name": "adk-python",
                "question_id": "adk-python-1",
                "discussion_id": "D_1",
                "taxonomy": "Implementation Details",
                "difficulty": "Medium",
                "question": "How are expired sessions refreshed?",
                "answer": "The login path refreshes the session.",
                "checklist": "(10 points) Identifies the login refresh path",
            }
        )
    return catalog


def seed_checkout(source: Path, workspace: Path) -> Path:
    checkout = workspace / "repositories" / "google__adk-python"
    checkout.parent.mkdir(parents=True)
    shutil.copytree(source, checkout)
    git(checkout, "remote", "add", "origin", str(source.resolve()))
    return checkout


def test_catalog_and_pinned_clone(tmp_path: Path) -> None:
    source, snapshot = create_source_repository(tmp_path)
    catalog_root = create_catalog(tmp_path, source, snapshot)
    catalog = RepoProbeCatalog(catalog_root)
    workspace = tmp_path / "benchmarks"
    checkout = seed_checkout(source, workspace)

    repository = catalog.find_repository("adk-python")
    questions = catalog.load_questions(repository)
    checkout = prepare_pinned_repository(repository, workspace)

    assert repository.name == "google/adk-python"
    assert repository.snapshot_commit == snapshot
    assert questions[0].question_id == "adk-python-1"
    assert git(checkout, "rev-parse", "HEAD") == snapshot

    (checkout / "auth.py").write_text("dirty\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dirty benchmark repository"):
        prepare_pinned_repository(repository, workspace)


def test_runs_repoprobe_retrieval_benchmark(tmp_path: Path) -> None:
    source, snapshot = create_source_repository(tmp_path)
    catalog_root = create_catalog(tmp_path, source, snapshot)
    workspace = tmp_path / "benchmarks"
    seed_checkout(source, workspace)

    result = run_repoprobe_benchmark(
        "google/adk-python",
        workspace,
        catalog_root=catalog_root,
        max_commits=10,
        max_cases=10,
        top_k=2,
    )

    assert result.repository["snapshot_commit"] == snapshot
    assert result.cold_start is True
    assert result.configuration["embedding_provider"] == "hashing"
    assert result.scale.files == 1
    assert result.scale.chunks >= 1
    assert result.git_dataset["generated_cases"] == 2
    assert result.repoprobe_questions.total == 1
    assert result.ablation["split"] == "test"
    assert set(result.ablation["variants"]) == {
        "bm25",
        "vector",
        "hybrid",
        "hybrid_graph",
    }
    assert Path(result.paths["summary"]).is_file()
    assert Path(result.paths["questions"]).is_file()
