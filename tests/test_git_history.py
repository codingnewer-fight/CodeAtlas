import json
import subprocess
from pathlib import Path

from codeatlas.git_history import generate_git_history_cases, write_git_history_dataset


def git(repository: Path, *arguments: str) -> None:
    subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=True,
        capture_output=True,
    )


def test_generates_filtered_cases_from_git_history(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    git(repository, "init")
    git(repository, "config", "user.name", "CodeAtlas Test")
    git(repository, "config", "user.email", "test@example.com")

    (repository / "auth.py").write_text(
        "def refresh_token():\n    return retry_request()\n",
        encoding="utf-8",
    )
    (repository / "README.md").write_text("# Fixture\n", encoding="utf-8")
    git(repository, "add", ".")
    git(
        repository,
        "commit",
        "-m",
        "add token refresh retry handling",
        "-m",
        "Signed-off-by: Test User <test@example.com>",
    )

    (repository / "auth.py").write_text(
        "def rotate_token():\n    return save_token()\n",
        encoding="utf-8",
    )
    git(repository, "add", ".")
    git(repository, "commit", "-m", "improve token rotation behavior")

    (repository / "auth.py").write_text(
        "def rotate_token():\n    return save_token_with_retry()\n",
        encoding="utf-8",
    )
    (repository / "billing.py").write_text(
        "def invoice_total(items):\n    return sum(items)\n",
        encoding="utf-8",
    )
    git(repository, "add", ".")
    git(repository, "commit", "-m", "support invoice totals and token rotation")

    cases, stats = generate_git_history_cases(
        repository,
        max_commits=10,
        max_cases=10,
        max_files=1,
    )

    assert len(cases) == 1
    assert cases[0].query == "improve token rotation behavior"
    assert cases[0].relevant_files == ("auth.py",)
    assert cases[0].commit
    assert cases[0].split == "test"
    assert stats.scanned_commits == 3
    assert stats.generated_cases == 1
    assert stats.language_counts == {"python": 1}
    assert stats.skipped == {"root_commit": 1, "too_many_files": 1}

    output = tmp_path / "dataset" / "history.jsonl"
    write_git_history_dataset(cases, output)
    row = json.loads(output.read_text(encoding="utf-8"))
    assert row["relevant_files"] == ["auth.py"]
    assert row["split"] == "test"


def test_excludes_queries_that_contain_changed_file_names(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    git(repository, "init")
    git(repository, "config", "user.name", "CodeAtlas Test")
    git(repository, "config", "user.email", "test@example.com")
    (repository / "README.md").write_text("# Fixture\n", encoding="utf-8")
    git(repository, "add", ".")
    git(repository, "commit", "-m", "initialize repository fixture")
    (repository / "payments.py").write_text("def pay():\n    pass\n", encoding="utf-8")
    git(repository, "add", ".")
    git(repository, "commit", "-m", "fix payments.py retry behavior")

    cases, stats = generate_git_history_cases(repository)

    assert cases == []
    assert stats.skipped == {"path_leak": 1, "root_commit": 1}
