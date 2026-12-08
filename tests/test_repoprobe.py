import csv
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from codeatlas.answering import AnswerResult, ChatProviderError, RepositoryAnswerer
from codeatlas.models import CodeChunk, SearchHit
from codeatlas.repoprobe import RepoProbeCatalog, prepare_pinned_repository
from codeatlas.repoprobe_benchmark import run_repoprobe_benchmark
from codeatlas.repoprobe_qa import audit_citations, run_repoprobe_question_traces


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


def test_runs_repoprobe_retrieval_benchmark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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

    trace_summary = run_repoprobe_question_traces(
        "adk-python",
        workspace,
        catalog_root=catalog_root,
        top_k=2,
        max_questions=1,
    )
    assert trace_summary.questions == 1
    assert trace_summary.evidence_hits >= 1
    assert trace_summary.answered_questions == 0
    traces_path = Path(trace_summary.paths["traces"])
    trace = json.loads(traces_path.read_text(encoding="utf-8"))
    assert trace["question_id"] == "adk-python-1"
    assert len(trace["evidence"]) == trace_summary.evidence_hits
    assert trace["context_citations"]

    monkeypatch.delenv("CODEATLAS_CHAT_MODEL", raising=False)
    monkeypatch.delenv("CODEATLAS_CHAT_API_KEY", raising=False)
    with pytest.raises(ValueError, match="CODEATLAS_CHAT_MODEL"):
        run_repoprobe_question_traces(
            "adk-python",
            workspace,
            catalog_root=catalog_root,
            max_questions=1,
            generate_answers=True,
        )

    monkeypatch.setenv("CODEATLAS_CHAT_MODEL", "test-model")
    monkeypatch.setenv("CODEATLAS_CHAT_API_KEY", "test-key")

    def fake_answer(
        self: RepositoryAnswerer,
        question: str,
        hits: list[SearchHit],
    ) -> AnswerResult:
        del self, question
        return AnswerResult(
            answer=f"The session is refreshed here [[{hits[0].chunk.citation}]].",
            hits=tuple(hits),
        )

    monkeypatch.setattr(RepositoryAnswerer, "answer_from_hits", fake_answer)
    answer_summary = run_repoprobe_question_traces(
        "adk-python",
        workspace,
        catalog_root=catalog_root,
        top_k=2,
        max_questions=1,
        generate_answers=True,
    )
    assert answer_summary.answered_questions == 1
    assert "generated_answer" in json.loads(
        Path(answer_summary.paths["traces"]).read_text(encoding="utf-8")
    )
    assert answer_summary.answers_with_citations == 1
    assert answer_summary.answers_with_invalid_citations == 0
    assert answer_summary.answer_failures == 0
    assert answer_summary.resumed_questions == 0

    variant_summary = run_repoprobe_question_traces(
        "adk-python",
        workspace,
        catalog_root=catalog_root,
        top_k=2,
        max_questions=1,
        generate_answers=True,
        retrieval_variant="hybrid_diverse",
    )
    assert variant_summary.answered_questions == 1
    assert variant_summary.resumed_questions == 0
    assert variant_summary.paths["traces"] != answer_summary.paths["traces"]
    assert variant_summary.configuration["retrieval_variant"] == "hybrid_diverse"

    tagged_summary = run_repoprobe_question_traces(
        "adk-python",
        workspace,
        catalog_root=catalog_root,
        top_k=2,
        max_questions=1,
        generate_answers=True,
        retrieval_variant="hybrid_diverse",
        run_tag="prompt_v013",
    )
    assert tagged_summary.paths["traces"] != variant_summary.paths["traces"]
    assert tagged_summary.configuration["run_tag"] == "prompt_v013"

    def unexpected_answer(*args, **kwargs):
        raise AssertionError("completed answers should be resumed from the checkpoint")

    monkeypatch.setattr(RepositoryAnswerer, "answer_from_hits", unexpected_answer)
    resumed_summary = run_repoprobe_question_traces(
        "adk-python",
        workspace,
        catalog_root=catalog_root,
        top_k=2,
        max_questions=1,
        generate_answers=True,
    )
    assert resumed_summary.resumed_questions == 1
    assert resumed_summary.answer_failures == 0

    checkpoint_path = Path(answer_summary.paths["traces"])
    old_checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    old_checkpoint.pop("context_citations")
    checkpoint_path.write_text(json.dumps(old_checkpoint) + "\n", encoding="utf-8")
    monkeypatch.setattr(RepositoryAnswerer, "answer_from_hits", fake_answer)
    refreshed = run_repoprobe_question_traces(
        "adk-python",
        workspace,
        catalog_root=catalog_root,
        top_k=2,
        max_questions=1,
        generate_answers=True,
    )
    assert refreshed.resumed_questions == 0

    monkeypatch.setenv("CODEATLAS_CHAT_TEMPERATURE", "0")
    with pytest.raises(ValueError, match="--restart"):
        run_repoprobe_question_traces(
            "adk-python",
            workspace,
            catalog_root=catalog_root,
            top_k=2,
            max_questions=1,
            generate_answers=True,
        )
    monkeypatch.setenv("CODEATLAS_CHAT_TEMPERATURE", "0.1")
    monkeypatch.setenv("CODEATLAS_ANSWER_PROMPT_STYLE", "citation_map")
    with pytest.raises(ValueError, match="--restart"):
        run_repoprobe_question_traces(
            "adk-python",
            workspace,
            catalog_root=catalog_root,
            top_k=2,
            max_questions=1,
            generate_answers=True,
        )


def test_checkpoints_failures_and_retries_them_on_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, snapshot = create_source_repository(tmp_path)
    catalog_root = create_catalog(tmp_path, source, snapshot)
    workspace = tmp_path / "benchmarks"
    seed_checkout(source, workspace)
    monkeypatch.setenv("CODEATLAS_CHAT_MODEL", "test-model")
    monkeypatch.setenv("CODEATLAS_CHAT_API_KEY", "test-key")
    attempts = 0

    def failing_answer(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        raise ChatProviderError("local model timed out")

    monkeypatch.setattr(RepositoryAnswerer, "answer_from_hits", failing_answer)
    failed = run_repoprobe_question_traces(
        "adk-python",
        workspace,
        catalog_root=catalog_root,
        max_questions=1,
        generate_answers=True,
        answer_attempts=2,
    )

    assert attempts == 2
    assert failed.answered_questions == 0
    assert failed.answer_failures == 1
    checkpoint = json.loads(Path(failed.paths["traces"]).read_text(encoding="utf-8"))
    assert checkpoint["answer"] is None
    assert checkpoint["answer_attempts"] == 2
    assert "timed out" in checkpoint["answer_error"]

    def successful_answer(
        self: RepositoryAnswerer,
        question: str,
        hits: list[SearchHit],
    ) -> AnswerResult:
        del self, question
        return AnswerResult(
            answer=f"The session is refreshed here [[{hits[0].chunk.citation}]].",
            hits=tuple(hits),
        )

    monkeypatch.setattr(RepositoryAnswerer, "answer_from_hits", successful_answer)
    recovered = run_repoprobe_question_traces(
        "adk-python",
        workspace,
        catalog_root=catalog_root,
        max_questions=1,
        generate_answers=True,
        answer_attempts=2,
    )
    assert recovered.answered_questions == 1
    assert recovered.answer_failures == 0
    assert recovered.resumed_questions == 0


def test_audits_answer_citations_against_retrieved_evidence() -> None:
    chunk = CodeChunk(
        id="a" * 64,
        relative_path="auth.py",
        language="python",
        symbol="login",
        kind="function",
        start_line=1,
        end_line=2,
        content="def login(): pass",
        content_hash="b" * 64,
    )
    hits = [SearchHit(chunk=chunk, score=1.0)]

    audit = audit_citations(
        "Login is defined here [[auth.py:1-2]], not [[missing.py:1-3]].",
        hits,
    )

    assert audit.valid == ("auth.py:1-2",)
    assert audit.invalid == ("missing.py:1-3",)
    assert audit.precision == 0.5
