from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

from codeatlas.repoprobe_agent import run_repoprobe_agent
from codeatlas.repoprobe_scoring import (
    _validated_attempt,
    run_repoprobe_checklist_scoring,
)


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
    (repository / "auth.py").write_text(
        "def login():\n    return refresh_session()\n",
        encoding="utf-8",
    )
    git(repository, "add", ".")
    git(repository, "commit", "-m", "add session refresh")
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
                    "snapshot": {"git": {"head": snapshot, "branch": "main"}},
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
                "answer": "The login path calls refresh_session.",
                "checklist": "(9 points) Identifies refresh_session; (1 point) clear answer",
            }
        )
    return catalog


def seed_checkout(source: Path, workspace: Path) -> Path:
    checkout = workspace / "repositories" / "google__adk-python"
    checkout.parent.mkdir(parents=True)
    shutil.copytree(source, checkout)
    git(checkout, "remote", "add", "origin", str(source.resolve()))
    return checkout


def response(payload: dict[str, object], url: str) -> httpx.Response:
    return httpx.Response(
        200,
        json=payload,
        request=httpx.Request("POST", url),
    )


def test_repoprobe_agent_uses_gateway_and_keeps_answer_grounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, _ = create_source_repository(tmp_path)
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("How does login call refresh_session?", encoding="utf-8")
    requested: list[str] = []

    def fake_post(url: str, **kwargs: object) -> httpx.Response:
        del kwargs
        requested.append(url)
        return response(
            {
                "choices": [
                    {
                        "message": {
                            "content": "login calls refresh_session [[auth.py:1-2]]."
                        }
                    }
                ]
            },
            url,
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    messages: list[str] = []
    result = run_repoprobe_agent(
        prompt,
        repository,
        state_dir=tmp_path / "state",
        gateway_url="http://127.0.0.1:8730/api/chat",
        model="test-model",
        top_k=3,
        progress=messages.append,
    )

    assert requested == ["http://127.0.0.1:8730/api/chat"]
    assert result.grounded is True
    assert result.citation_audit is not None
    assert result.citation_audit.valid == ("auth.py:1-2",)
    assert any("index ready" in message for message in messages)


def test_scores_repoprobe_answers_with_strict_checklist_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, snapshot = create_source_repository(tmp_path)
    catalog = create_catalog(tmp_path, source, snapshot)
    workspace = tmp_path / "workspace"
    seed_checkout(source, workspace)
    result_dir = workspace / "results" / "google__adk-python" / snapshot[:12]
    result_dir.mkdir(parents=True)
    answers = result_dir / "repoprobe-question-answers.jsonl"
    answers.write_text(
        json.dumps(
            {
                "question_id": "adk-python-1",
                "answer": "login calls refresh_session [[auth.py:1-2]].",
                "citation_audit": {
                    "cited": ["auth.py:1-2"],
                    "valid": ["auth.py:1-2"],
                    "invalid": [],
                    "precision": 1.0,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CODEATLAS_SCORING_MODEL", "judge-model")
    monkeypatch.setenv("CODEATLAS_SCORING_BASE_URL", "http://judge.test/v1")
    monkeypatch.setenv("CODEATLAS_SCORING_API_KEY", "judge-key")
    requests: list[dict[str, object]] = []

    def fake_post(url: str, **kwargs: object) -> httpx.Response:
        requests.append({"url": url, **kwargs})
        score = {
            "reason": "The answer identifies the required call and is clear.",
            "knowledge_score": 7,
            "knowledge_max": 9,
            "clarity_score": 1,
            "clarity_max": 1,
            "total_score": 8,
            "max_score": 10,
            "hallucination": False,
        }
        return response(
            {"choices": [{"message": {"content": f"```json\n{json.dumps(score)}\n```"}}]},
            url,
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    summary = run_repoprobe_checklist_scoring(
        "adk-python",
        workspace,
        catalog_root=catalog,
        iterations=2,
    )

    assert len(requests) == 2
    assert all(request["url"] == "http://judge.test/v1/chat/completions" for request in requests)
    assert all(request["json"]["max_tokens"] == 1024 for request in requests)
    assert all(request["timeout"] == 180.0 for request in requests)
    assert summary.questions == 1
    assert summary.scored_questions == 1
    assert summary.failed_questions == 0
    assert summary.normalized_score == pytest.approx(0.8)
    assert summary.hallucination_rate == 0.0
    assert summary.citation_grounded_rate == 1.0
    assert Path(summary.paths["scores"]).is_file()
    score_row = json.loads(Path(summary.paths["scores"]).read_text(encoding="utf-8"))
    assert score_row["successful_attempts"] == 2
    assert score_row["score_mean"] == 8.0

    tagged = run_repoprobe_checklist_scoring(
        "adk-python",
        workspace,
        catalog_root=catalog,
        iterations=2,
        output_tag="hybrid_diverse",
    )
    assert tagged.paths["scores"] != summary.paths["scores"]
    assert tagged.configuration["output_tag"] == "hybrid_diverse"
    assert len(requests) == 4

    def unexpected_post(*args, **kwargs):
        raise AssertionError("completed scores should be resumed from the checkpoint")

    monkeypatch.setattr(httpx, "post", unexpected_post)
    resumed = run_repoprobe_checklist_scoring(
        "adk-python",
        workspace,
        catalog_root=catalog,
        iterations=2,
    )
    assert resumed.resumed_questions == 1
    assert resumed.failed_questions == 0

    trace = json.loads(answers.read_text(encoding="utf-8"))
    trace["answer"] = "A revised answer [[auth.py:1-2]]."
    answers.write_text(json.dumps(trace) + "\n", encoding="utf-8")
    monkeypatch.setattr(httpx, "post", fake_post)
    rescored = run_repoprobe_checklist_scoring(
        "adk-python",
        workspace,
        catalog_root=catalog,
        iterations=2,
        output_tag="hybrid_diverse",
    )
    assert rescored.resumed_questions == 0
    assert len(requests) == 6


def test_repoprobe_agent_config_keeps_stdout_unfiltered() -> None:
    config_path = (
        Path(__file__).parents[1] / "integrations" / "repoprobe" / "agent.json"
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))

    assert "codeatlas repoprobe-agent" in config["command"]
    assert config["start_model_gateway"] is True
    assert config["stdout_filters"] == []


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"total_score": 7.5}, "must not be fractional"),
        ({"total_score": 7}, "does not equal its component scores"),
        ({"hallucination": "false"}, "must be boolean"),
    ],
)
def test_checklist_score_validation_rejects_inconsistent_judge_output(
    updates: dict[str, object], message: str
) -> None:
    payload: dict[str, object] = {
        "reason": "Evidence-based score.",
        "knowledge_score": 7,
        "knowledge_max": 9,
        "clarity_score": 1,
        "clarity_max": 1,
        "total_score": 8,
        "max_score": 10,
        "hallucination": False,
    }
    payload.update(updates)

    with pytest.raises(ValueError, match=message):
        _validated_attempt(payload, iteration=1)
