import json
from pathlib import Path

import pytest

from codeatlas.answer_comparison import compare_answer_runs, compare_answer_traces


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _trace(question_id: str, answer: str, citation: str, *, context: bool = True):
    return {
        "question_id": question_id,
        "question": f"Question {question_id}",
        "taxonomy": "Implementation Details",
        "difficulty": "Medium",
        "evidence": [{"citation": citation}],
        "context_citations": [citation] if context else [],
        "answer": answer,
        "citation_audit": {
            "valid": [citation] if citation in answer and context else [],
            "invalid": [],
        },
        "retrieval_latency_ms": 12.0,
        "answer_latency_ms": 100.0,
    }


def _score(question_id: str, answer: str, value: float, *, grounded: bool = True):
    return {
        "question_id": question_id,
        "answer": answer,
        "normalized_score": value,
        "successful_attempts": 1,
        "citation_grounded": grounded,
        "hallucination": False,
    }


def test_answer_comparison_reports_score_and_evidence_changes(tmp_path: Path) -> None:
    baseline_answers = tmp_path / "baseline-answers.jsonl"
    candidate_answers = tmp_path / "candidate-answers.jsonl"
    baseline_scores = tmp_path / "baseline-scores.jsonl"
    candidate_scores = tmp_path / "candidate-scores.jsonl"
    _write_rows(
        baseline_answers,
        [
            _trace("q1", "old [[a.py:1-2]]", "a.py:1-2"),
            _trace("q2", "correct [[b.py:1-2]]", "b.py:1-2"),
        ],
    )
    _write_rows(
        candidate_answers,
        [
            _trace("q1", "better [[c.py:1-2]]", "c.py:1-2"),
            _trace("q2", "refusal", "d.py:1-2", context=False),
        ],
    )
    _write_rows(
        baseline_scores,
        [
            _score("q1", "old [[a.py:1-2]]", 0.4),
            _score("q2", "correct [[b.py:1-2]]", 0.9),
        ],
    )
    _write_rows(
        candidate_scores,
        [
            _score("q1", "better [[c.py:1-2]]", 0.8),
            _score("q2", "refusal", 0.1, grounded=False),
        ],
    )

    result = compare_answer_runs(
        baseline_answers, candidate_answers, baseline_scores, candidate_scores
    )

    assert result["questions"] == 2
    assert result["outcomes"] == {
        "improved": 1,
        "regressed": 1,
        "tied": 0,
        "unscored": 0,
    }
    assert result["mean_score_delta"] == pytest.approx(-0.2)
    assert result["lost_grounded"] == 1
    assert result["grounded_outcomes"]["regressed"] == 1
    assert result["cases"][0]["retrieval_changed"] is True
    assert result["cases"][1]["candidate"]["stage"] == "no_context_evidence"


def test_answer_comparison_rejects_stale_scores(tmp_path: Path) -> None:
    baseline_answers = tmp_path / "baseline-answers.jsonl"
    candidate_answers = tmp_path / "candidate-answers.jsonl"
    baseline_scores = tmp_path / "baseline-scores.jsonl"
    candidate_scores = tmp_path / "candidate-scores.jsonl"
    _write_rows(baseline_answers, [_trace("q1", "answer", "a.py:1-2")])
    _write_rows(candidate_answers, [_trace("q1", "answer", "a.py:1-2")])
    _write_rows(baseline_scores, [_score("q1", "stale answer", 0.8)])
    _write_rows(candidate_scores, [_score("q1", "answer", 0.8)])
    with pytest.raises(ValueError, match="Score does not match"):
        compare_answer_runs(baseline_answers, candidate_answers, baseline_scores, candidate_scores)
    _write_rows(baseline_scores, [_score("q1", "answer", 0.8, grounded=False)])
    with pytest.raises(ValueError, match="stale citation audit"):
        compare_answer_runs(baseline_answers, candidate_answers, baseline_scores, candidate_scores)


def test_grounded_score_does_not_reward_a_refused_answer(tmp_path: Path) -> None:
    baseline_answers = tmp_path / "baseline-answers.jsonl"
    candidate_answers = tmp_path / "candidate-answers.jsonl"
    baseline_scores = tmp_path / "baseline-scores.jsonl"
    candidate_scores = tmp_path / "candidate-scores.jsonl"
    _write_rows(baseline_answers, [_trace("q1", "answer [[a.py:1-2]]", "a.py:1-2")])
    _write_rows(candidate_answers, [_trace("q1", "refusal", "a.py:1-2")])
    _write_rows(baseline_scores, [_score("q1", "answer [[a.py:1-2]]", 0.5)])
    _write_rows(candidate_scores, [_score("q1", "refusal", 0.9, grounded=False)])

    result = compare_answer_runs(
        baseline_answers, candidate_answers, baseline_scores, candidate_scores
    )

    assert result["outcomes"]["improved"] == 1
    assert result["grounded_outcomes"]["regressed"] == 1
    assert result["mean_grounded_score_delta"] == pytest.approx(-0.5)


def test_prompt_comparison_requires_same_excerpts(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.jsonl"
    candidate = tmp_path / "candidate.jsonl"
    first = _trace("q1", "answer [[a.py:1-2]]", "a.py:1-2")
    second = _trace("q1", "refusal", "a.py:1-2")
    _write_rows(baseline, [first])
    _write_rows(candidate, [second])
    result = compare_answer_traces(baseline, candidate)
    assert result["same_retrieval_evidence"] is True
    assert result["baseline_grounded"] == 1
    assert result["candidate_grounded"] == 0
    assert result["lost_grounded"] == 1
    second["evidence"][0]["preview"] = "changed excerpt"
    _write_rows(candidate, [second])
    with pytest.raises(ValueError, match="Retrieval evidence differs"):
        compare_answer_traces(baseline, candidate)


def test_prompt_comparison_rejects_different_questions(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.jsonl"
    candidate = tmp_path / "candidate.jsonl"
    first = _trace("q1", "answer", "a.py:1-2")
    second = _trace("q2", "answer", "a.py:1-2")
    _write_rows(baseline, [first])
    _write_rows(candidate, [second])
    with pytest.raises(ValueError, match="Question IDs differ"):
        compare_answer_traces(baseline, candidate)
