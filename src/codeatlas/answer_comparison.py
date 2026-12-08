from __future__ import annotations

import json
import statistics
from pathlib import Path


def _load_rows(path: Path) -> dict[str, dict[str, object]]:
    rows: dict[str, dict[str, object]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON at {path}:{line_number}: {error.msg}") from error
        if not isinstance(row, dict) or not isinstance(row.get("question_id"), str):
            raise ValueError(f"Expected a question object at {path}:{line_number}")
        question_id = row["question_id"]
        if not question_id or question_id in rows:
            raise ValueError(f"Missing or duplicate question ID at {path}:{line_number}")
        rows[question_id] = row
    if not rows:
        raise ValueError(f"No questions found in {path}")
    return rows


def _check_ids(reference: set[str], rows: dict[str, dict[str, object]], path: Path) -> None:
    if set(rows) != reference:
        missing = sorted(reference - set(rows))
        extra = sorted(set(rows) - reference)
        raise ValueError(f"Question IDs differ in {path}: missing={missing}, extra={extra}")


def _view(trace: dict[str, object], score: dict[str, object]) -> dict[str, object]:
    evidence = trace.get("evidence")
    if not isinstance(evidence, list):
        raise ValueError(f"Question {trace['question_id']} has invalid evidence")
    retrieved = [
        str(item.get("citation", ""))
        for item in evidence
        if isinstance(item, dict) and item.get("citation")
    ]
    context = trace.get("context_citations")
    if context is None:
        context = retrieved  # Legacy traces did not record context truncation.
    if not isinstance(context, list):
        raise ValueError(f"Question {trace['question_id']} has invalid context citations")
    audit = trace.get("citation_audit")
    if not isinstance(audit, dict):
        audit = {}
    valid_citations = audit.get("valid", [])
    invalid_citations = audit.get("invalid", [])
    if not isinstance(valid_citations, list) or not isinstance(invalid_citations, list):
        raise ValueError(f"Question {trace['question_id']} has an invalid citation audit")
    answer = str(trace.get("answer") or "")
    generated_answer = trace.get("generated_answer")
    answer_error = str(trace.get("answer_error") or "")
    grounded = bool(valid_citations) and not invalid_citations
    if bool(score.get("citation_grounded", False)) != grounded:
        raise ValueError(f"Score has a stale citation audit for {trace['question_id']}")
    successful_attempts = int(score.get("successful_attempts", 0))
    normalized_score = float(score.get("normalized_score", 0.0)) if successful_attempts else None
    grounded_score = None if normalized_score is None else normalized_score if grounded else 0.0
    if not retrieved:
        stage = "no_retrieval_evidence"
    elif not context:
        stage = "no_context_evidence"
    elif answer_error or not answer:
        stage = "answer_error"
    elif not grounded and invalid_citations:
        stage = "invalid_citation_refusal"
    elif not grounded and generated_answer is not None:
        stage = "missing_citation_refusal"
    elif not grounded:
        stage = "grounding_refusal"
    elif normalized_score is None:
        stage = "judge_failure"
    elif normalized_score < 0.4:
        stage = "low_checklist_score"
    else:
        stage = "scored_answer"
    return {
        "stage": stage,
        "retrieved_citations": retrieved,
        "context_citations": [str(item) for item in context],
        "valid_citations": [str(item) for item in valid_citations],
        "invalid_citations": [str(item) for item in invalid_citations],
        "answer": answer,
        "generated_answer": generated_answer,
        "format_repairable": bool(trace.get("format_repairable", False)),
        "answer_error": answer_error,
        "grounded": grounded,
        "normalized_score": normalized_score,
        "grounded_score": grounded_score,
        "judge_successful_attempts": successful_attempts,
        "hallucination": bool(score.get("hallucination", False)) if successful_attempts else None,
        "retrieval_latency_ms": float(trace.get("retrieval_latency_ms", 0.0)),
        "answer_latency_ms": trace.get("answer_latency_ms"),
    }


def compare_answer_traces(
    baseline_answers: Path,
    candidate_answers: Path,
) -> dict[str, object]:
    """Compare citation outcomes only when both runs used identical retrieved excerpts."""
    baseline = _load_rows(baseline_answers)
    candidate = _load_rows(candidate_answers)
    _check_ids(set(baseline), candidate, candidate_answers)

    cases: list[dict[str, object]] = []
    for question_id, first in baseline.items():
        second = candidate[question_id]
        if first.get("question") != second.get("question"):
            raise ValueError(f"Question text differs between answer runs: {question_id}")
        for trace in (first, second):
            evidence = trace.get("evidence")
            context = trace.get("context_citations")
            audit = trace.get("citation_audit")
            if not isinstance(evidence, list) or not isinstance(context, list):
                raise ValueError(f"Missing retrieval evidence for {question_id}")
            if not isinstance(audit, dict) or not all(
                isinstance(audit.get(key), list) for key in ("valid", "invalid")
            ):
                raise ValueError(f"Missing citation audit for {question_id}")

        def excerpt_signature(trace: dict[str, object]) -> list[tuple[str, str]]:
            return [
                (str(item.get("citation", "")), str(item.get("preview", "")))
                for item in trace["evidence"]
                if isinstance(item, dict)
            ]

        if (
            excerpt_signature(first) != excerpt_signature(second)
            or first["context_citations"] != second["context_citations"]
        ):
            raise ValueError(f"Retrieval evidence differs for {question_id}")

        def outcome(trace: dict[str, object]) -> dict[str, object]:
            audit = trace["citation_audit"]
            valid = audit["valid"]
            invalid = audit["invalid"]
            return {
                "grounded": bool(trace.get("answer"))
                and bool(valid)
                and not invalid
                and not trace.get("answer_error"),
                "valid_citations": valid,
                "invalid_citations": invalid,
                "format_repairable": bool(trace.get("format_repairable", False)),
                "answer_error": str(trace.get("answer_error") or ""),
                "answer": str(trace.get("answer") or ""),
                "generated_answer": str(trace.get("generated_answer") or ""),
            }

        cases.append(
            {
                "question_id": question_id,
                "question": first["question"],
                "baseline": outcome(first),
                "candidate": outcome(second),
            }
        )

    first_grounded = sum(bool(case["baseline"]["grounded"]) for case in cases)
    second_grounded = sum(bool(case["candidate"]["grounded"]) for case in cases)
    return {
        "questions": len(cases),
        "same_retrieval_evidence": True,
        "metric_definition": (
            "Citation-valid final answer: nonempty answer with at least one exact supplied "
            "citation and no invalid citations or answer error. This does not test "
            "factual support, completeness, or safety."
        ),
        "baseline_grounded": first_grounded,
        "candidate_grounded": second_grounded,
        "new_grounded": sum(
            bool(case["candidate"]["grounded"] and not case["baseline"]["grounded"])
            for case in cases
        ),
        "lost_grounded": sum(
            bool(case["baseline"]["grounded"] and not case["candidate"]["grounded"])
            for case in cases
        ),
        "baseline_format_repairable": sum(
            bool(case["baseline"]["format_repairable"]) for case in cases
        ),
        "candidate_format_repairable": sum(
            bool(case["candidate"]["format_repairable"]) for case in cases
        ),
        "sources": {
            "baseline_answers": str(baseline_answers.resolve()),
            "candidate_answers": str(candidate_answers.resolve()),
        },
        "cases": cases,
    }


def compare_answer_runs(
    baseline_answers: Path,
    candidate_answers: Path,
    baseline_scores: Path,
    candidate_scores: Path,
) -> dict[str, object]:
    traces_first = _load_rows(baseline_answers)
    traces_second = _load_rows(candidate_answers)
    scores_first = _load_rows(baseline_scores)
    scores_second = _load_rows(candidate_scores)
    ids = set(traces_first)
    for path, rows in (
        (candidate_answers, traces_second),
        (baseline_scores, scores_first),
        (candidate_scores, scores_second),
    ):
        _check_ids(ids, rows, path)

    cases: list[dict[str, object]] = []
    outcome_counts = {"improved": 0, "regressed": 0, "tied": 0, "unscored": 0}
    grounded_outcomes = {"improved": 0, "regressed": 0, "tied": 0, "unscored": 0}
    score_deltas: list[float] = []
    grounded_deltas: list[float] = []
    new_grounded = 0
    lost_grounded = 0
    for question_id in traces_first:
        first_trace, second_trace = traces_first[question_id], traces_second[question_id]
        if first_trace.get("question") != second_trace.get("question"):
            raise ValueError(f"Question text differs between answer runs: {question_id}")
        first_score, second_score = scores_first[question_id], scores_second[question_id]
        for trace, score in ((first_trace, first_score), (second_trace, second_score)):
            if str(trace.get("answer") or "") != str(score.get("answer") or ""):
                raise ValueError(f"Score does not match the answer for {question_id}")
        first, second = _view(first_trace, first_score), _view(second_trace, second_score)
        first_value, second_value = first["normalized_score"], second["normalized_score"]
        if first_value is None or second_value is None:
            outcome = "unscored"
            score_delta = None
        else:
            score_delta = float(second_value) - float(first_value)
            score_deltas.append(score_delta)
            outcome = "improved" if score_delta > 0 else "regressed" if score_delta < 0 else "tied"
        outcome_counts[outcome] += 1
        first_grounded = first["grounded_score"]
        second_grounded = second["grounded_score"]
        if first_grounded is None or second_grounded is None:
            grounded_outcome = "unscored"
            grounded_delta = None
        else:
            grounded_delta = float(second_grounded) - float(first_grounded)
            grounded_deltas.append(grounded_delta)
            grounded_outcome = (
                "improved" if grounded_delta > 0 else "regressed" if grounded_delta < 0 else "tied"
            )
        grounded_outcomes[grounded_outcome] += 1
        new_grounded += bool(second["grounded"] and not first["grounded"])
        lost_grounded += bool(first["grounded"] and not second["grounded"])
        cases.append(
            {
                "question_id": question_id,
                "question": first_trace["question"],
                "taxonomy": first_trace.get("taxonomy", ""),
                "difficulty": first_trace.get("difficulty", ""),
                "outcome": outcome,
                "score_delta": score_delta,
                "grounded_outcome": grounded_outcome,
                "grounded_score_delta": grounded_delta,
                "retrieval_changed": (
                    first["retrieved_citations"] != second["retrieved_citations"]
                ),
                "context_changed": first["context_citations"] != second["context_citations"],
                "baseline": first,
                "candidate": second,
            }
        )
    return {
        "questions": len(cases),
        "paired_scored_questions": len(score_deltas),
        "mean_score_delta": statistics.fmean(score_deltas) if score_deltas else None,
        "mean_grounded_score_delta": (
            statistics.fmean(grounded_deltas) if grounded_deltas else None
        ),
        "outcomes": outcome_counts,
        "grounded_outcomes": grounded_outcomes,
        "new_grounded": new_grounded,
        "lost_grounded": lost_grounded,
        "baseline_grounded_rate": sum(bool(case["baseline"]["grounded"]) for case in cases)
        / len(cases),
        "candidate_grounded_rate": sum(bool(case["candidate"]["grounded"]) for case in cases)
        / len(cases),
        "sources": {
            "baseline_answers": str(baseline_answers.resolve()),
            "candidate_answers": str(candidate_answers.resolve()),
            "baseline_scores": str(baseline_scores.resolve()),
            "candidate_scores": str(candidate_scores.resolve()),
        },
        "cases": cases,
    }
