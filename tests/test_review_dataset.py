import json
from pathlib import Path

import pytest

from codeatlas.evaluation import load_cases
from codeatlas.review_dataset import finalize_review, prepare_review


def test_review_requires_explicit_labels_before_export(tmp_path: Path) -> None:
    source = tmp_path / "weak.jsonl"
    source.write_text(
        '{"id":"case-1","query":"find retry","split":"validation",'
        '"relevant_files":["guessed.py"]}\n'
        '{"id":"case-2","query":"find handler","split":"test",'
        '"relevant_files":["handler.py"]}\n',
        encoding="utf-8",
    )
    review = tmp_path / "review.jsonl"
    final = tmp_path / "reviewed.jsonl"

    assert prepare_review(source, review, split="validation")["pending"] == 1
    row = json.loads(review.read_text(encoding="utf-8"))
    assert row["suggested_relevant_files"] == ["guessed.py"]
    assert row["relevant_files"] == []
    with pytest.raises(ValueError, match="pending"):
        finalize_review(review, final)

    row["decision"] = "accept"
    row["relevant_files"] = ["src/retry.py"]
    review.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert finalize_review(review, final)["accepted"] == 1
    cases = load_cases(final, split="validation")
    assert cases[0].relevant_files == ("src/retry.py",)
    assert cases[0].case_id == "case-1"


def test_review_rejects_invalid_paths_and_preserves_existing_files(tmp_path: Path) -> None:
    review = tmp_path / "review.jsonl"
    output = tmp_path / "reviewed.jsonl"
    row = {
        "id": "case-1",
        "query": "find retry",
        "decision": "accept",
        "relevant_files": ["../secret.py"],
        "relevant_symbols": [],
    }
    review.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid repository-relative path"):
        finalize_review(review, output)
    row["relevant_files"] = ["src\\retry.py"]
    review.write_text(json.dumps(row) + "\n", encoding="utf-8")
    finalize_review(review, output)
    assert json.loads(output.read_text(encoding="utf-8"))["relevant_files"] == [
        "src/retry.py"
    ]
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        finalize_review(review, output)


def test_review_can_reject_weak_labels(tmp_path: Path) -> None:
    review = tmp_path / "review.jsonl"
    output = tmp_path / "reviewed.jsonl"
    rows = [
        {
            "id": "reject-me",
            "query": "ambiguous",
            "decision": "reject",
        },
        {
            "id": "keep-me",
            "query": "clear",
            "decision": "accept",
            "relevant_files": ["src/a.py"],
            "relevant_symbols": [],
        },
    ]
    review.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    stats = finalize_review(review, output)
    assert stats["accepted"] == 1
    assert stats["rejected"] == 1
