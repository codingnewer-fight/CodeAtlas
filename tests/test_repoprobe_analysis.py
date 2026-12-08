from __future__ import annotations

import json
from pathlib import Path

from codeatlas.repoprobe_analysis import analyze_repoprobe_results


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_builds_failure_taxonomy_and_markdown_report(tmp_path: Path) -> None:
    snapshot = "a" * 40
    catalog = tmp_path / "catalog"
    (catalog / "dataset").mkdir(parents=True)
    (catalog / "repos_info.json").write_text(
        json.dumps(
            [
                {
                    "name": "google/adk-python",
                    "url": "https://example.test/adk-python",
                    "primary_language": "Python",
                    "snapshot": {"git": {"head": snapshot, "branch": "main"}},
                }
            ]
        ),
        encoding="utf-8",
    )
    result = tmp_path / "results" / "google__adk-python" / snapshot[:12]
    variant = {
        "hit_rate_at_k": 0.8,
        "recall_at_k": 0.7,
        "mrr": 0.6,
        "ndcg_at_k": 0.5,
        "latency_mean_ms": 100.0,
        "latency_p95_ms": 120.0,
    }
    write_json(
        result / "summary.json",
        {
            "configuration": {
                "repoprobe_catalog_commit": "catalog-sha",
                "embedding_identity": "ollama:bge-m3",
            },
            "scale": {
                "files": 100,
                "chunks": 500,
                "symbols": 300,
                "edges": 900,
                "state_bytes": 1024 * 1024,
            },
            "index_update": {"elapsed_seconds": 12.5},
            "ablation": {
                "variants": {
                    name: variant
                    for name in ("bm25", "vector", "hybrid", "hybrid_graph")
                }
            },
        },
    )
    write_json(
        result / "repoprobe-question-traces-summary.json",
        {"retrieval_latency_mean_ms": 90.0, "retrieval_latency_p95_ms": 110.0},
    )
    write_json(
        result / "repoprobe-question-answers-summary.json",
        {"configuration": {"chat_model": "answer-model"}},
    )
    write_json(
        result / "repoprobe-checklist-summary.json",
        {
            "configuration": {"scoring_model": "judge-model"},
            "normalized_score": 0.5,
            "citation_grounded_rate": 0.5,
            "hallucination_rate": 0.5,
        },
    )
    traces = [
        {
            "question_id": "q1",
            "taxonomy": "Architecture",
            "difficulty": "Medium",
            "answer_latency_ms": 100.0,
            "answer_error": None,
            "evidence": [{"citation": "a.py:1-2"}],
        },
        {
            "question_id": "q2",
            "taxonomy": "Implementation",
            "difficulty": "Medium",
            "answer_latency_ms": 200.0,
            "answer_error": None,
            "evidence": [{"citation": "b.py:1-2"}],
        },
    ]
    scores = [
        {
            "question_id": "q1",
            "taxonomy": "Architecture",
            "difficulty": "Medium",
            "normalized_score": 0.9,
            "citation_grounded": True,
            "hallucination": False,
            "successful_attempts": 1,
        },
        {
            "question_id": "q2",
            "taxonomy": "Implementation",
            "difficulty": "Medium",
            "normalized_score": 0.1,
            "citation_grounded": False,
            "hallucination": True,
            "successful_attempts": 1,
        },
    ]
    write_jsonl(result / "repoprobe-question-answers.jsonl", traces)
    write_jsonl(result / "repoprobe-checklist-scores.jsonl", scores)

    summary = analyze_repoprobe_results(
        "adk-python",
        tmp_path,
        catalog_root=catalog,
    )

    assert summary.questions == 2
    assert summary.score_distribution == {"strong": 1, "partial": 0, "low": 1}
    assert summary.category_counts["grounding_refusal"] == 1
    assert summary.category_counts["hallucination"] == 1
    assert summary.answer_latency_mean_ms == 150.0
    assert summary.by_taxonomy["Architecture"]["normalized_score"] == 0.9
    report = Path(summary.paths["report"]).read_text(encoding="utf-8")
    assert "reproducible local benchmark" in report
    assert "CodeAtlas release: `v0.15.0`" in report
    assert "Automatic failure taxonomy" in report
    assert "Checklist score: 50.0%" in report
