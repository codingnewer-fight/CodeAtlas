from pathlib import Path

import pytest

from codeatlas.evaluation import (
    EvaluationCase,
    benchmark_ablation,
    benchmark_paired,
    compare_retrievers,
    evaluate_cases,
    load_cases,
)
from codeatlas.models import CodeChunk, SearchHit


def hit(chunk_id: str, path: str, symbol: str) -> SearchHit:
    chunk = CodeChunk(
        id=chunk_id,
        relative_path=path,
        language="python",
        symbol=symbol,
        kind="function",
        start_line=1,
        end_line=2,
        content=f"def {symbol}(): pass",
        content_hash=chunk_id,
    )
    return SearchHit(chunk=chunk, score=1.0)


class FakeRetriever:
    def __init__(self, results: dict[str, list[SearchHit]]) -> None:
        self.results = results

    def search(self, repository: Path, query: str, *, top_k: int) -> list[SearchHit]:
        del repository
        return self.results[query][:top_k]


def test_metrics_support_file_and_symbol_labels() -> None:
    cases = [
        EvaluationCase(query="q1", relevant_files=("a.py", "b.py")),
        EvaluationCase(query="q2", relevant_symbols=("B.run",)),
    ]
    retriever = FakeRetriever(
        {
            "q1": [hit("x", "x.py", "noise"), hit("a", "a.py", "A.run")],
            "q2": [hit("b", "b.py", "B.run")],
        }
    )
    result = evaluate_cases(retriever, Path("."), cases, top_k=2)  # type: ignore[arg-type]
    assert result.hit_rate_at_k == 1.0
    assert result.recall_at_k == 0.75
    assert result.mrr == 0.75
    assert result.ndcg_at_k == pytest.approx(0.693426, rel=1e-5)
    assert result.cases[0].matched_labels == ("file:a.py",)


def test_ann_comparison_reports_overlap_and_deltas(tmp_path: Path) -> None:
    dataset = tmp_path / "evaluation.jsonl"
    dataset.write_text(
        '{"query":"q1","relevant_files":["a.py"]}\n'
        '{"query":"q2","relevant_symbols":["B.run"]}\n',
        encoding="utf-8",
    )
    exact = FakeRetriever(
        {
            "q1": [hit("x", "x.py", "noise"), hit("a", "a.py", "A.run")],
            "q2": [hit("b", "b.py", "B.run")],
        }
    )
    ann = FakeRetriever(
        {
            "q1": [hit("a", "a.py", "A.run"), hit("b", "b.py", "B.run")],
            "q2": [hit("b", "b.py", "B.run")],
        }
    )
    comparison = compare_retrievers(  # type: ignore[arg-type]
        exact,
        ann,
        Path("."),
        dataset,
        top_k=2,
    )
    assert comparison.top_k_overlap == pytest.approx(2 / 3)
    assert comparison.mrr_delta == pytest.approx(0.25)
    assert comparison.recall_delta == 0.0


def test_dataset_requires_relevance_labels(tmp_path: Path) -> None:
    dataset = tmp_path / "invalid.jsonl"
    dataset.write_text('{"query":"missing labels"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="relevant_files or relevant_symbols"):
        load_cases(dataset)


def test_ndcg_counts_each_relevance_label_once() -> None:
    cases = [EvaluationCase(query="q", relevant_files=("a.py",))]
    retriever = FakeRetriever(
        {
            "q": [
                hit("a1", "a.py", "A.one"),
                hit("a2", "a.py", "A.two"),
                hit("a3", "a.py", "A.three"),
            ]
        }
    )

    result = evaluate_cases(retriever, Path("."), cases, top_k=3)  # type: ignore[arg-type]

    assert result.ndcg_at_k == 1.0
    assert result.recall_at_k == 1.0


def test_ablation_reports_metric_deltas_from_bm25(tmp_path: Path) -> None:
    dataset = tmp_path / "evaluation.jsonl"
    dataset.write_text(
        '{"query":"q","relevant_files":["a.py"],"split":"test"}\n',
        encoding="utf-8",
    )
    retrievers = {
        "bm25": FakeRetriever({"q": [hit("x", "x.py", "noise")]}),
        "vector": FakeRetriever({"q": [hit("a", "a.py", "A.run")]}),
        "hybrid": FakeRetriever({"q": [hit("a", "a.py", "A.run")]}),
        "hybrid_graph": FakeRetriever({"q": [hit("a", "a.py", "A.run")]}),
    }

    result = benchmark_ablation(
        retrievers,
        Path("."),
        dataset,
        top_k=1,
        split="test",
    )

    assert result.variants["bm25"].hit_rate_at_k == 0.0
    assert result.variants["hybrid_graph"].hit_rate_at_k == 1.0
    assert result.deltas_vs_baseline["hybrid_graph"]["recall_at_k"] == 1.0
    assert result.split == "test"


def test_paired_benchmark_alternates_order_and_explains_failures(tmp_path: Path) -> None:
    dataset = tmp_path / "evaluation.jsonl"
    dataset.write_text(
        '{"id":"1","query":"q1","relevant_files":["a.py"],"split":"validation"}\n'
        '{"id":"2","query":"q2","relevant_files":["b.py"],"split":"validation"}\n'
        '{"id":"3","query":"q3","relevant_files":["c.py","d.py"],"split":"validation"}\n',
        encoding="utf-8",
    )
    calls: list[tuple[str, str]] = []

    class RecordingRetriever(FakeRetriever):
        def __init__(self, name: str, results: dict[str, list[SearchHit]]) -> None:
            super().__init__(results)
            self.name = name

        def search(self, repository: Path, query: str, *, top_k: int) -> list[SearchHit]:
            calls.append((self.name, query))
            return super().search(repository, query, top_k=top_k)

    baseline = RecordingRetriever(
        "baseline",
        {
            "q1": [hit("x", "x.py", "noise")],
            "q2": [hit("b", "b.py", "B.run")],
            "q3": [hit("c", "c.py", "C.run")],
        },
    )
    candidate = RecordingRetriever(
        "candidate",
        {
            "q1": [hit("a", "a.py", "A.run")],
            "q2": [hit("x", "x.py", "noise")],
            "q3": [hit("c", "c.py", "C.run"), hit("d", "d.py", "D.run")],
        },
    )

    result = benchmark_paired(
        baseline,
        candidate,
        tmp_path,
        dataset,
        baseline_name="baseline",
        candidate_name="candidate",
        top_k=2,
        split="validation",
        repeats=2,
    )

    assert calls == [
        ("baseline", "q1"), ("candidate", "q1"),  # warmup
        ("baseline", "q1"), ("candidate", "q1"),
        ("candidate", "q2"), ("baseline", "q2"),
        ("baseline", "q3"), ("candidate", "q3"),
        ("candidate", "q1"), ("baseline", "q1"),
        ("baseline", "q2"), ("candidate", "q2"),
        ("candidate", "q3"), ("baseline", "q3"),
    ]
    assert result.outcomes == {
        "new_hit": 1,
        "lost_hit": 1,
        "better_recall": 1,
        "worse_recall": 0,
        "unchanged": 0,
    }
    assert result.recall_delta == pytest.approx(1 / 6)
    assert result.cases[0].baseline_missed_labels == ("file:a.py",)
    assert result.cases[2].candidate_missed_labels == ()
    assert len(result.cases[0].baseline_latency_samples_ms) == 2
    assert "cases" not in result.to_dict(include_cases=False)

