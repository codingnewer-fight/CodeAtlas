from __future__ import annotations

import json
import math
import statistics
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Protocol

from codeatlas.models import SearchHit


@dataclass(slots=True, frozen=True)
class EvaluationCase:
    query: str
    relevant_files: tuple[str, ...] = ()
    relevant_symbols: tuple[str, ...] = ()
    case_id: str = ""
    split: str = ""
    commit: str = ""
    category: str = ""
    relevant_locations: tuple[tuple[str, int], ...] = ()

    @property
    def labels(self) -> set[str]:
        labels = {f"file:{path}" for path in self.relevant_files}
        labels.update(f"symbol:{symbol}" for symbol in self.relevant_symbols)
        labels.update(f"line:{path}:{line}" for path, line in self.relevant_locations)
        return labels


@dataclass(slots=True, frozen=True)
class QueryResult:
    query: str
    case_id: str
    split: str
    commit: str
    hit: bool
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    latency_ms: float
    matched_labels: tuple[str, ...]
    retrieved_chunk_ids: tuple[str, ...]
    retrieved_citations: tuple[str, ...]
    route: str = ""


@dataclass(slots=True, frozen=True)
class EvaluationResult:
    top_k: int
    queries: int
    hits: int
    hit_rate_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    latency_mean_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    cases: tuple[QueryResult, ...]

    def to_dict(self, *, include_cases: bool = True) -> dict[str, object]:
        payload = asdict(self)
        if not include_cases:
            payload.pop("cases", None)
        return payload


@dataclass(slots=True, frozen=True)
class RetrieverComparison:
    top_k: int
    exact: EvaluationResult
    ann: EvaluationResult
    top_k_overlap: float
    recall_delta: float
    mrr_delta: float
    ndcg_delta: float
    latency_speedup: float

    def to_dict(self, *, include_cases: bool = False) -> dict[str, object]:
        return {
            "top_k": self.top_k,
            "exact": self.exact.to_dict(include_cases=include_cases),
            "ann": self.ann.to_dict(include_cases=include_cases),
            "top_k_overlap": self.top_k_overlap,
            "recall_delta": self.recall_delta,
            "mrr_delta": self.mrr_delta,
            "ndcg_delta": self.ndcg_delta,
            "latency_speedup": self.latency_speedup,
        }


@dataclass(slots=True, frozen=True)
class AblationResult:
    repository: str
    dataset: str
    top_k: int
    baseline: str
    split: str | None
    variants: dict[str, EvaluationResult]
    deltas_vs_baseline: dict[str, dict[str, float]]

    def to_dict(self, *, include_cases: bool = False) -> dict[str, object]:
        return {
            "repository": self.repository,
            "dataset": self.dataset,
            "top_k": self.top_k,
            "baseline": self.baseline,
            "split": self.split,
            "variants": {
                name: result.to_dict(include_cases=include_cases)
                for name, result in self.variants.items()
            },
            "deltas_vs_baseline": self.deltas_vs_baseline,
        }


@dataclass(slots=True, frozen=True)
class PairedCaseResult:
    case_id: str
    query: str
    relevant_labels: tuple[str, ...]
    outcome: str
    recall_delta: float
    latency_delta_ms: float
    baseline_latency_samples_ms: tuple[float, ...]
    candidate_latency_samples_ms: tuple[float, ...]
    baseline: QueryResult
    candidate: QueryResult
    baseline_missed_labels: tuple[str, ...]
    candidate_missed_labels: tuple[str, ...]
    category: str = ""


@dataclass(slots=True, frozen=True)
class PairedBenchmarkResult:
    repository: str
    dataset: str
    split: str | None
    top_k: int
    repeats: int
    warmup: bool
    baseline_name: str
    candidate_name: str
    baseline: EvaluationResult
    candidate: EvaluationResult
    recall_delta: float
    ndcg_delta: float
    latency_delta_mean_ms: float
    latency_delta_median_ms: float
    outcomes: dict[str, int]
    cases: tuple[PairedCaseResult, ...]
    by_category: dict[str, dict[str, object]]

    def to_dict(self, *, include_cases: bool = True) -> dict[str, object]:
        return {
            "repository": self.repository,
            "dataset": self.dataset,
            "split": self.split,
            "top_k": self.top_k,
            "repeats": self.repeats,
            "warmup": self.warmup,
            "order": "alternating baseline/candidate by case and repeat",
            "baseline_name": self.baseline_name,
            "candidate_name": self.candidate_name,
            "baseline": self.baseline.to_dict(include_cases=False),
            "candidate": self.candidate.to_dict(include_cases=False),
            "recall_delta": self.recall_delta,
            "ndcg_delta": self.ndcg_delta,
            "latency_delta_mean_ms": self.latency_delta_mean_ms,
            "latency_delta_median_ms": self.latency_delta_median_ms,
            "outcomes": self.outcomes,
            "by_category": self.by_category,
            **({"cases": [asdict(case) for case in self.cases]} if include_cases else {}),
        }


class Retriever(Protocol):
    def search(self, repository: Path, query: str, *, top_k: int) -> list[SearchHit]: ...


def load_cases(dataset_path: Path, *, split: str | None = None) -> list[EvaluationCase]:
    cases: list[EvaluationCase] = []
    for line_number, line in enumerate(
        dataset_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON on line {line_number}: {error.msg}") from error
        query = str(row.get("query", "")).strip()
        row_split = str(row.get("split", "")).strip()
        if split is not None and row_split != split:
            continue
        relevant_files = tuple(Path(path).as_posix() for path in row.get("relevant_files", []))
        relevant_symbols = tuple(str(symbol) for symbol in row.get("relevant_symbols", []))
        locations = []
        for location in row.get("relevant_locations", []):
            path, separator, line = str(location).rpartition(":")
            if not path or not separator or not line.isdecimal() or int(line) < 1:
                raise ValueError(f"Invalid relevant location on line {line_number}: {location!r}")
            locations.append((Path(path).as_posix(), int(line)))
        if not query:
            raise ValueError(f"Missing query on line {line_number}")
        if not (relevant_files or relevant_symbols or locations):
            raise ValueError(
                f"Line {line_number} needs relevant_files or relevant_symbols or relevant_locations"
            )
        cases.append(
            EvaluationCase(
                query=query,
                relevant_files=relevant_files,
                relevant_symbols=relevant_symbols,
                case_id=str(row.get("id", row.get("commit", ""))),
                split=row_split,
                commit=str(row.get("commit", "")),
                category=str(row.get("category", "")),
                relevant_locations=tuple(locations),
            )
        )
    if split is not None and not cases:
        raise ValueError(f"Dataset contains no cases for split: {split}")
    return cases


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * percentile)))
    return ordered[index]


def _labels_for_hit(hit: SearchHit, case: EvaluationCase) -> set[str]:
    labels: set[str] = set()
    if hit.chunk.relative_path in case.relevant_files:
        labels.add(f"file:{hit.chunk.relative_path}")
    if hit.chunk.symbol in case.relevant_symbols:
        labels.add(f"symbol:{hit.chunk.symbol}")
    for path, line in case.relevant_locations:
        if path == hit.chunk.relative_path and hit.chunk.start_line <= line <= hit.chunk.end_line:
            labels.add(f"line:{path}:{line}")
    return labels


def _score_query(
    case: EvaluationCase,
    results: list[SearchHit],
    *,
    top_k: int,
    latency_ms: float,
    route: str = "",
) -> QueryResult:
    matched: set[str] = set()
    relevance: list[int] = []
    first_relevant_rank: int | None = None
    for rank, hit in enumerate(results[:top_k], start=1):
        labels = _labels_for_hit(hit, case)
        new_labels = labels - matched
        relevance.append(1 if new_labels else 0)
        if new_labels and first_relevant_rank is None:
            first_relevant_rank = rank
        matched.update(new_labels)

    recall = len(matched) / len(case.labels)
    discounted_gain = sum(
        relevant / math.log2(rank + 1) for rank, relevant in enumerate(relevance, start=1)
    )
    ideal_relevant = min(len(case.labels), top_k)
    ideal_gain = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_relevant + 1))
    return QueryResult(
        query=case.query,
        case_id=case.case_id,
        split=case.split,
        commit=case.commit,
        hit=first_relevant_rank is not None,
        recall_at_k=recall,
        reciprocal_rank=1.0 / first_relevant_rank if first_relevant_rank else 0.0,
        ndcg_at_k=discounted_gain / ideal_gain if ideal_gain else 0.0,
        latency_ms=latency_ms,
        matched_labels=tuple(sorted(matched)),
        route=route,
        retrieved_chunk_ids=tuple(hit.chunk.id for hit in results[:top_k]),
        retrieved_citations=tuple(hit.chunk.citation for hit in results[:top_k]),
    )


def evaluate_cases(
    retriever: Retriever,
    repository: Path,
    cases: list[EvaluationCase],
    *,
    top_k: int,
) -> EvaluationResult:
    query_results: list[QueryResult] = []
    for case in cases:
        started = time.perf_counter()
        results = retriever.search(repository, case.query, top_k=top_k)
        latency_ms = (time.perf_counter() - started) * 1000
        query_results.append(_score_query(case, results, top_k=top_k, latency_ms=latency_ms))

    return _aggregate_query_results(query_results, top_k=top_k)


def _aggregate_query_results(query_results: list[QueryResult], *, top_k: int) -> EvaluationResult:
    count = len(query_results)
    latencies = [result.latency_ms for result in query_results]
    hits = sum(result.hit for result in query_results)
    return EvaluationResult(
        top_k=top_k,
        queries=count,
        hits=hits,
        hit_rate_at_k=hits / count if count else 0.0,
        recall_at_k=(
            statistics.fmean(result.recall_at_k for result in query_results)
            if query_results
            else 0.0
        ),
        mrr=(
            statistics.fmean(result.reciprocal_rank for result in query_results)
            if query_results
            else 0.0
        ),
        ndcg_at_k=(
            statistics.fmean(result.ndcg_at_k for result in query_results) if query_results else 0.0
        ),
        latency_mean_ms=statistics.fmean(latencies) if latencies else 0.0,
        latency_p50_ms=_percentile(latencies, 0.50),
        latency_p95_ms=_percentile(latencies, 0.95),
        cases=tuple(query_results),
    )


def benchmark_paired(
    baseline: Retriever,
    candidate: Retriever,
    repository: Path,
    dataset_path: Path,
    *,
    baseline_name: str,
    candidate_name: str,
    top_k: int,
    split: str | None = None,
    repeats: int = 2,
    warmup: bool = True,
) -> PairedBenchmarkResult:
    if top_k < 1 or repeats < 1:
        raise ValueError("Top-K and repeats must be positive")
    if baseline_name == candidate_name:
        raise ValueError("Baseline and candidate must be different")
    cases = load_cases(dataset_path, split=split)
    if not cases:
        raise ValueError("Dataset contains no evaluation cases")

    retrievers = {baseline_name: baseline, candidate_name: candidate}
    samples: dict[str, list[list[QueryResult]]] = {name: [[] for _ in cases] for name in retrievers}
    if warmup:
        for retriever in retrievers.values():
            retriever.search(repository, cases[0].query, top_k=top_k)

    for repeat in range(repeats):
        for index, case in enumerate(cases):
            order = (
                (baseline_name, candidate_name)
                if (index + repeat) % 2 == 0
                else (candidate_name, baseline_name)
            )
            for name in order:
                retriever = retrievers[name]
                routed_search = getattr(retriever, "search_with_route", None)
                started = time.perf_counter()
                if callable(routed_search):
                    route, hits = routed_search(repository, case.query, top_k=top_k)
                else:
                    route, hits = "", retriever.search(repository, case.query, top_k=top_k)
                latency_ms = (time.perf_counter() - started) * 1000
                samples[name][index].append(
                    _score_query(case, hits, top_k=top_k, latency_ms=latency_ms, route=route)
                )

    summarized: dict[str, list[QueryResult]] = {
        name: [
            replace(runs[0], latency_ms=statistics.median(run.latency_ms for run in runs))
            for runs in per_case
        ]
        for name, per_case in samples.items()
    }
    baseline_result = _aggregate_query_results(summarized[baseline_name], top_k=top_k)
    candidate_result = _aggregate_query_results(summarized[candidate_name], top_k=top_k)
    paired_cases: list[PairedCaseResult] = []
    outcomes = {
        "new_hit": 0,
        "lost_hit": 0,
        "better_recall": 0,
        "worse_recall": 0,
        "unchanged": 0,
    }
    for index, (case, first, second) in enumerate(
        zip(cases, baseline_result.cases, candidate_result.cases, strict=True)
    ):
        recall_delta = second.recall_at_k - first.recall_at_k
        if second.hit and not first.hit:
            outcome = "new_hit"
        elif first.hit and not second.hit:
            outcome = "lost_hit"
        elif recall_delta > 0:
            outcome = "better_recall"
        elif recall_delta < 0:
            outcome = "worse_recall"
        else:
            outcome = "unchanged"
        outcomes[outcome] += 1
        paired_cases.append(
            PairedCaseResult(
                case_id=case.case_id,
                category=case.category,
                query=case.query,
                relevant_labels=tuple(sorted(case.labels)),
                outcome=outcome,
                recall_delta=recall_delta,
                latency_delta_ms=second.latency_ms - first.latency_ms,
                baseline_latency_samples_ms=tuple(
                    run.latency_ms for run in samples[baseline_name][index]
                ),
                candidate_latency_samples_ms=tuple(
                    run.latency_ms for run in samples[candidate_name][index]
                ),
                baseline=first,
                candidate=second,
                baseline_missed_labels=tuple(sorted(case.labels - set(first.matched_labels))),
                candidate_missed_labels=tuple(sorted(case.labels - set(second.matched_labels))),
            )
        )
    latency_deltas = [case.latency_delta_ms for case in paired_cases]
    by_category = {}
    for category in sorted({case.category for case in paired_cases if case.category}):
        group = [case for case in paired_cases if case.category == category]
        by_category[category] = {
            "baseline": _aggregate_query_results(
                [case.baseline for case in group], top_k=top_k
            ).to_dict(include_cases=False),
            "candidate": _aggregate_query_results(
                [case.candidate for case in group], top_k=top_k
            ).to_dict(include_cases=False),
        }
    return PairedBenchmarkResult(
        repository=str(repository.resolve()),
        dataset=str(dataset_path.resolve()),
        split=split,
        top_k=top_k,
        repeats=repeats,
        warmup=warmup,
        baseline_name=baseline_name,
        candidate_name=candidate_name,
        baseline=baseline_result,
        candidate=candidate_result,
        recall_delta=candidate_result.recall_at_k - baseline_result.recall_at_k,
        ndcg_delta=candidate_result.ndcg_at_k - baseline_result.ndcg_at_k,
        latency_delta_mean_ms=statistics.fmean(latency_deltas),
        latency_delta_median_ms=statistics.median(latency_deltas),
        outcomes=outcomes,
        cases=tuple(paired_cases),
        by_category=by_category,
    )


def evaluate(
    retriever: Retriever,
    repository: Path,
    dataset_path: Path,
    *,
    top_k: int,
    split: str | None = None,
) -> EvaluationResult:
    return evaluate_cases(
        retriever,
        repository,
        load_cases(dataset_path, split=split),
        top_k=top_k,
    )


def compare_retrievers(
    exact: Retriever,
    ann: Retriever,
    repository: Path,
    dataset_path: Path,
    *,
    top_k: int,
    split: str | None = None,
) -> RetrieverComparison:
    cases = load_cases(dataset_path, split=split)
    exact_result = evaluate_cases(exact, repository, cases, top_k=top_k)
    ann_result = evaluate_cases(ann, repository, cases, top_k=top_k)
    overlaps: list[float] = []
    for exact_case, ann_case in zip(exact_result.cases, ann_result.cases, strict=True):
        exact_ids = set(exact_case.retrieved_chunk_ids)
        ann_ids = set(ann_case.retrieved_chunk_ids)
        denominator = len(exact_ids | ann_ids)
        overlaps.append(len(exact_ids & ann_ids) / denominator if denominator else 1.0)
    return RetrieverComparison(
        top_k=top_k,
        exact=exact_result,
        ann=ann_result,
        top_k_overlap=statistics.fmean(overlaps) if overlaps else 1.0,
        recall_delta=ann_result.recall_at_k - exact_result.recall_at_k,
        mrr_delta=ann_result.mrr - exact_result.mrr,
        ndcg_delta=ann_result.ndcg_at_k - exact_result.ndcg_at_k,
        latency_speedup=(
            exact_result.latency_mean_ms / ann_result.latency_mean_ms
            if ann_result.latency_mean_ms
            else 0.0
        ),
    )


def benchmark_ablation(
    retrievers: Mapping[str, Retriever],
    repository: Path,
    dataset_path: Path,
    *,
    top_k: int,
    baseline: str = "bm25",
    split: str | None = None,
) -> AblationResult:
    if baseline not in retrievers:
        raise ValueError(f"Unknown baseline retriever: {baseline}")
    cases = load_cases(dataset_path, split=split)
    variants = {
        name: evaluate_cases(retriever, repository, cases, top_k=top_k)
        for name, retriever in retrievers.items()
    }
    reference = variants[baseline]
    deltas: dict[str, dict[str, float]] = {}
    for name, result in variants.items():
        deltas[name] = {
            "hit_rate_at_k": result.hit_rate_at_k - reference.hit_rate_at_k,
            "recall_at_k": result.recall_at_k - reference.recall_at_k,
            "mrr": result.mrr - reference.mrr,
            "ndcg_at_k": result.ndcg_at_k - reference.ndcg_at_k,
            "latency_mean_ms": result.latency_mean_ms - reference.latency_mean_ms,
        }
    return AblationResult(
        repository=str(repository.resolve()),
        dataset=str(dataset_path.resolve()),
        top_k=top_k,
        baseline=baseline,
        split=split,
        variants=variants,
        deltas_vs_baseline=deltas,
    )
