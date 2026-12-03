from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from codeatlas.retrieval import HybridRetriever


@dataclass(slots=True, frozen=True)
class EvaluationResult:
    queries: int
    hits: int
    recall_at_k: float
    mrr: float
    latency_p50_ms: float
    latency_p95_ms: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * percentile)))
    return ordered[index]


def evaluate(
    retriever: HybridRetriever,
    repository: Path,
    dataset_path: Path,
    *,
    top_k: int,
) -> EvaluationResult:
    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    hits = 0
    reciprocal_ranks: list[float] = []
    latencies: list[float] = []
    for row in rows:
        started = time.perf_counter()
        results = retriever.search(repository, row["query"], top_k=top_k)
        latencies.append((time.perf_counter() - started) * 1000)
        relevant = {Path(path).as_posix() for path in row["relevant_files"]}
        rank = next(
            (
                index
                for index, result in enumerate(results, start=1)
                if result.chunk.relative_path in relevant
            ),
            None,
        )
        if rank is not None:
            hits += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    count = len(rows)
    return EvaluationResult(
        queries=count,
        hits=hits,
        recall_at_k=hits / count if count else 0.0,
        mrr=statistics.fmean(reciprocal_ranks) if reciprocal_ranks else 0.0,
        latency_p50_ms=_percentile(latencies, 0.50),
        latency_p95_ms=_percentile(latencies, 0.95),
    )

