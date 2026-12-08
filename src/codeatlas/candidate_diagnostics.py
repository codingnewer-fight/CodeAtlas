from __future__ import annotations

from collections import Counter
from pathlib import Path

from codeatlas.evaluation import _labels_for_hit, load_cases
from codeatlas.models import SearchHit
from codeatlas.retrieval import HybridRetriever


def diagnose_candidates(
    retriever: HybridRetriever,
    repository: Path,
    dataset: Path,
    *,
    top_k: int,
    split: str | None = None,
    category: str | None = None,
) -> dict[str, object]:
    cases = [
        case
        for case in load_cases(dataset, split=split)
        if category is None or case.category == category
    ]
    if not cases:
        raise ValueError("No matching evaluation questions")
    counts: Counter[str] = Counter()
    details = []
    for case in cases:
        hits, candidates = retriever.search_with_candidates(repository, case.query, top_k=top_k)
        ranks: dict[str, dict[str, int]] = {label: {} for label in sorted(case.labels)}
        stages = {
            **candidates,
            "returned": [hit.chunk for hit in hits],
        }
        for stage, chunks in stages.items():
            for rank, chunk in enumerate(chunks, 1):
                for label in _labels_for_hit(SearchHit(chunk=chunk, score=0.0), case):
                    ranks[label].setdefault(stage, rank)
        rows = []
        for label, locations in ranks.items():
            if "returned" in locations:
                outcome = "returned"
            elif "before_file_limit" not in locations:
                outcome = "absent_from_candidates"
            elif locations["before_file_limit"] <= top_k:
                outcome = "displaced_by_file_limit"
            else:
                outcome = "ranked_below_top_k"
            counts[outcome] += 1
            rows.append({"label": label, "ranks": locations, "outcome": outcome})
        details.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "query": case.query,
                "stage_sizes": {name: len(chunks) for name, chunks in stages.items()},
                "labels": rows,
            }
        )
    return {"top_k": top_k, "queries": len(cases), "counts": dict(counts), "cases": details}
