from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from codeatlas.models import SearchHit
from codeatlas.retrieval import HybridRetriever

_GRAPH_INTENT = re.compile(
    r"调用链|谁调用|调用了谁|被.{0,12}调用|依赖关系|call graph|call chain|who calls|what calls",
    re.IGNORECASE,
)
_LOCATE_INTENT = re.compile(
    r"在哪|哪里|定位|查找|找到|定义在|位置|\b(where|locate|find|which file)\b",
    re.IGNORECASE,
)
_CODE_IDENTIFIER = re.compile(
    r"`[A-Za-z_][A-Za-z_0-9.]*`|"
    r"\b[A-Za-z_][A-Za-z_0-9./-]*\.(?:py|js|ts|tsx|go|java|rs|cpp|h)\b|"
    r"\b[A-Za-z_][A-Za-z_0-9]*_[A-Za-z_0-9]+\b"
)


def query_nonempty(query: str) -> bool:
    return bool(query.strip())


class AdaptiveRetriever:
    """Deterministic, inspectable routing; opt-in until paired evaluation passes."""

    def __init__(
        self,
        lexical: HybridRetriever,
        hybrid: HybridRetriever,
        graph: HybridRetriever,
    ) -> None:
        self.retrievers = {"lexical": lexical, "hybrid": hybrid, "graph": graph}

    def route(self, query: str) -> str:
        # Long discussion bodies and Git messages contain incidental keywords.
        # Route only short, explicit user requests; retain hybrid for the rest.
        if len(query.strip()) > 240:
            return "hybrid"
        if _GRAPH_INTENT.search(query):
            return "graph"
        if _LOCATE_INTENT.search(query) and _CODE_IDENTIFIER.search(query):
            return "lexical"
        return "hybrid"

    def search_with_route(
        self, repository: Path, query: str, *, top_k: int = 10
    ) -> tuple[str, list[SearchHit]]:
        route = self.route(query)
        hits = self.retrievers[route].search(repository, query, top_k=top_k)
        if route == "lexical" and not hits:
            return "hybrid_fallback", self.retrievers["hybrid"].search(
                repository, query, top_k=top_k
            )
        return route, hits

    def search(self, repository: Path, query: str, *, top_k: int = 10) -> list[SearchHit]:
        return self.search_with_route(repository, query, top_k=top_k)[1]

    def search_many(
        self, repository: Path, queries: Sequence[str], *, top_k: int = 10
    ) -> list[list[SearchHit]]:
        if top_k < 1:
            raise ValueError("Top-K must be positive")
        results: list[list[SearchHit]] = [[] for _ in queries]
        routes = [self.route(query) for query in queries]
        for route, retriever in self.retrievers.items():
            indices = [index for index, selected in enumerate(routes) if selected == route]
            if not indices:
                continue
            batches = retriever.search_many(
                repository, [queries[index] for index in indices], top_k=top_k
            )
            for index, hits in zip(indices, batches, strict=True):
                results[index] = hits
        fallback_indices = [
            index
            for index, route in enumerate(routes)
            if route == "lexical" and query_nonempty(queries[index]) and not results[index]
        ]
        if fallback_indices:
            batches = self.retrievers["hybrid"].search_many(
                repository, [queries[index] for index in fallback_indices], top_k=top_k
            )
            for index, hits in zip(fallback_indices, batches, strict=True):
                results[index] = hits
        return results

    def search_with_profile(
        self, repository: Path, query: str, *, top_k: int = 10
    ) -> tuple[str, list[SearchHit], dict[str, float]]:
        route = self.route(query)
        hits, timings = self.retrievers[route].search_with_profile(repository, query, top_k=top_k)
        if route == "lexical" and not hits:
            fallback_hits, fallback_timings = self.retrievers["hybrid"].search_with_profile(
                repository, query, top_k=top_k
            )
            timings = {"first_pass_" + key: value for key, value in timings.items()} | {
                "fallback_" + key: value for key, value in fallback_timings.items()
            }
            timings["total_ms"] = timings["first_pass_total_ms"] + timings["fallback_total_ms"]
            return "hybrid_fallback", fallback_hits, timings
        return route, hits, timings
