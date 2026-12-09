from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from codeatlas.ann import PersistentVectorIndex
from codeatlas.call_ranking import prefers_runtime_code, runtime_weight, scoped_call_request
from codeatlas.embeddings import Embedder
from codeatlas.models import CodeChunk, SearchHit
from codeatlas.query_rewrite import MultiQueryRetriever, QueryRewriter
from codeatlas.storage import Storage

if TYPE_CHECKING:
    from codeatlas.adaptive_retrieval import AdaptiveRetriever
    from codeatlas.exact_navigation import ExactNavigationRetriever


def _dot(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right):
        return float("-inf")
    return sum(a * b for a, b in zip(left, right, strict=True))


class HybridRetriever:
    def __init__(
        self,
        storage: Storage,
        embedder: Embedder,
        *,
        lexical_weight: float = 1.0,
        vector_weight: float = 1.0,
        graph_weight: float = 0.7,
        rrf_k: int = 60,
        vector_index: PersistentVectorIndex | None = None,
        enable_lexical: bool = True,
        enable_vector: bool = True,
        enable_graph: bool = True,
        prefer_runtime_calls: bool = False,
        enable_scoped_calls: bool = False,
        max_chunks_per_file: int | None = None,
    ) -> None:
        self.storage = storage
        self.embedder = embedder
        self.lexical_weight = lexical_weight
        self.vector_weight = vector_weight
        self.graph_weight = graph_weight
        self.rrf_k = rrf_k
        self.vector_index = vector_index
        self.enable_lexical = enable_lexical
        self.enable_vector = enable_vector
        self.enable_graph = enable_graph
        self.prefer_runtime_calls = prefer_runtime_calls
        self.enable_scoped_calls = enable_scoped_calls
        if max_chunks_per_file is not None and max_chunks_per_file < 1:
            raise ValueError("Maximum chunks per file must be positive")
        self.max_chunks_per_file = max_chunks_per_file
        if not enable_lexical and not enable_vector:
            raise ValueError("At least one seed retriever must be enabled")

    def search(self, repository: Path, query: str, *, top_k: int = 10) -> list[SearchHit]:
        return self.search_many(repository, (query,), top_k=top_k)[0]

    def search_with_profile(
        self, repository: Path, query: str, *, top_k: int = 10
    ) -> tuple[list[SearchHit], dict[str, float]]:
        timings: dict[str, float] = {}
        start = perf_counter()
        hits = self.search_many(repository, (query,), top_k=top_k, _profile=timings)[0]
        timings["total_ms"] = (perf_counter() - start) * 1000
        return hits, timings

    def search_with_candidates(
        self, repository: Path, query: str, *, top_k: int = 10
    ) -> tuple[list[SearchHit], dict[str, list[CodeChunk]]]:
        candidates: dict[str, list[CodeChunk]] = {}
        hits = self.search_many(repository, (query,), top_k=top_k, _candidates=candidates)[0]
        return hits, candidates

    def search_many(
        self,
        repository: Path,
        queries: Sequence[str],
        *,
        top_k: int = 10,
        _profile: dict[str, float] | None = None,
        _candidates: dict[str, list[CodeChunk]] | None = None,
    ) -> list[list[SearchHit]]:
        if top_k < 1:
            raise ValueError("Top-K must be positive")
        nonempty = [(index, query) for index, query in enumerate(queries) if query.strip()]
        if not nonempty:
            return [[] for _ in queries]

        def timed(name: str, operation):
            start = perf_counter()
            try:
                return operation()
            finally:
                if _profile is not None:
                    _profile[name] = (perf_counter() - start) * 1000

        repository_id = timed(
            "repository_lookup_ms",
            lambda: self.storage.repository_id(str(repository.resolve())),
        )
        candidate_limit = max(50, top_k * 5)
        lexical_results: dict[int, list[CodeChunk]] = {}
        if self.enable_vector and nonempty and self.enable_lexical:
            with ThreadPoolExecutor(max_workers=1) as executor:
                embedding = executor.submit(
                    timed,
                    "embedding_ms",
                    lambda: self.embedder.embed([query for _, query in nonempty]),
                )
                lexical_results = timed(
                    "lexical_ms",
                    lambda: {
                        index: self.storage.lexical_search(repository_id, query, candidate_limit)
                        for index, query in nonempty
                    },
                )
                vectors = embedding.result()
        else:
            if self.enable_lexical:
                lexical_results = timed(
                    "lexical_ms",
                    lambda: {
                        index: self.storage.lexical_search(repository_id, query, candidate_limit)
                        for index, query in nonempty
                    },
                )
            vectors = (
                timed(
                    "embedding_ms",
                    lambda: self.embedder.embed([query for _, query in nonempty]),
                )
                if self.enable_vector and nonempty
                else []
            )
        query_vectors = (
            {index: vector for (index, _), vector in zip(nonempty, vectors, strict=True)}
            if self.enable_vector
            else {}
        )
        return [
            (
                self._search(
                    repository_id,
                    lexical_results.get(index, []),
                    query_vectors.get(index),
                    top_k,
                    _profile,
                    query=query,
                    candidates=_candidates,
                )
                if query.strip()
                else []
            )
            for index, query in enumerate(queries)
        ]

    def _search(
        self,
        repository_id: int,
        lexical: list[CodeChunk],
        query_vector: tuple[float, ...] | None,
        top_k: int,
        profile: dict[str, float] | None = None,
        *,
        query: str,
        candidates: dict[str, list[CodeChunk]] | None = None,
    ) -> list[SearchHit]:
        candidate_limit = max(50, top_k * 5)
        vector = []
        if self.enable_vector:
            if query_vector is None:
                raise ValueError("Missing embedding for a non-empty query")
            started = perf_counter()
            vector = self._vector_search(repository_id, query_vector, candidate_limit)
            if profile is not None:
                profile["vector_search_ms"] = (perf_counter() - started) * 1000

        scores: dict[str, float] = defaultdict(float)
        chunks: dict[str, CodeChunk] = {}
        lexical_ranks: dict[str, int] = {}
        vector_ranks: dict[str, int] = {}
        graph_ranks: dict[str, int] = {}

        for rank, chunk in enumerate(lexical, start=1):
            chunks[chunk.id] = chunk
            lexical_ranks[chunk.id] = rank
            scores[chunk.id] += self.lexical_weight / (self.rrf_k + rank)
        for rank, chunk in enumerate(vector, start=1):
            chunks[chunk.id] = chunk
            vector_ranks[chunk.id] = rank
            scores[chunk.id] += self.vector_weight / (self.rrf_k + rank)

        graph = []
        graph_started = perf_counter()
        if self.enable_graph:
            seed_ids = [chunk.id for chunk in lexical[:10]]
            seed_ids.extend(chunk.id for chunk in vector[:10])
            graph = self.storage.graph_neighbors(
                repository_id,
                list(dict.fromkeys(seed_ids)),
                limit=candidate_limit,
            )
        if profile is not None and self.enable_graph:
            profile["graph_ms"] = (perf_counter() - graph_started) * 1000
        fusion_started = perf_counter()
        for rank, chunk in enumerate(graph, start=1):
            chunks[chunk.id] = chunk
            graph_ranks[chunk.id] = rank
            scores[chunk.id] += self.graph_weight / (self.rrf_k + rank)

        if self.prefer_runtime_calls and prefers_runtime_code(query):
            for chunk_id in scores:
                scores[chunk_id] *= runtime_weight(chunks[chunk_id].relative_path)

        call_sites: list[CodeChunk] = []
        scoped_call_ranks: dict[str, int] = {}
        if self.enable_scoped_calls:
            started = perf_counter()
            seeds = sorted(scores, key=scores.__getitem__, reverse=True)[:12]
            request = scoped_call_request(query, [chunks[chunk_id] for chunk_id in seeds])
            if request is not None:
                caller, terms = request
                call_sites = self.storage.scoped_call_sites(repository_id, caller, terms)
                for rank, chunk in enumerate(call_sites, start=1):
                    chunks[chunk.id] = chunk
                    # Call-line matches in an identified caller are stronger than a name match.
                    scores[chunk.id] += 1.75 / (self.rrf_k + rank)
                    graph_ranks.setdefault(chunk.id, rank)
                    scoped_call_ranks[chunk.id] = rank
                if profile is not None:
                    elapsed = (perf_counter() - started) * 1000
                    profile["call_sites_ms"] = elapsed
                    fusion_started += elapsed / 1000
            if candidates is not None:
                candidates["call_sites"] = call_sites

        ranked = sorted(scores, key=scores.__getitem__, reverse=True)
        if candidates is not None:
            candidates.update(
                lexical=lexical, vector=vector, graph=graph,
                before_file_limit=[chunks[chunk_id] for chunk_id in ranked],
            )
        if self.max_chunks_per_file is not None:
            selected: list[str] = []
            deferred: list[str] = []
            file_counts: dict[str, int] = defaultdict(int)
            for chunk_id in ranked:
                path = chunks[chunk_id].relative_path
                if file_counts[path] < self.max_chunks_per_file:
                    selected.append(chunk_id)
                    file_counts[path] += 1
                else:
                    deferred.append(chunk_id)
                if len(selected) >= top_k:
                    break
            if len(selected) < top_k:
                selected.extend(deferred[: top_k - len(selected)])
            ranked = selected
        else:
            ranked = ranked[:top_k]
        if profile is not None:
            profile["fusion_ms"] = (perf_counter() - fusion_started) * 1000
        return [
            SearchHit(
                chunk=chunks[chunk_id],
                score=scores[chunk_id],
                lexical_rank=lexical_ranks.get(chunk_id),
                vector_rank=vector_ranks.get(chunk_id),
                graph_rank=graph_ranks.get(chunk_id),
                scoped_call_rank=scoped_call_ranks.get(chunk_id),
            )
            for chunk_id in ranked
        ]

    def _vector_search(
        self,
        repository_id: int,
        query_vector: tuple[float, ...],
        limit: int,
    ) -> list[CodeChunk]:
        if self.vector_index is not None and self.vector_index.exists(repository_id):
            keys = self.vector_index.search(repository_id, query_vector, limit)
            return self.storage.chunks_by_vector_keys(repository_id, keys)
        all_chunks = self.storage.all_chunks(repository_id)
        return sorted(
            all_chunks,
            key=lambda chunk: _dot(query_vector, chunk.embedding),
            reverse=True,
        )[:limit]


def build_ablation_retrievers(
    storage: Storage,
    embedder: Embedder,
    *,
    vector_index: PersistentVectorIndex | None,
    query_rewriter: QueryRewriter | None = None,
    query_rrf_k: int = 60,
    query_candidate_multiplier: int = 2,
    max_chunks_per_file: int | None = None,
) -> dict[
    str, HybridRetriever | MultiQueryRetriever | AdaptiveRetriever | ExactNavigationRetriever
]:
    shared = {
        "storage": storage,
        "embedder": embedder,
        "vector_index": vector_index,
    }
    hybrid = HybridRetriever(**shared, enable_graph=False)
    hybrid_graph = HybridRetriever(**shared)
    retrievers: dict[
        str, HybridRetriever | MultiQueryRetriever | AdaptiveRetriever | ExactNavigationRetriever
    ] = {
        "bm25": HybridRetriever(
            **shared,
            enable_vector=False,
            enable_graph=False,
        ),
        "vector": HybridRetriever(
            **shared,
            enable_lexical=False,
            enable_graph=False,
        ),
        "hybrid": hybrid,
        "hybrid_graph": hybrid_graph,
    }
    if max_chunks_per_file is not None:
        diverse = HybridRetriever(
            **shared, enable_graph=False, max_chunks_per_file=max_chunks_per_file
        )
        retrievers["hybrid_diverse"] = diverse
        retrievers["call_source"] = HybridRetriever(
            **shared, enable_graph=False, max_chunks_per_file=max_chunks_per_file,
            prefer_runtime_calls=True,
        )
        retrievers["call_sites"] = HybridRetriever(
            **shared, enable_graph=False, max_chunks_per_file=max_chunks_per_file,
            prefer_runtime_calls=True, enable_scoped_calls=True,
        )
        retrievers["hybrid_graph_diverse"] = HybridRetriever(
            **shared, max_chunks_per_file=max_chunks_per_file
        )
        from codeatlas.adaptive_retrieval import AdaptiveRetriever

        retrievers["adaptive"] = AdaptiveRetriever(
            retrievers["bm25"],
            retrievers["hybrid_diverse"],
            retrievers["hybrid_graph_diverse"],
        )
        from codeatlas.exact_navigation import ExactNavigationRetriever

        retrievers["exact_navigation"] = ExactNavigationRetriever(storage, diverse)
        retrievers["navigation_and_calls"] = ExactNavigationRetriever(
            storage, retrievers["call_sites"]
        )
    if query_rewriter is not None:
        retrievers["hybrid_multi_query"] = MultiQueryRetriever(
            hybrid,
            query_rewriter,
            rrf_k=query_rrf_k,
            candidate_multiplier=query_candidate_multiplier,
        )
        retrievers["hybrid_graph_multi_query"] = MultiQueryRetriever(
            hybrid_graph,
            query_rewriter,
            rrf_k=query_rrf_k,
            candidate_multiplier=query_candidate_multiplier,
        )
    return retrievers
