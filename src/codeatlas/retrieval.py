from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from codeatlas.ann import PersistentVectorIndex
from codeatlas.embeddings import Embedder
from codeatlas.models import CodeChunk, SearchHit
from codeatlas.query_rewrite import MultiQueryRetriever, QueryRewriter
from codeatlas.storage import Storage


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
        if not enable_lexical and not enable_vector:
            raise ValueError("At least one seed retriever must be enabled")

    def search(self, repository: Path, query: str, *, top_k: int = 10) -> list[SearchHit]:
        return self.search_many(repository, (query,), top_k=top_k)[0]

    def search_many(
        self,
        repository: Path,
        queries: Sequence[str],
        *,
        top_k: int = 10,
    ) -> list[list[SearchHit]]:
        if top_k < 1:
            raise ValueError("Top-K must be positive")
        repository_id = self.storage.repository_id(str(repository.resolve()))
        query_vectors: dict[int, tuple[float, ...]] = {}
        nonempty = [
            (index, query)
            for index, query in enumerate(queries)
            if query.strip()
        ]
        if self.enable_vector and nonempty:
            vectors = self.embedder.embed([query for _, query in nonempty])
            query_vectors = {
                index: vector
                for (index, _), vector in zip(nonempty, vectors, strict=True)
            }
        return [
            (
                self._search(repository_id, query, query_vectors.get(index), top_k)
                if query.strip()
                else []
            )
            for index, query in enumerate(queries)
        ]

    def _search(
        self,
        repository_id: int,
        query: str,
        query_vector: tuple[float, ...] | None,
        top_k: int,
    ) -> list[SearchHit]:
        candidate_limit = max(50, top_k * 5)
        lexical = (
            self.storage.lexical_search(repository_id, query, candidate_limit)
            if self.enable_lexical
            else []
        )
        vector = []
        if self.enable_vector:
            if query_vector is None:
                raise ValueError("Missing embedding for a non-empty query")
            vector = self._vector_search(repository_id, query_vector, candidate_limit)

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
        if self.enable_graph:
            seed_ids = [chunk.id for chunk in lexical[:10]]
            seed_ids.extend(chunk.id for chunk in vector[:10])
            graph = self.storage.graph_neighbors(
                repository_id,
                list(dict.fromkeys(seed_ids)),
                limit=candidate_limit,
            )
        for rank, chunk in enumerate(graph, start=1):
            chunks[chunk.id] = chunk
            graph_ranks[chunk.id] = rank
            scores[chunk.id] += self.graph_weight / (self.rrf_k + rank)

        ranked = sorted(scores, key=scores.__getitem__, reverse=True)[:top_k]
        return [
            SearchHit(
                chunk=chunks[chunk_id],
                score=scores[chunk_id],
                lexical_rank=lexical_ranks.get(chunk_id),
                vector_rank=vector_ranks.get(chunk_id),
                graph_rank=graph_ranks.get(chunk_id),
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
) -> dict[str, HybridRetriever | MultiQueryRetriever]:
    shared = {
        "storage": storage,
        "embedder": embedder,
        "vector_index": vector_index,
    }
    hybrid = HybridRetriever(**shared, enable_graph=False)
    hybrid_graph = HybridRetriever(**shared)
    retrievers: dict[str, HybridRetriever | MultiQueryRetriever] = {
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

