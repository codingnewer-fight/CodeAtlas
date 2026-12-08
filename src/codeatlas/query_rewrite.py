from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

from codeatlas.models import SearchHit
from codeatlas.settings import Settings

QUERY_REWRITE_SYSTEM_PROMPT = """You rewrite questions for code-repository retrieval.
Return only a JSON object with a `queries` array. Produce complementary, concise search
queries that cover likely identifiers, implementation details, control flow, configuration
and failure handling. Do not answer the question and do not invent repository-specific file
names or symbols that were not present in the question. Each query must be understandable
without conversation history."""


class Retriever(Protocol):
    def search(
        self, repository: Path, query: str, *, top_k: int = 10
    ) -> list[SearchHit]: ...


class QueryRewriter(Protocol):
    def rewrite(self, query: str) -> QueryPlan: ...


@dataclass(slots=True, frozen=True)
class QueryPlan:
    original_query: str
    queries: tuple[str, ...]
    error: str | None = None

    @property
    def rewritten(self) -> bool:
        return len(self.queries) > 1 and self.error is None


@dataclass(slots=True, frozen=True)
class MultiQuerySearchResult:
    plan: QueryPlan
    hits: tuple[SearchHit, ...]


class LLMQueryRewriter:
    def __init__(
        self,
        settings: Settings,
        *,
        max_queries: int | None = None,
    ) -> None:
        self.settings = settings
        self.max_queries = (
            settings.query_rewrite_max_queries
            if max_queries is None
            else max_queries
        )
        if self.max_queries < 2:
            raise ValueError("Query rewriting needs at least two total queries")
        if settings.query_rewrite_timeout_seconds <= 0:
            raise ValueError("Query rewrite timeout must be positive")
        if settings.query_rewrite_max_tokens < 1:
            raise ValueError("Query rewrite max tokens must be positive")
        self._cache: dict[str, QueryPlan] = {}

    def rewrite(self, query: str) -> QueryPlan:
        original = query.strip()
        if not original:
            return QueryPlan(original_query="", queries=())
        cached = self._cache.get(original)
        if cached is not None:
            return cached
        try:
            self._validate_provider()
            response = httpx.post(
                self.settings.resolved_chat_completions_url,
                headers={"Authorization": f"Bearer {self.settings.chat_api_key}"},
                json={
                    "model": self.settings.chat_model,
                    "temperature": 0,
                    "max_tokens": self.settings.query_rewrite_max_tokens,
                    "messages": [
                        {"role": "system", "content": QUERY_REWRITE_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"Question:\n{original}\n\n"
                                f"Return at most {self.max_queries - 1} rewritten queries."
                            ),
                        },
                    ],
                },
                timeout=self.settings.query_rewrite_timeout_seconds,
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            generated = self._parse_queries(str(content))
            plan = QueryPlan(
                original_query=original,
                queries=self._deduplicate(original, generated),
            )
        except (httpx.HTTPError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            plan = QueryPlan(
                original_query=original,
                queries=(original,),
                error=f"{type(error).__name__}: {error}",
            )
        self._cache[original] = plan
        return plan

    @property
    def statistics(self) -> dict[str, int]:
        plans = tuple(self._cache.values())
        return {
            "cached_questions": len(plans),
            "rewritten_questions": sum(plan.rewritten for plan in plans),
            "fallback_questions": sum(plan.error is not None for plan in plans),
            "generated_queries": sum(max(0, len(plan.queries) - 1) for plan in plans),
        }

    @property
    def plans(self) -> tuple[QueryPlan, ...]:
        return tuple(self._cache.values())

    def _validate_provider(self) -> None:
        if self.settings.chat_provider not in {"openai", "ollama"}:
            raise ValueError(f"Unsupported chat provider: {self.settings.chat_provider}")
        if not self.settings.chat_model or not self.settings.chat_api_key:
            raise ValueError(
                "Query rewriting requires CODEATLAS_CHAT_MODEL and "
                "CODEATLAS_CHAT_API_KEY, or CODEATLAS_CHAT_PROVIDER=ollama"
            )

    def _parse_queries(self, content: str) -> list[str]:
        text = content.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(lines[1:-1]).strip()
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end < start:
            raise ValueError("Query rewriter did not return a JSON object")
        payload = json.loads(text[start : end + 1])
        queries = payload.get("queries") if isinstance(payload, dict) else None
        if not isinstance(queries, list):
            raise ValueError("Query rewriter JSON needs a queries array")
        parsed = [
            item.strip() for item in queries if isinstance(item, str) and item.strip()
        ]
        if not parsed:
            raise ValueError("Query rewriter returned no usable queries")
        return parsed

    def _deduplicate(self, original: str, generated: Sequence[str]) -> tuple[str, ...]:
        queries = [original]
        seen = {original.casefold()}
        for query in generated:
            normalized = " ".join(query.split())[:500]
            key = normalized.casefold()
            if not normalized or key in seen:
                continue
            seen.add(key)
            queries.append(normalized)
            if len(queries) >= self.max_queries:
                break
        return tuple(queries)


class MultiQueryRetriever:
    def __init__(
        self,
        retriever: Retriever,
        rewriter: QueryRewriter,
        *,
        rrf_k: int = 60,
        candidate_multiplier: int = 2,
        max_candidates_per_query: int = 50,
    ) -> None:
        if rrf_k < 1:
            raise ValueError("Query-fusion RRF K must be positive")
        if candidate_multiplier < 1:
            raise ValueError("Query candidate multiplier must be positive")
        if max_candidates_per_query < 1:
            raise ValueError("Maximum candidates per query must be positive")
        self.retriever = retriever
        self.rewriter = rewriter
        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier
        self.max_candidates_per_query = max_candidates_per_query

    def search(self, repository: Path, query: str, *, top_k: int = 10) -> list[SearchHit]:
        return list(self.search_with_plan(repository, query, top_k=top_k).hits)

    def search_with_plan(
        self,
        repository: Path,
        query: str,
        *,
        top_k: int = 10,
    ) -> MultiQuerySearchResult:
        if top_k < 1:
            raise ValueError("Top-K must be positive")
        plan = self.rewriter.rewrite(query)
        if not plan.queries:
            return MultiQuerySearchResult(plan=plan, hits=())
        candidate_k = min(
            self.max_candidates_per_query,
            max(top_k, top_k * self.candidate_multiplier),
        )
        search_many = getattr(self.retriever, "search_many", None)
        if callable(search_many):
            result_sets = search_many(
                repository,
                plan.queries,
                top_k=candidate_k,
            )
        else:
            result_sets = [
                self.retriever.search(repository, item, top_k=candidate_k)
                for item in plan.queries
            ]
        if len(result_sets) != len(plan.queries):
            raise ValueError("Retriever returned an unexpected number of query result sets")
        hits = self._fuse(result_sets, top_k=top_k)
        return MultiQuerySearchResult(plan=plan, hits=tuple(hits))

    def _fuse(
        self,
        result_sets: Sequence[Sequence[SearchHit]],
        *,
        top_k: int,
    ) -> list[SearchHit]:
        scores: dict[str, float] = defaultdict(float)
        representatives: dict[str, SearchHit] = {}
        lexical_ranks: dict[str, list[int]] = defaultdict(list)
        vector_ranks: dict[str, list[int]] = defaultdict(list)
        graph_ranks: dict[str, list[int]] = defaultdict(list)
        for hits in result_sets:
            for rank, hit in enumerate(hits, start=1):
                chunk_id = hit.chunk.id
                scores[chunk_id] += 1.0 / (self.rrf_k + rank)
                representatives.setdefault(chunk_id, hit)
                if hit.lexical_rank is not None:
                    lexical_ranks[chunk_id].append(hit.lexical_rank)
                if hit.vector_rank is not None:
                    vector_ranks[chunk_id].append(hit.vector_rank)
                if hit.graph_rank is not None:
                    graph_ranks[chunk_id].append(hit.graph_rank)
        ranked = sorted(
            scores,
            key=lambda chunk_id: (
                -scores[chunk_id],
                representatives[chunk_id].chunk.relative_path,
                representatives[chunk_id].chunk.start_line,
                chunk_id,
            ),
        )[:top_k]
        return [
            SearchHit(
                chunk=representatives[chunk_id].chunk,
                score=scores[chunk_id],
                lexical_rank=min(lexical_ranks[chunk_id], default=None),
                vector_rank=min(vector_ranks[chunk_id], default=None),
                graph_rank=min(graph_ranks[chunk_id], default=None),
            )
            for chunk_id in ranked
        ]
