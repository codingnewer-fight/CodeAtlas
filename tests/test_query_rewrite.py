from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from codeatlas.models import CodeChunk, SearchHit
from codeatlas.query_rewrite import LLMQueryRewriter, MultiQueryRetriever, QueryPlan
from codeatlas.settings import Settings


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        state_dir=tmp_path,
        vector_backend="exact",
        embedding_provider="hashing",
        embedding_model="hashing",
        embedding_base_url="",
        embedding_api_key="",
        chat_provider="ollama",
        chat_model="qwen2.5:7b-instruct",
        chat_base_url="http://localhost:11434/v1",
        chat_api_key="ollama",
        query_rewrite_enabled=True,
        query_rewrite_max_queries=3,
    )


def _response(content: str) -> httpx.Response:
    url = "http://localhost:11434/v1/chat/completions"
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": content}}]},
        request=httpx.Request("POST", url),
    )


def _hit(chunk_id: str, path: str, rank: int) -> SearchHit:
    return SearchHit(
        chunk=CodeChunk(
            id=chunk_id,
            relative_path=path,
            language="python",
            symbol=chunk_id,
            kind="function",
            start_line=rank,
            end_line=rank + 1,
            content=f"def {chunk_id}(): pass",
            content_hash=chunk_id,
        ),
        score=1.0 / rank,
        lexical_rank=rank,
        vector_rank=rank,
    )


def test_llm_query_rewriter_parses_deduplicates_and_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[dict[str, object]] = []

    def fake_post(url: str, **kwargs: object) -> httpx.Response:
        requests.append({"url": url, **kwargs})
        return _response(
            "```json\n"
            '{"queries":["How is login handled?",'
            '"login controller authentication flow",'
            '"authentication failure retry handling"]}\n'
            "```"
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    rewriter = LLMQueryRewriter(_settings(tmp_path))

    first = rewriter.rewrite("How is login handled?")
    second = rewriter.rewrite("How is login handled?")

    assert first == second
    assert first.queries == (
        "How is login handled?",
        "login controller authentication flow",
        "authentication failure retry handling",
    )
    assert first.rewritten is True
    assert len(requests) == 1
    assert requests[0]["json"]["max_tokens"] == 256
    assert requests[0]["timeout"] == 60.0
    assert rewriter.statistics == {
        "cached_questions": 1,
        "rewritten_questions": 1,
        "fallback_questions": 0,
        "generated_queries": 2,
    }
    assert rewriter.plans == (first,)


def test_llm_query_rewriter_falls_back_to_original_on_invalid_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: _response("not json"))
    plan = LLMQueryRewriter(_settings(tmp_path)).rewrite("Where is retry configured?")

    assert plan.queries == ("Where is retry configured?",)
    assert plan.rewritten is False
    assert "JSON object" in (plan.error or "")


class _StaticRewriter:
    def rewrite(self, query: str) -> QueryPlan:
        return QueryPlan(query, (query, "authentication flow", "retry failure handling"))


class _BatchRetriever:
    def __init__(self) -> None:
        self.queries: tuple[str, ...] = ()
        self.top_k = 0

    def search_many(
        self, repository: Path, queries: tuple[str, ...], *, top_k: int
    ) -> list[list[SearchHit]]:
        del repository
        self.queries = queries
        self.top_k = top_k
        return [
            [_hit("a", "a.py", 1), _hit("b", "b.py", 2)],
            [_hit("b", "b.py", 1), _hit("c", "c.py", 2)],
            [_hit("d", "d.py", 1)],
        ]

    def search(self, repository: Path, query: str, *, top_k: int) -> list[SearchHit]:
        raise AssertionError("batch-capable retrievers should use search_many")


def test_multi_query_retriever_batches_and_fuses_duplicate_evidence() -> None:
    base = _BatchRetriever()
    retriever = MultiQueryRetriever(base, _StaticRewriter(), candidate_multiplier=2)

    result = retriever.search_with_plan(Path("repo"), "How does login work?", top_k=3)

    assert base.queries == (
        "How does login work?",
        "authentication flow",
        "retry failure handling",
    )
    assert base.top_k == 6
    assert [hit.chunk.id for hit in result.hits] == ["b", "a", "d"]
    assert result.hits[0].score > result.hits[1].score
    assert result.plan.rewritten is True
