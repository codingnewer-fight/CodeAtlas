from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from codeatlas.answer_audit import (
    prepare_answer_review,
    summarize_answer_audit,
    trace_answer_audit,
)
from codeatlas.answering import AnswerResult, RepositoryAnswerer
from codeatlas.evaluation import EvaluationCase
from codeatlas.models import CodeChunk, SearchHit


class FixedRetriever:
    def __init__(self, hits):
        self.hits = hits

    def search(self, repository, query, *, top_k):
        return self.hits[:top_k]


def _hit(path: str, line: int) -> SearchHit:
    return SearchHit(
        chunk=CodeChunk(
            id=path,
            relative_path=path,
            language="python",
            symbol="get_session",
            kind="function",
            start_line=line,
            end_line=line + 2,
            content="return session",
            content_hash=path,
        ),
        score=1.0,
    )


def test_answer_audit_separates_retrieval_context_and_review(tmp_path: Path, monkeypatch) -> None:
    caller, callee = _hit("caller.py", 5), _hit("session.py", 20)
    base, improved = FixedRetriever([caller]), FixedRetriever([caller, callee])
    settings = SimpleNamespace(
        chat_provider="ollama",
        embedding_provider="ollama",
        embedding_model="bge-m3",
        vector_backend="usearch",
        retrieval_max_chunks_per_file=2,
        chat_model="review-model",
        chat_temperature=0.0,
        chat_max_tokens=128,
        answer_prompt_style="baseline",
    )
    answerer = RepositoryAnswerer(base, settings)
    monkeypatch.setattr(answerer, "context_hits", lambda hits: hits[:1])
    monkeypatch.setattr(
        answerer,
        "answer_from_hits",
        lambda _question, hits: AnswerResult(
            answer=f"An unsupported inference [[{hits[0].chunk.citation}]]",
            hits=tuple(hits),
            grounded=True,
        ),
    )
    trace = trace_answer_audit(
        answerer,
        tmp_path,
        [
            EvaluationCase(
                "Trace a session call",
                case_id="q1",
                commit="head",
                relevant_locations=(("caller.py", 5), ("session.py", 20)),
            )
        ],
        ("base", base),
        ("expanded", improved),
        top_k=2,
        repository_commit="head",
    )
    first, second = trace["cases"]
    assert first["missing_from_retrieval"] == ["line:session.py:20"]
    assert second["missing_from_retrieval"] == []
    assert second["dropped_before_generation"] == ["line:session.py:20"]
    assert second["evidence_coverage"] == "partial"
    review = prepare_answer_review(trace)
    assert summarize_answer_audit(trace, review)["reviewed_pairs"] == 0
    for record in review:
        record.update(verdict="unsupported", notes="The cited excerpt does not support the claim.")
    summary = summarize_answer_audit(trace, review)
    assert summary["reviewed_pairs"] == 1
    assert summary["contexts_changed"] == 0
    assert summary["variants"]["expanded"]["citation_valid"] == 1
    assert summary["variants"]["expanded"]["verdicts"]["unsupported"] == 1
    second["answer"] = "a different answer"
    with pytest.raises(ValueError, match="Invalid or duplicate trace"):
        summarize_answer_audit(trace, review)


def test_focused_answer_audit_shares_retrieval_and_limits_scope(tmp_path, monkeypatch) -> None:
    target = replace(_hit("caller.py", 5), scoped_call_rank=1)
    distractor = _hit("wrong_caller.py", 20)
    calls = []

    class CountingRetriever(FixedRetriever):
        def search(self, repository, query, *, top_k):
            calls.append(query)
            return super().search(repository, query, top_k=top_k)

    retriever = CountingRetriever([distractor, target])
    settings = SimpleNamespace(
        chat_provider="ollama",
        embedding_provider="ollama",
        embedding_model="bge-m3",
        vector_backend="usearch",
        retrieval_max_chunks_per_file=2,
        chat_model="review-model",
        chat_temperature=0.0,
        chat_max_tokens=128,
        answer_prompt_style="baseline",
    )
    base = RepositoryAnswerer(retriever, settings)
    focused = RepositoryAnswerer(
        retriever, SimpleNamespace(**vars(settings), focus_call_sites=True)
    )

    def fake_answer(self, question, hits):
        context = self.select_context(question, hits)
        return self._guard_answer(f"See [[{context[0].chunk.citation}]].", context)

    monkeypatch.setattr(RepositoryAnswerer, "answer_from_hits", fake_answer)
    question = "Where does Runner call get_session?"
    multi_hop = "Where does Runner call get_session and how does the service implement it?"
    assert focused.select_context(multi_hop, [distractor, target]) == [distractor, target]
    assert focused.select_context(question, [distractor]) == [distractor]
    trace = trace_answer_audit(
        base,
        tmp_path,
        [
            EvaluationCase(
                question,
                case_id="q",
                commit="head",
                relevant_locations=(("caller.py", 5),),
            )
        ],
        ("control", retriever),
        ("focused", retriever),
        top_k=10,
        repository_commit="head",
        candidate_answerer=focused,
    )
    first, second = trace["cases"]
    assert calls == [question]
    assert first["retrieved_citations"] == second["retrieved_citations"]
    assert [item["citation"] for item in second["context"]] == [target.chunk.citation]
    prompt = focused._messages(question, [target], ())[1]["content"]
    assert "Indexed symbol: get_session" in prompt
    assert "wrong_caller.py" not in prompt
