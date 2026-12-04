from __future__ import annotations

import json
import re
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from codeatlas.models import SearchHit
from codeatlas.repoprobe import (
    DEFAULT_REPOPROBE_URL,
    RepoProbeCatalog,
    RepoProbeQuestion,
    catalog_revision,
    prepare_pinned_repository,
    prepare_repoprobe_catalog,
)
from codeatlas.runtime import build_runtime
from codeatlas.settings import Settings

CITATION_PATTERN = re.compile(r"\[\[([^\[\]\r\n]+)\]\]")


@dataclass(slots=True, frozen=True)
class EvidenceTrace:
    rank: int
    score: float
    lexical_rank: int | None
    vector_rank: int | None
    graph_rank: int | None
    citation: str
    path: str
    symbol: str
    preview: str


@dataclass(slots=True, frozen=True)
class CitationAudit:
    cited: tuple[str, ...]
    valid: tuple[str, ...]
    invalid: tuple[str, ...]
    precision: float


@dataclass(slots=True, frozen=True)
class QuestionTrace:
    question_id: str
    discussion_id: str
    taxonomy: str
    difficulty: str
    question: str
    reference_answer: str
    checklist: str
    retrieval_latency_ms: float
    distinct_files: int
    evidence: tuple[EvidenceTrace, ...]
    answer: str | None = None
    answer_latency_ms: float | None = None
    citation_audit: CitationAudit | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class QuestionTraceSummary:
    generated_at: str
    repository: dict[str, str]
    configuration: dict[str, object]
    questions: int
    retrieval_latency_mean_ms: float
    retrieval_latency_p50_ms: float
    retrieval_latency_p95_ms: float
    mean_distinct_files: float
    evidence_hits: int
    lexical_hits: int
    vector_hits: int
    graph_hits: int
    answered_questions: int
    answers_with_citations: int
    answers_with_invalid_citations: int
    paths: dict[str, str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def audit_citations(answer: str, hits: list[SearchHit]) -> CitationAudit:
    cited = tuple(dict.fromkeys(CITATION_PATTERN.findall(answer)))
    allowed = {hit.chunk.citation for hit in hits}
    valid = tuple(item for item in cited if item in allowed)
    invalid = tuple(item for item in cited if item not in allowed)
    return CitationAudit(
        cited=cited,
        valid=valid,
        invalid=invalid,
        precision=len(valid) / len(cited) if cited else 0.0,
    )


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * percentile)))
    return ordered[index]


def _evidence(hits: list[SearchHit], *, preview_characters: int) -> tuple[EvidenceTrace, ...]:
    return tuple(
        EvidenceTrace(
            rank=rank,
            score=hit.score,
            lexical_rank=hit.lexical_rank,
            vector_rank=hit.vector_rank,
            graph_rank=hit.graph_rank,
            citation=hit.chunk.citation,
            path=hit.chunk.relative_path,
            symbol=hit.chunk.symbol,
            preview=hit.chunk.content[:preview_characters],
        )
        for rank, hit in enumerate(hits, start=1)
    )


def _write_json(payload: dict[str, object], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)


def _write_jsonl(traces: list[QuestionTrace], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.tmp")
    temporary.write_text(
        "".join(
            json.dumps(trace.to_dict(), ensure_ascii=False) + "\n" for trace in traces
        ),
        encoding="utf-8",
    )
    temporary.replace(output)


def _question_trace(
    question: RepoProbeQuestion,
    hits: list[SearchHit],
    *,
    retrieval_latency_ms: float,
    preview_characters: int,
    answer: str | None,
    answer_latency_ms: float | None,
) -> QuestionTrace:
    return QuestionTrace(
        question_id=question.question_id,
        discussion_id=question.discussion_id,
        taxonomy=question.taxonomy,
        difficulty=question.difficulty,
        question=question.question,
        reference_answer=question.answer,
        checklist=question.checklist,
        retrieval_latency_ms=retrieval_latency_ms,
        distinct_files=len({hit.chunk.relative_path for hit in hits}),
        evidence=_evidence(hits, preview_characters=preview_characters),
        answer=answer,
        answer_latency_ms=answer_latency_ms,
        citation_audit=audit_citations(answer, hits) if answer is not None else None,
    )


def run_repoprobe_question_traces(
    repository_name: str,
    workspace: Path,
    *,
    catalog_root: Path | None = None,
    catalog_url: str = DEFAULT_REPOPROBE_URL,
    top_k: int = 10,
    max_questions: int | None = None,
    preview_characters: int = 800,
    generate_answers: bool = False,
    progress: Callable[[str], None] | None = None,
) -> QuestionTraceSummary:
    workspace = workspace.resolve()
    notify = progress or (lambda message: None)
    catalog_path = (
        catalog_root.resolve()
        if catalog_root is not None
        else prepare_repoprobe_catalog(workspace, source_url=catalog_url)
    )
    catalog = RepoProbeCatalog(catalog_path)
    repository = catalog.find_repository(repository_name)
    questions = catalog.load_questions(repository)
    if max_questions is not None:
        questions = questions[:max_questions]
    if not questions:
        raise ValueError("No RepoProbe questions selected")

    repository_path = prepare_pinned_repository(repository, workspace)
    snapshot_name = repository.snapshot_commit[:12]
    state_dir = workspace / "state" / repository.storage_name / snapshot_name
    result_dir = workspace / "results" / repository.storage_name / snapshot_name
    runtime = build_runtime(replace(Settings.from_env(), state_dir=state_dir))
    if generate_answers and (
        not runtime.settings.chat_model or not runtime.settings.chat_api_key
    ):
        raise ValueError(
            "Configure CODEATLAS_CHAT_MODEL and CODEATLAS_CHAT_API_KEY before using "
            "trace-repoprobe --answer"
        )
    notify("Ensuring the pinned repository index is current")
    runtime.indexer.index(repository_path)

    traces: list[QuestionTrace] = []
    for index, question in enumerate(questions, start=1):
        notify(f"Tracing RepoProbe question {index}/{len(questions)}: {question.question_id}")
        started = time.perf_counter()
        hits = runtime.retriever.search(repository_path, question.question, top_k=top_k)
        retrieval_latency_ms = (time.perf_counter() - started) * 1000
        answer: str | None = None
        answer_latency_ms: float | None = None
        if generate_answers:
            answer_started = time.perf_counter()
            answer = runtime.answerer.answer_from_hits(question.question, hits).answer
            answer_latency_ms = (time.perf_counter() - answer_started) * 1000
        traces.append(
            _question_trace(
                question,
                hits,
                retrieval_latency_ms=retrieval_latency_ms,
                preview_characters=preview_characters,
                answer=answer,
                answer_latency_ms=answer_latency_ms,
            )
        )

    mode = "answers" if generate_answers else "traces"
    traces_path = result_dir / f"repoprobe-question-{mode}.jsonl"
    summary_path = result_dir / f"repoprobe-question-{mode}-summary.json"
    _write_jsonl(traces, traces_path)
    latencies = [trace.retrieval_latency_ms for trace in traces]
    evidence = [item for trace in traces for item in trace.evidence]
    answered = [trace for trace in traces if trace.answer is not None]
    summary = QuestionTraceSummary(
        generated_at=datetime.now(UTC).isoformat(),
        repository={
            "name": repository.name,
            "url": repository.url,
            "snapshot_commit": repository.snapshot_commit,
        },
        configuration={
            "embedding_identity": runtime.embedder.identity,
            "vector_backend": runtime.settings.vector_backend,
            "chat_model": runtime.settings.chat_model if generate_answers else "",
            "repoprobe_catalog_commit": catalog_revision(catalog_path),
            "top_k": top_k,
            "mode": mode,
        },
        questions=len(traces),
        retrieval_latency_mean_ms=statistics.fmean(latencies),
        retrieval_latency_p50_ms=_percentile(latencies, 0.50),
        retrieval_latency_p95_ms=_percentile(latencies, 0.95),
        mean_distinct_files=statistics.fmean(trace.distinct_files for trace in traces),
        evidence_hits=len(evidence),
        lexical_hits=sum(item.lexical_rank is not None for item in evidence),
        vector_hits=sum(item.vector_rank is not None for item in evidence),
        graph_hits=sum(item.graph_rank is not None for item in evidence),
        answered_questions=len(answered),
        answers_with_citations=sum(
            bool(trace.citation_audit and trace.citation_audit.valid) for trace in answered
        ),
        answers_with_invalid_citations=sum(
            bool(trace.citation_audit and trace.citation_audit.invalid)
            for trace in answered
        ),
        paths={
            "repository": str(repository_path),
            "state": str(state_dir),
            "traces": str(traces_path),
            "summary": str(summary_path),
        },
    )
    _write_json(summary.to_dict(), summary_path)
    notify(f"Wrote RepoProbe question {mode} to {traces_path}")
    return summary
