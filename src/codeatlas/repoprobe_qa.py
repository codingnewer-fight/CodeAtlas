from __future__ import annotations

import json
import re
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from codeatlas.answering import ChatProviderError, RepositoryAnswerer
from codeatlas.grounding import CitationAudit, audit_citations
from codeatlas.models import SearchHit
from codeatlas.progress import index_progress_reporter
from codeatlas.repoprobe import (
    DEFAULT_REPOPROBE_URL,
    RepoProbeCatalog,
    RepoProbeQuestion,
    catalog_revision,
    prepare_pinned_repository,
    prepare_repoprobe_catalog,
)
from codeatlas.retrieval import build_ablation_retrievers
from codeatlas.runtime import build_runtime
from codeatlas.settings import DEFAULT_ANSWER_CONTEXT_MAX_CHARS, Settings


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
    context_citations: tuple[str, ...] | None = None
    answer: str | None = None
    generated_answer: str | None = None
    format_repairable: bool = False
    answer_latency_ms: float | None = None
    citation_audit: CitationAudit | None = None
    answer_attempts: int = 0
    answer_error: str | None = None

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
    answer_failures: int
    resumed_questions: int
    paths: dict[str, str]
    format_repairable_answers: int = 0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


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


def _load_jsonl(output: Path) -> list[QuestionTrace]:
    if not output.is_file():
        return []
    traces: list[QuestionTrace] = []
    for line_number, line in enumerate(
        output.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
            evidence = tuple(EvidenceTrace(**item) for item in payload["evidence"])
            audit_payload = payload.get("citation_audit")
            audit = (
                CitationAudit(
                    cited=tuple(audit_payload.get("cited", ())),
                    valid=tuple(audit_payload.get("valid", ())),
                    invalid=tuple(audit_payload.get("invalid", ())),
                    precision=float(audit_payload.get("precision", 0.0)),
                )
                if isinstance(audit_payload, dict)
                else None
            )
            traces.append(
                QuestionTrace(
                    question_id=str(payload["question_id"]),
                    discussion_id=str(payload["discussion_id"]),
                    taxonomy=str(payload["taxonomy"]),
                    difficulty=str(payload["difficulty"]),
                    question=str(payload["question"]),
                    reference_answer=str(payload["reference_answer"]),
                    checklist=str(payload["checklist"]),
                    retrieval_latency_ms=float(payload["retrieval_latency_ms"]),
                    distinct_files=int(payload["distinct_files"]),
                    evidence=evidence,
                    context_citations=(
                        tuple(payload["context_citations"])
                        if isinstance(payload.get("context_citations"), list)
                        else None
                    ),
                    answer=(str(payload["answer"]) if payload.get("answer") else None),
                    generated_answer=(
                        str(payload["generated_answer"])
                        if payload.get("generated_answer") is not None
                        else None
                    ),
                    format_repairable=bool(payload.get("format_repairable", False)),
                    answer_latency_ms=(
                        float(payload["answer_latency_ms"])
                        if payload.get("answer_latency_ms") is not None
                        else None
                    ),
                    citation_audit=audit,
                    answer_attempts=int(payload.get("answer_attempts", 0)),
                    answer_error=(
                        str(payload["answer_error"])
                        if payload.get("answer_error")
                        else None
                    ),
                )
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Invalid RepoProbe trace checkpoint at {output}:{line_number}: {error}"
            ) from error
    return traces


def _question_trace(
    question: RepoProbeQuestion,
    hits: list[SearchHit],
    *,
    retrieval_latency_ms: float,
    preview_characters: int,
    answer: str | None,
    generated_answer: str | None,
    format_repairable: bool,
    answer_latency_ms: float | None,
    answer_attempts: int = 0,
    answer_error: str | None = None,
    context_hits: list[SearchHit] | None = None,
) -> QuestionTrace:
    if context_hits is None:
        context_hits = RepositoryAnswerer.context_hits(hits)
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
        context_citations=tuple(hit.chunk.citation for hit in context_hits),
        answer=answer,
        generated_answer=generated_answer,
        format_repairable=format_repairable,
        answer_latency_ms=answer_latency_ms,
        citation_audit=(
            audit_citations(answer, context_hits) if answer is not None else None
        ),
        answer_attempts=answer_attempts,
        answer_error=answer_error,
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
    resume_answers: bool = True,
    answer_attempts: int = 2,
    retrieval_variant: str | None = None,
    run_tag: str | None = None,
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
    if answer_attempts < 1:
        raise ValueError("Answer attempts must be at least 1")
    if run_tag is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", run_tag):
        raise ValueError("Run tag must use lowercase letters, digits, hyphens or underscores")

    repository_path = prepare_pinned_repository(repository, workspace)
    snapshot_name = repository.snapshot_commit[:12]
    state_dir = workspace / "state" / repository.storage_name / snapshot_name
    result_dir = workspace / "results" / repository.storage_name / snapshot_name
    runtime = build_runtime(replace(Settings.from_env(), state_dir=state_dir))
    retriever = runtime.retriever
    if retrieval_variant is not None:
        variants = build_ablation_retrievers(
            runtime.storage,
            runtime.embedder,
            vector_index=runtime.vector_index,
            max_chunks_per_file=runtime.settings.retrieval_max_chunks_per_file,
        )
        if retrieval_variant not in variants:
            raise ValueError(
                f"Unknown retrieval variant {retrieval_variant!r}; "
                f"choose from {', '.join(variants)}"
            )
        retriever = variants[retrieval_variant]
    if generate_answers and (
        not runtime.settings.chat_model or not runtime.settings.chat_api_key
    ):
        raise ValueError(
            "Configure CODEATLAS_CHAT_MODEL and CODEATLAS_CHAT_API_KEY before using "
            "trace-repoprobe --answer"
        )
    notify("Ensuring the pinned repository index is current")
    runtime.indexer.index(
        repository_path,
        progress=index_progress_reporter(notify),
    )

    mode = "answers" if generate_answers else "traces"
    variant_suffix = "".join(f"-{part}" for part in (retrieval_variant, run_tag) if part)
    traces_path = result_dir / f"repoprobe-question-{mode}{variant_suffix}.jsonl"
    summary_path = result_dir / f"repoprobe-question-{mode}{variant_suffix}-summary.json"
    if generate_answers and resume_answers and summary_path.is_file():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        previous_config = previous.get("configuration", {})
        previous_config.setdefault("focus_call_sites", False)
        previous_config.setdefault("direct_call_sites", False)
        previous_config.setdefault("answer_context_max_chars", DEFAULT_ANSWER_CONTEXT_MAX_CHARS)
        required_config = {
            "embedding_identity": runtime.embedder.identity,
            "vector_backend": runtime.settings.vector_backend,
            "chat_model": runtime.settings.chat_model,
            "chat_timeout_seconds": runtime.settings.chat_timeout_seconds,
            "chat_max_tokens": runtime.settings.chat_max_tokens,
            "chat_temperature": runtime.settings.chat_temperature,
            "answer_prompt_style": runtime.settings.answer_prompt_style,
            "answer_context_max_chars": runtime.settings.answer_context_max_chars,
            "focus_call_sites": runtime.settings.focus_call_sites,
            "direct_call_sites": runtime.settings.direct_call_sites,
            "answer_attempts": answer_attempts,
            "top_k": top_k,
            "retrieval_variant": retrieval_variant or "default",
            "run_tag": run_tag or "default",
        }
        if any(previous_config.get(key) != value for key, value in required_config.items()):
            raise ValueError(
                "Existing answer checkpoint uses different settings; run with --restart"
            )
    existing = _load_jsonl(traces_path) if generate_answers and resume_answers else []
    resumable = {
        trace.question_id: trace
        for trace in existing
        if trace.answer is not None
        and trace.answer_error is None
        and trace.context_citations is not None
    }
    resumed_questions = 0
    traces: list[QuestionTrace] = []
    for index, question in enumerate(questions, start=1):
        if (
            question.question_id in resumable
            and resumable[question.question_id].question == question.question
        ):
            notify(
                f"Resuming RepoProbe answer {index}/{len(questions)}: "
                f"{question.question_id}"
            )
            traces.append(resumable[question.question_id])
            resumed_questions += 1
            continue
        notify(f"Tracing RepoProbe question {index}/{len(questions)}: {question.question_id}")
        started = time.perf_counter()
        hits = retriever.search(repository_path, question.question, top_k=top_k)
        retrieval_latency_ms = (time.perf_counter() - started) * 1000
        answer: str | None = None
        generated_answer: str | None = None
        format_repairable = False
        answer_latency_ms: float | None = None
        attempts_used = 0
        answer_error: str | None = None
        if generate_answers:
            answer_started = time.perf_counter()
            for attempt in range(1, answer_attempts + 1):
                attempts_used = attempt
                try:
                    result = runtime.answerer.answer_from_hits(
                        question.question, hits
                    )
                    answer = result.answer
                    generated_answer = result.generated_answer
                    format_repairable = result.format_repairable
                    answer_error = None
                    break
                except ChatProviderError as error:
                    answer_error = str(error)
                    notify(
                        f"Answer attempt {attempt}/{answer_attempts} failed for "
                        f"{question.question_id}: {error}"
                    )
            answer_latency_ms = (time.perf_counter() - answer_started) * 1000
        traces.append(
            _question_trace(
                question,
                hits,
                retrieval_latency_ms=retrieval_latency_ms,
                preview_characters=preview_characters,
                answer=answer,
                generated_answer=generated_answer,
                format_repairable=format_repairable,
                answer_latency_ms=answer_latency_ms,
                answer_attempts=attempts_used,
                answer_error=answer_error,
                context_hits=(
                    runtime.answerer.select_context(question.question, hits)
                    if generate_answers else None
                ),
            )
        )
        _write_jsonl(traces, traces_path)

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
            "chat_timeout_seconds": (
                runtime.settings.chat_timeout_seconds if generate_answers else 0
            ),
            "chat_max_tokens": (
                runtime.settings.chat_max_tokens if generate_answers else 0
            ),
            "chat_temperature": (
                runtime.settings.chat_temperature if generate_answers else 0
            ),
            "answer_prompt_style": (
                runtime.settings.answer_prompt_style if generate_answers else ""
            ),
            "answer_context_max_chars": (
                runtime.settings.answer_context_max_chars if generate_answers else 0
            ),
            "focus_call_sites": generate_answers and runtime.settings.focus_call_sites,
            "direct_call_sites": generate_answers and runtime.settings.direct_call_sites,
            "answer_attempts": answer_attempts if generate_answers else 0,
            "repoprobe_catalog_commit": catalog_revision(catalog_path),
            "top_k": top_k,
            "mode": mode,
            "retrieval_variant": retrieval_variant or "default",
            "run_tag": run_tag or "default",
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
        answer_failures=sum(bool(trace.answer_error) for trace in traces),
        resumed_questions=resumed_questions,
        paths={
            "repository": str(repository_path),
            "state": str(state_dir),
            "traces": str(traces_path),
            "summary": str(summary_path),
        },
        format_repairable_answers=sum(trace.format_repairable for trace in traces),
    )
    _write_json(summary.to_dict(), summary_path)
    notify(f"Wrote RepoProbe question {mode} to {traces_path}")
    return summary
