from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from codeatlas.answering import ChatProviderError, RepositoryAnswerer
from codeatlas.evaluation import EvaluationCase, _labels_for_hit
from codeatlas.models import SearchHit
from codeatlas.query_rewrite import Retriever


def _digest(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _coverage(case: EvaluationCase, hits: Sequence[SearchHit]) -> list[str]:
    return sorted({label for hit in hits for label in _labels_for_hit(hit, case)})


def trace_answer_audit(
    answerer: RepositoryAnswerer,
    repository: Path,
    cases: Sequence[EvaluationCase],
    baseline: tuple[str, Retriever],
    candidate: tuple[str, Retriever],
    *,
    top_k: int,
    repository_commit: str,
    progress: Callable[[str], None] | None = None,
    candidate_answerer: RepositoryAnswerer | None = None,
) -> dict[str, object]:
    if not cases or not all(case.case_id and case.relevant_locations for case in cases):
        raise ValueError("Answer audit requires named cases with source-line labels")
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Duplicate answer audit case ID")
    if any(case.commit != repository_commit for case in cases):
        raise ValueError("All cases must name the checked-out repository commit")
    if baseline[0] == candidate[0]:
        raise ValueError("Choose two different retrieval variants")
    settings = answerer.settings
    rows = []
    for index, case in enumerate(cases):
        pair = (baseline, candidate) if index % 2 == 0 else (candidate, baseline)
        shared_hits = None
        for name, retriever in pair:
            active_answerer = (
                candidate_answerer
                if (name == candidate[0] and candidate_answerer is not None)
                else answerer
            )
            if progress:
                progress(f"{index + 1}/{len(cases)} {case.case_id} / {name}")
            started = perf_counter()
            if shared_hits is None:
                hits = retriever.search(repository, case.query, top_k=top_k)
                retrieval_ms = (perf_counter() - started) * 1000
                if baseline[1] is candidate[1]:
                    shared_hits = (hits, retrieval_ms)
            else:
                hits, retrieval_ms = shared_hits
            context_hits = active_answerer.select_context(case.query, hits)
            context = [
                {"citation": hit.chunk.citation, "content_sha256": _digest(hit.chunk.content)}
                for hit in context_hits
            ]
            context_labels = _coverage(case, context_hits)
            retrieved_labels = _coverage(case, hits)
            started = perf_counter()
            try:
                answer = active_answerer.answer_from_hits(case.query, hits)
                answer_error = None
            except ChatProviderError as error:
                answer = None
                answer_error = str(error)
            generation_ms = (perf_counter() - started) * 1000
            row = {
                "case_id": case.case_id,
                "variant": name,
                "question": case.query,
                "expected_labels": sorted(case.labels),
                "retrieved_citations": [hit.chunk.citation for hit in hits],
                "retrieved_labels": retrieved_labels,
                "context": context,
                "context_labels": context_labels,
                "missing_from_retrieval": sorted(case.labels - set(retrieved_labels)),
                "dropped_before_generation": sorted(set(retrieved_labels) - set(context_labels)),
                "evidence_coverage": (
                    "complete"
                    if len(context_labels) == len(case.labels)
                    else "partial"
                    if context_labels
                    else "none"
                ),
                "retrieval_latency_ms": retrieval_ms,
                "answer_latency_ms": generation_ms,
                "citation_valid": bool(answer and answer.grounded),
                "refusal_reason": answer.refusal_reason if answer else None,
                "answer": answer.answer if answer else None,
                "generated_answer": answer.generated_answer if answer else None,
                "citation_audit": (
                    asdict(answer.citation_audit) if answer and answer.citation_audit else None
                ),
                "answer_error": answer_error,
                "answer_method": answer.method if answer else None,
            }
            row["review_id"] = _review_id(row, repository_commit)
            rows.append(row)
    return {
        "repository_commit": repository_commit,
        "variants": [baseline[0], candidate[0]],
        "configuration": {
            "embedding_provider": settings.embedding_provider,
            "embedding_model": settings.embedding_model,
            "vector_backend": settings.vector_backend,
            "max_chunks_per_file": settings.retrieval_max_chunks_per_file,
            "chat_provider": settings.chat_provider,
            "chat_model": settings.chat_model,
            "chat_temperature": settings.chat_temperature,
            "chat_max_tokens": settings.chat_max_tokens,
            "answer_prompt_style": settings.answer_prompt_style,
            "top_k": top_k,
            "focus_call_sites": {
                baseline[0]: getattr(settings, "focus_call_sites", False),
                candidate[0]: getattr(
                    (candidate_answerer or answerer).settings, "focus_call_sites", False
                ),
            },
            "direct_call_sites": {
                baseline[0]: getattr(settings, "direct_call_sites", False),
                candidate[0]: getattr(
                    (candidate_answerer or answerer).settings, "direct_call_sites", False
                ),
            },
            "shared_retrieval": baseline[1] is candidate[1],
        },
        "cases": rows,
    }


_VERDICTS = (
    "supported",
    "partial",
    "unsupported",
    "appropriate_abstention",
    "unhelpful_abstention",
)


def _review_id(row: dict[str, object], repository_commit: str) -> str:
    return _digest(
        {
            key: row[key]
            for key in (
                "case_id",
                "variant",
                "question",
                "expected_labels",
                "context",
                "answer",
            )
        }
        | {"repository_commit": repository_commit}
    )


def _trace_rows(trace: dict) -> list[dict]:
    rows = trace["cases"]
    variants = trace["variants"]
    commit = trace["repository_commit"]
    if len(variants) != 2 or len(set(variants)) != 2:
        raise ValueError("The trace must contain exactly two distinct variants")
    pairs: dict[str, dict[str, dict]] = {}
    for row in rows:
        by_variant = pairs.setdefault(row["case_id"], {})
        name = row["variant"]
        if name in by_variant or row["review_id"] != _review_id(row, commit):
            raise ValueError(f"Invalid or duplicate trace row for {row['case_id']} / {name}")
        by_variant[name] = row
    if not pairs:
        raise ValueError("The trace has no answer cases")
    for case_id, by_variant in pairs.items():
        if set(by_variant) != set(variants):
            raise ValueError(f"Missing or unexpected variant for {case_id}")
        first, second = (by_variant[name] for name in variants)
        if (
            first["question"] != second["question"]
            or first["expected_labels"] != second["expected_labels"]
        ):
            raise ValueError(f"The variants use different questions or labels for {case_id}")
    return rows


def prepare_answer_review(trace: dict) -> list[dict[str, object]]:
    return [
        {
            "review_id": row["review_id"],
            "case_id": row["case_id"],
            "variant": row["variant"],
            "verdict": "pending",
            "notes": "",
        }
        for row in _trace_rows(trace)
        if not row["answer_error"]
    ]


def summarize_answer_audit(trace: dict, review: list[dict]) -> dict[str, object]:
    rows = _trace_rows(trace)
    reviewable = {row["review_id"]: row for row in rows if not row["answer_error"]}
    reviews = {}
    for record in review:
        review_id = record["review_id"]
        expected = reviewable.get(review_id)
        if expected is None or review_id in reviews:
            raise ValueError(f"Stale or duplicate review ID: {review_id}")
        if (record["case_id"], record["variant"]) != (expected["case_id"], expected["variant"]):
            raise ValueError(f"Review identity disagrees with trace: {review_id}")
        verdict = record["verdict"]
        if verdict not in (*_VERDICTS, "pending"):
            raise ValueError(f"Unknown review verdict: {verdict}")
        notes = record.get("notes", "")
        if verdict != "pending" and (not isinstance(notes, str) or not notes.strip()):
            raise ValueError(f"Reviewed answers need a nonempty notes field: {review_id}")
        reviews[review_id] = record

    aggregate = {}
    pairs: dict[str, dict] = {}
    for name in trace["variants"]:
        counts: Counter[str] = Counter()
        coverage: Counter[str] = Counter()
        verdict_by_evidence: dict[str, Counter[str]] = {}
        selected = [row for row in rows if row["variant"] == name]
        for row in selected:
            reviewed = reviews.get(row["review_id"])
            verdict = (
                "answer_error"
                if row["answer_error"]
                else reviewed["verdict"]
                if reviewed
                else "pending"
            )
            counts[verdict] += 1
            evidence = row["evidence_coverage"]
            coverage[evidence] += 1
            verdict_by_evidence.setdefault(evidence, Counter())[verdict] += 1
            pairs.setdefault(row["case_id"], {})[name] = {
                "evidence_coverage": evidence,
                "context_labels": row["context_labels"],
                "context": row["context"],
                "citation_valid": row["citation_valid"],
                "verdict": verdict,
                "notes": reviewed.get("notes", "") if reviewed else "",
            }
        aggregate[name] = {
            "questions": len(selected),
            "citation_valid": sum(row["citation_valid"] for row in selected),
            "reviewed": sum(counts[key] for key in _VERDICTS),
            "verdicts": dict(counts),
            "context_coverage": dict(coverage),
            "verdict_by_evidence": {
                label: dict(counter) for label, counter in verdict_by_evidence.items()
            },
            "labels_dropped_before_generation": sum(
                len(row["dropped_before_generation"]) for row in selected
            ),
        }
    baseline, candidate = trace["variants"]
    details = []
    for case_id, pair in pairs.items():
        first, second = pair[baseline], pair[candidate]
        details.append(
            {
                "case_id": case_id,
                "context_changed": first["context"] != second["context"],
                "baseline": first,
                "candidate": second,
            }
        )
    reviewed_pairs = [
        item
        for item in details
        if (item["baseline"]["verdict"] in _VERDICTS and item["candidate"]["verdict"] in _VERDICTS)
    ]
    return {
        "variants": aggregate,
        "reviewed_pairs": len(reviewed_pairs),
        "contexts_changed": sum(item["context_changed"] for item in details),
        "new_supported_answers": sum(
            item["candidate"]["verdict"] == "supported"
            and item["baseline"]["verdict"] != "supported"
            for item in reviewed_pairs
        ),
        "lost_supported_answers": sum(
            item["baseline"]["verdict"] == "supported"
            and item["candidate"]["verdict"] != "supported"
            for item in reviewed_pairs
        ),
        "cases": details,
    }
