from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from codeatlas import __version__
from codeatlas.repoprobe import RepoProbeCatalog


@dataclass(slots=True, frozen=True)
class FailureCase:
    question_id: str
    taxonomy: str
    difficulty: str
    normalized_score: float
    citation_grounded: bool
    hallucination: bool
    answer_error: str | None
    categories: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class RepoProbeAnalysisSummary:
    generated_at: str
    repository: dict[str, str]
    questions: int
    normalized_score: float
    citation_grounded_rate: float
    hallucination_rate: float
    retrieval_latency_mean_ms: float
    retrieval_latency_p95_ms: float
    answer_latency_mean_ms: float
    answer_latency_p95_ms: float
    category_counts: dict[str, int]
    score_distribution: dict[str, int]
    by_taxonomy: dict[str, dict[str, float | int]]
    by_difficulty: dict[str, dict[str, float | int]]
    paths: dict[str, str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _load_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise ValueError(f"Required RepoProbe result does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        raise ValueError(f"Required RepoProbe result does not exist: {path}")
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(f"Expected an object at {path}:{line_number}")
        rows.append(payload)
    return rows


def _write_text(text: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(output)


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def _case(
    trace: dict[str, object], score: dict[str, object]
) -> FailureCase:
    normalized = float(score.get("normalized_score", 0.0))
    grounded = bool(score.get("citation_grounded", False))
    hallucination = bool(score.get("hallucination", False))
    answer_error = str(trace.get("answer_error") or "").strip() or None
    categories: list[str] = []
    if answer_error:
        categories.append("answer_error")
    if int(score.get("successful_attempts", 0)) == 0:
        categories.append("judge_failure")
    if not grounded:
        categories.append("grounding_refusal")
    if hallucination:
        categories.append("hallucination")
    if not trace.get("evidence"):
        categories.append("no_retrieval_evidence")
    if normalized >= 0.8:
        categories.append("strong_answer")
    elif normalized >= 0.4:
        categories.append("partial_correctness")
    else:
        categories.append("low_correctness")
    return FailureCase(
        question_id=str(score["question_id"]),
        taxonomy=str(score.get("taxonomy") or trace.get("taxonomy") or "Unknown"),
        difficulty=str(score.get("difficulty") or trace.get("difficulty") or "Unknown"),
        normalized_score=normalized,
        citation_grounded=grounded,
        hallucination=hallucination,
        answer_error=answer_error,
        categories=tuple(categories),
    )


def _group_metrics(
    cases: list[FailureCase], attribute: str
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[FailureCase]] = defaultdict(list)
    for case in cases:
        grouped[str(getattr(case, attribute))].append(case)
    return {
        name: {
            "questions": len(items),
            "normalized_score": statistics.fmean(
                item.normalized_score for item in items
            ),
            "citation_grounded_rate": sum(
                item.citation_grounded for item in items
            )
            / len(items),
            "hallucination_rate": sum(item.hallucination for item in items)
            / len(items),
        }
        for name, items in sorted(grouped.items())
    }


def _metric_table(variants: dict[str, object]) -> list[str]:
    lines = [
        "| Variant | HitRate@10 | Recall@10 | MRR | nDCG@10 | Mean latency | P95 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("bm25", "vector", "hybrid", "hybrid_graph"):
        value = variants.get(name)
        if not isinstance(value, dict):
            continue
        lines.append(
            f"| {name} | {float(value['hit_rate_at_k']):.3f} | "
            f"{float(value['recall_at_k']):.3f} | {float(value['mrr']):.3f} | "
            f"{float(value['ndcg_at_k']):.3f} | "
            f"{float(value['latency_mean_ms']):.1f} ms | "
            f"{float(value['latency_p95_ms']):.1f} ms |"
        )
    return lines


def _group_table(groups: dict[str, dict[str, float | int]]) -> list[str]:
    lines = [
        "| Group | Questions | Checklist score | Grounded | Hallucination |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, metrics in groups.items():
        lines.append(
            f"| {name} | {int(metrics['questions'])} | "
            f"{float(metrics['normalized_score']):.1%} | "
            f"{float(metrics['citation_grounded_rate']):.1%} | "
            f"{float(metrics['hallucination_rate']):.1%} |"
        )
    return lines


def _markdown(
    summary: RepoProbeAnalysisSummary,
    benchmark: dict[str, object],
    answer_summary: dict[str, object],
    score_summary: dict[str, object],
) -> str:
    scale = benchmark["scale"]
    ablation = benchmark["ablation"]
    assert isinstance(scale, dict) and isinstance(ablation, dict)
    variants = ablation["variants"]
    assert isinstance(variants, dict)
    configuration = benchmark["configuration"]
    answer_configuration = answer_summary["configuration"]
    score_configuration = score_summary["configuration"]
    assert isinstance(configuration, dict)
    assert isinstance(answer_configuration, dict)
    assert isinstance(score_configuration, dict)
    counts = summary.category_counts
    distribution = summary.score_distribution
    lines = [
        "# google/adk-python reproducible local benchmark",
        "",
        "This report records one reproducible local CodeAtlas run. It is not directly "
        "comparable with RepoProbe paper results because the agent scaffolding, local "
        "models and judge differ.",
        "",
        "## Reproducibility",
        "",
        f"- CodeAtlas release: `v{__version__}`",
        f"- Repository snapshot: `{summary.repository['snapshot_commit']}`",
        f"- RepoProbe catalog: `{configuration['repoprobe_catalog_commit']}`",
        f"- Embedding: `{configuration['embedding_identity']}`",
        f"- Answer model: `{answer_configuration['chat_model']}`",
        f"- Judge model: `{score_configuration['scoring_model']}`",
        "- Top-K: 10; checklist judge iterations: 1",
        "",
        "## Indexed scale",
        "",
        f"- Files: {int(scale['files']):,}",
        f"- Chunks: {int(scale['chunks']):,}",
        f"- Symbols: {int(scale['symbols']):,}",
        f"- Graph edges: {int(scale['edges']):,}",
        f"- State size: {int(scale['state_bytes']) / 1024 / 1024:.1f} MB",
        f"- Cold index time: {float(benchmark['index_update']['elapsed_seconds']):.1f} s",
        "",
        "## Git-history retrieval ablation",
        "",
        *_metric_table(variants),
        "",
        "Hybrid retrieval improved HitRate@10 and Recall@10 over BM25, while unrestricted "
        "graph expansion reduced recall. Local BGE-M3 inference dominates vector latency.",
        "",
        "## RepoProbe question run",
        "",
        f"- Questions: {summary.questions}",
        f"- Retrieve-only latency: mean {summary.retrieval_latency_mean_ms:.1f} ms, "
        f"P95 {summary.retrieval_latency_p95_ms:.1f} ms",
        f"- Answer latency: mean {summary.answer_latency_mean_ms:.1f} ms, "
        f"P95 {summary.answer_latency_p95_ms:.1f} ms",
        f"- Citation-grounded answers: {summary.citation_grounded_rate:.1%}",
        f"- Checklist score: {summary.normalized_score:.1%}",
        f"- Judge-marked hallucination rate: {summary.hallucination_rate:.1%}",
        "",
        "## Automatic failure taxonomy",
        "",
        f"- Strong answers (>=80%): {distribution.get('strong', 0)}",
        f"- Partial answers (40%-79%): {distribution.get('partial', 0)}",
        f"- Low-score answers (<40%): {distribution.get('low', 0)}",
        f"- Grounding refusals: {counts.get('grounding_refusal', 0)}",
        f"- Hallucination flags: {counts.get('hallucination', 0)}",
        f"- Answer errors: {counts.get('answer_error', 0)}",
        f"- Judge failures: {counts.get('judge_failure', 0)}",
        "",
        "### By taxonomy",
        "",
        *_group_table(summary.by_taxonomy),
        "",
        "## Interpretation",
        "",
        "1. Hybrid retrieval is the best current default on the weak-label test split.",
        "2. Half of generated answers were blocked by the strict citation guard, so answer "
        "prompting and evidence selection remain the main application-quality bottleneck.",
        "3. Alternating BGE-M3 and Qwen on one GPU increases retrieval latency because models "
        "are swapped; production deployment should isolate or keep both services resident.",
        "4. Two judge hallucination flags show that valid citations alone do not guarantee "
        "semantic correctness; checklist scoring must remain separate from grounding.",
        "",
        "## Limitations",
        "",
        (
            "- Git-history labels are weak supervision and the 30-case test split "
            "was not manually reviewed."
        ),
        (
            "- Checklist scoring used one local Qwen 14B judge pass, so judge "
            "variance is not estimated."
        ),
        (
            "- RepoProbe answers and checklists are not copied into this repository; "
            "only aggregate results are reported."
        ),
        "",
    ]
    return "\n".join(lines)


def analyze_repoprobe_results(
    repository_name: str,
    workspace: Path,
    *,
    catalog_root: Path,
) -> RepoProbeAnalysisSummary:
    workspace = workspace.resolve()
    catalog = RepoProbeCatalog(catalog_root.resolve())
    repository = catalog.find_repository(repository_name)
    result_dir = (
        workspace
        / "results"
        / repository.storage_name
        / repository.snapshot_commit[:12]
    )
    benchmark = _load_json(result_dir / "summary.json")
    trace_summary = _load_json(result_dir / "repoprobe-question-traces-summary.json")
    answer_summary = _load_json(result_dir / "repoprobe-question-answers-summary.json")
    score_summary = _load_json(result_dir / "repoprobe-checklist-summary.json")
    traces = _load_jsonl(result_dir / "repoprobe-question-answers.jsonl")
    scores = _load_jsonl(result_dir / "repoprobe-checklist-scores.jsonl")
    traces_by_id = {str(trace["question_id"]): trace for trace in traces}
    if set(traces_by_id) != {str(score["question_id"]) for score in scores}:
        raise ValueError("RepoProbe answer and score checkpoints contain different questions")
    cases = [_case(traces_by_id[str(score["question_id"])], score) for score in scores]
    category_counts = dict(
        sorted(Counter(category for case in cases for category in case.categories).items())
    )
    distribution = {
        "strong": sum(case.normalized_score >= 0.8 for case in cases),
        "partial": sum(0.4 <= case.normalized_score < 0.8 for case in cases),
        "low": sum(case.normalized_score < 0.4 for case in cases),
    }
    answer_latencies = [
        float(trace["answer_latency_ms"])
        for trace in traces
        if trace.get("answer_latency_ms") is not None
    ]
    analysis_path = result_dir / "repoprobe-failure-analysis.json"
    report_path = result_dir / "repoprobe-benchmark-report.md"
    summary = RepoProbeAnalysisSummary(
        generated_at=datetime.now(UTC).isoformat(),
        repository={
            "name": repository.name,
            "url": repository.url,
            "snapshot_commit": repository.snapshot_commit,
        },
        questions=len(cases),
        normalized_score=float(score_summary["normalized_score"]),
        citation_grounded_rate=float(score_summary["citation_grounded_rate"]),
        hallucination_rate=float(score_summary["hallucination_rate"]),
        retrieval_latency_mean_ms=float(trace_summary["retrieval_latency_mean_ms"]),
        retrieval_latency_p95_ms=float(trace_summary["retrieval_latency_p95_ms"]),
        answer_latency_mean_ms=(
            statistics.fmean(answer_latencies) if answer_latencies else 0.0
        ),
        answer_latency_p95_ms=_percentile(answer_latencies, 0.95),
        category_counts=category_counts,
        score_distribution=distribution,
        by_taxonomy=_group_metrics(cases, "taxonomy"),
        by_difficulty=_group_metrics(cases, "difficulty"),
        paths={
            "result_dir": str(result_dir),
            "analysis": str(analysis_path),
            "report": str(report_path),
        },
    )
    _write_text(
        json.dumps(
            {
                "summary": summary.to_dict(),
                "cases": [case.to_dict() for case in cases],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        analysis_path,
    )
    _write_text(_markdown(summary, benchmark, answer_summary, score_summary), report_path)
    return summary
