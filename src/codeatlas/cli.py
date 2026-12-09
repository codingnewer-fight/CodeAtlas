from __future__ import annotations

import json
import subprocess
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Annotated

import typer

from codeatlas.adaptive_retrieval import AdaptiveRetriever
from codeatlas.answer_audit import (
    prepare_answer_review,
    summarize_answer_audit,
    trace_answer_audit,
)
from codeatlas.answer_comparison import compare_answer_runs, compare_answer_traces
from codeatlas.answering import RepositoryAnswerer
from codeatlas.candidate_diagnostics import diagnose_candidates
from codeatlas.evaluation import (
    benchmark_ablation,
    benchmark_paired,
    compare_retrievers,
    evaluate,
    load_cases,
)
from codeatlas.exact_navigation import ExactNavigationRetriever
from codeatlas.git_history import generate_git_history_cases, write_git_history_dataset
from codeatlas.progress import index_progress_reporter
from codeatlas.query_rewrite import MultiQueryRetriever
from codeatlas.repoprobe import DEFAULT_REPOPROBE_URL
from codeatlas.repoprobe_agent import run_repoprobe_agent
from codeatlas.repoprobe_analysis import analyze_repoprobe_results
from codeatlas.repoprobe_benchmark import run_repoprobe_benchmark
from codeatlas.repoprobe_qa import run_repoprobe_question_traces
from codeatlas.repoprobe_scoring import run_repoprobe_checklist_scoring
from codeatlas.retrieval import HybridRetriever, build_ablation_retrievers
from codeatlas.review_dataset import finalize_review, prepare_review
from codeatlas.runtime import build_runtime

app = typer.Typer(no_args_is_help=True, help="CodeAtlas repository retrieval and Q&A")


def _emit_json(payload: dict[str, object], output: Path | None) -> None:
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
        typer.echo(f"Wrote report to {output}")
    else:
        typer.echo(rendered)


@app.command()
def index(repository: Annotated[Path, typer.Argument(exists=True, file_okay=False)]) -> None:
    """Create or incrementally update an index."""
    stats = build_runtime().indexer.index(
        repository,
        progress=index_progress_reporter(
            lambda message: typer.echo(f"[CodeAtlas] {message}", err=True)
        ),
    )
    typer.echo(json.dumps(asdict(stats), ensure_ascii=False, indent=2))


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Natural-language or code query")],
    repository: Annotated[Path, typer.Option("--repo", exists=True, file_okay=False)],
    top_k: Annotated[int, typer.Option(min=1, max=50)] = 10,
) -> None:
    """Search with hybrid retrieval and optional LLM multi-query expansion."""
    hits = build_runtime().query_retriever.search(repository, query, top_k=top_k)
    payload = [
        {
            "rank": rank,
            "score": round(hit.score, 6),
            "lexical_rank": hit.lexical_rank,
            "vector_rank": hit.vector_rank,
            "graph_rank": hit.graph_rank,
            "citation": hit.chunk.citation,
            "symbol": hit.chunk.symbol,
            "preview": hit.chunk.content[:500],
        }
        for rank, hit in enumerate(hits, start=1)
    ]
    typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))


@app.command("profile-search")
def profile_search(
    query: Annotated[str, typer.Argument()],
    repository: Annotated[Path, typer.Option("--repo", exists=True, file_okay=False)],
    variant: Annotated[str, typer.Option("--variant")] = "hybrid_diverse",
    top_k: Annotated[int, typer.Option(min=1, max=50)] = 10,
    output: Annotated[Path | None, typer.Option("--output")] = None,
) -> None:
    """Report retrieval stage timings and the selected adaptive route."""
    runtime = build_runtime()
    retrievers = build_ablation_retrievers(
        runtime.storage,
        runtime.embedder,
        vector_index=runtime.vector_index,
        max_chunks_per_file=runtime.settings.retrieval_max_chunks_per_file,
    )
    if variant not in retrievers:
        raise typer.BadParameter(
            f"Unknown variant {variant!r}; choose from {', '.join(retrievers)}"
        )
    retriever = retrievers[variant]
    if isinstance(retriever, (AdaptiveRetriever, ExactNavigationRetriever)):
        route, hits, timings = retriever.search_with_profile(repository, query, top_k=top_k)
    elif isinstance(retriever, HybridRetriever):
        route = variant
        hits, timings = retriever.search_with_profile(repository, query, top_k=top_k)
    else:
        raise typer.BadParameter("Profiling multi-query retrieval is not supported")
    _emit_json(
        {
            "variant": variant,
            "route": route,
            "query": query,
            "timings_ms": timings,
            "note": "Embedding and lexical search overlap; stage times must not be summed.",
            "citations": [hit.chunk.citation for hit in hits],
        },
        output,
    )


@app.command("rewrite-query")
def rewrite_query(
    query: Annotated[str, typer.Argument(help="Repository question to decompose")],
) -> None:
    """Preview the cached, fail-safe LLM query plan used by multi-query retrieval."""
    runtime = build_runtime()
    if runtime.query_rewriter is None:
        raise typer.BadParameter(
            "Set CODEATLAS_QUERY_REWRITE_ENABLED=true before rewriting queries"
        )
    _emit_json(asdict(runtime.query_rewriter.rewrite(query)), None)


@app.command()
def ask(
    question: Annotated[str, typer.Argument()],
    repository: Annotated[Path, typer.Option("--repo", exists=True, file_okay=False)],
    top_k: Annotated[int, typer.Option(min=1, max=20)] = 8,
) -> None:
    """Answer a repository question with citation-grounded context."""
    result = build_runtime().answerer.ask(repository, question, top_k=top_k)
    typer.echo(result.answer)
    typer.echo(
        f"\nGrounding: {'verified' if result.grounded else 'refused'}"
        + (f" ({result.refusal_reason})" if result.refusal_reason else "")
    )
    typer.echo("\nRetrieved evidence:")
    for hit in result.hits:
        typer.echo(f"- {hit.chunk.citation} ({hit.chunk.symbol})")


@app.command("evaluate")
def evaluate_command(
    dataset: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    repository: Annotated[Path, typer.Option("--repo", exists=True, file_okay=False)],
    top_k: Annotated[int, typer.Option(min=1, max=50)] = 10,
    details: Annotated[bool, typer.Option("--details/--no-details")] = False,
    split: Annotated[str | None, typer.Option("--split")] = None,
    output: Annotated[Path | None, typer.Option("--output")] = None,
) -> None:
    """Evaluate Hit Rate, Recall, MRR, nDCG and retrieval latency."""
    result = evaluate(
        build_runtime().retriever,
        repository,
        dataset,
        top_k=top_k,
        split=split,
    )
    _emit_json(result.to_dict(include_cases=details), output)


@app.command("benchmark-ann")
def benchmark_ann(
    dataset: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    repository: Annotated[Path, typer.Option("--repo", exists=True, file_okay=False)],
    top_k: Annotated[int, typer.Option(min=1, max=50)] = 10,
    details: Annotated[bool, typer.Option("--details/--no-details")] = False,
    split: Annotated[str | None, typer.Option("--split")] = None,
    output: Annotated[Path | None, typer.Option("--output")] = None,
) -> None:
    """Compare persisted ANN retrieval against exact cosine search."""
    runtime = build_runtime()
    repository_id = runtime.storage.repository_id(str(repository.resolve()))
    if runtime.vector_index is None or not runtime.vector_index.exists(repository_id):
        raise typer.BadParameter("No persisted ANN index found; run `codeatlas index` first")
    exact = HybridRetriever(runtime.storage, runtime.embedder, vector_index=None)
    comparison = compare_retrievers(
        exact,
        runtime.retriever,
        repository,
        dataset,
        top_k=top_k,
        split=split,
    )
    _emit_json(comparison.to_dict(include_cases=details), output)


@app.command("generate-git-dataset")
def generate_git_dataset(
    repository: Annotated[Path, typer.Option("--repo", exists=True, file_okay=False)],
    output: Annotated[Path, typer.Option("--output", dir_okay=False)],
    revision: Annotated[str, typer.Option("--revision")] = "HEAD",
    max_commits: Annotated[int, typer.Option(min=1)] = 1000,
    max_cases: Annotated[int, typer.Option(min=1)] = 200,
    min_files: Annotated[int, typer.Option(min=1)] = 1,
    max_files: Annotated[int, typer.Option(min=1)] = 10,
    min_query_units: Annotated[int, typer.Option(min=1)] = 3,
    max_query_characters: Annotated[int, typer.Option(min=20)] = 1000,
    since: Annotated[str | None, typer.Option("--since")] = None,
    until: Annotated[str | None, typer.Option("--until")] = None,
    existing_only: Annotated[bool, typer.Option("--existing-only/--include-deleted")] = True,
    exclude_path_leaks: Annotated[
        bool, typer.Option("--exclude-path-leaks/--allow-path-leaks")
    ] = True,
    train_ratio: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.8,
    validation_ratio: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.1,
) -> None:
    """Build query-to-file labels from non-merge Git commits."""
    cases, stats = generate_git_history_cases(
        repository,
        revision=revision,
        max_commits=max_commits,
        max_cases=max_cases,
        min_files=min_files,
        max_files=max_files,
        min_query_units=min_query_units,
        max_query_characters=max_query_characters,
        since=since,
        until=until,
        existing_only=existing_only,
        exclude_path_leaks=exclude_path_leaks,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
    )
    write_git_history_dataset(cases, output)
    _emit_json(stats.to_dict(), None)
    typer.echo(f"Wrote {len(cases)} cases to {output}")


@app.command("benchmark-ablation")
def benchmark_ablation_command(
    dataset: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    repository: Annotated[Path, typer.Option("--repo", exists=True, file_okay=False)],
    top_k: Annotated[int, typer.Option(min=1, max=50)] = 10,
    split: Annotated[str | None, typer.Option("--split")] = None,
    details: Annotated[bool, typer.Option("--details/--no-details")] = False,
    query_rewrite: Annotated[bool, typer.Option("--query-rewrite/--no-query-rewrite")] = False,
    diversity: Annotated[bool, typer.Option("--diversity/--no-diversity")] = False,
    output: Annotated[Path | None, typer.Option("--output")] = None,
) -> None:
    """Compare retrieval components, optionally including multi-query variants."""
    runtime = build_runtime()
    if query_rewrite and runtime.query_rewriter is None:
        raise typer.BadParameter(
            "Set CODEATLAS_QUERY_REWRITE_ENABLED=true for multi-query ablation"
        )
    retrievers = build_ablation_retrievers(
        runtime.storage,
        runtime.embedder,
        vector_index=runtime.vector_index,
        query_rewriter=(runtime.query_rewriter if query_rewrite else None),
        query_rrf_k=runtime.settings.query_rewrite_rrf_k,
        query_candidate_multiplier=runtime.settings.query_rewrite_candidate_multiplier,
        max_chunks_per_file=(runtime.settings.retrieval_max_chunks_per_file if diversity else None),
    )
    result = benchmark_ablation(
        retrievers,
        repository,
        dataset,
        top_k=top_k,
        split=split,
    )
    payload = result.to_dict(include_cases=details)
    if query_rewrite and runtime.query_rewriter is not None:
        payload["query_rewrite"] = {
            "statistics": runtime.query_rewriter.statistics,
            "plans": [asdict(plan) for plan in runtime.query_rewriter.plans],
        }
    _emit_json(payload, output)


@app.command("benchmark-paired")
def benchmark_paired_command(
    dataset: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    repository: Annotated[Path, typer.Option("--repo", exists=True, file_okay=False)],
    baseline: Annotated[str, typer.Option("--baseline")] = "hybrid",
    candidate: Annotated[str, typer.Option("--candidate")] = "hybrid_diverse",
    top_k: Annotated[int, typer.Option(min=1, max=50)] = 10,
    split: Annotated[str | None, typer.Option("--split")] = None,
    repeats: Annotated[int, typer.Option(min=1, max=10)] = 2,
    warmup: Annotated[bool, typer.Option("--warmup/--no-warmup")] = True,
    details: Annotated[bool, typer.Option("--details/--no-details")] = True,
    output: Annotated[Path | None, typer.Option("--output")] = None,
) -> None:
    """Interleave two retrievers on each query and explain per-query changes."""
    runtime = build_runtime()
    retrievers = build_ablation_retrievers(
        runtime.storage,
        runtime.embedder,
        vector_index=runtime.vector_index,
        max_chunks_per_file=runtime.settings.retrieval_max_chunks_per_file,
    )
    if baseline == candidate:
        raise typer.BadParameter("Baseline and candidate must be different")
    for name in (baseline, candidate):
        if name not in retrievers:
            raise typer.BadParameter(
                f"Unknown retriever {name!r}; choose from {', '.join(retrievers)}"
            )
    result = benchmark_paired(
        retrievers[baseline],
        retrievers[candidate],
        repository,
        dataset,
        baseline_name=baseline,
        candidate_name=candidate,
        top_k=top_k,
        split=split,
        repeats=repeats,
        warmup=warmup,
    )
    payload = result.to_dict(include_cases=details)
    for name, case_side in ((baseline, "baseline"), (candidate, "candidate")):
        counts = Counter(
            row.route for case in result.cases if (row := getattr(case, case_side)).route
        )
        if counts:
            payload.setdefault("route_counts", {})[name] = dict(counts)
    _emit_json(payload, output)


@app.command("diagnose-candidates")
def diagnose_candidates_command(
    dataset: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    repository: Annotated[Path, typer.Option("--repo", exists=True, file_okay=False)],
    variant: Annotated[str, typer.Option("--variant")] = "hybrid_diverse",
    split: Annotated[str | None, typer.Option("--split")] = None,
    category: Annotated[str | None, typer.Option("--category")] = None,
    top_k: Annotated[int, typer.Option(min=1, max=50)] = 10,
    output: Annotated[Path | None, typer.Option("--output")] = None,
) -> None:
    """Track the first matching rank per labeled location through retrieval."""
    runtime = build_runtime()
    retrievers = build_ablation_retrievers(
        runtime.storage,
        runtime.embedder,
        vector_index=runtime.vector_index,
        max_chunks_per_file=runtime.settings.retrieval_max_chunks_per_file,
    )
    retriever = retrievers.get(variant)
    if not isinstance(retriever, HybridRetriever):
        raise typer.BadParameter("Choose a single-pass retriever such as hybrid_diverse")
    payload = diagnose_candidates(
        retriever, repository, dataset, top_k=top_k, split=split, category=category
    )
    _emit_json({"variant": variant, "split": split, "category": category, **payload}, output)


@app.command("prepare-review")
def prepare_review_command(
    dataset: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option("--output")],
    split: Annotated[str | None, typer.Option("--split")] = None,
) -> None:
    """Export weak labels as pending cases for explicit human review."""
    _emit_json(prepare_review(dataset, output, split=split), None)


@app.command("finalize-review")
def finalize_review_command(
    review: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option("--output")],
) -> None:
    """Create an evaluation JSONL from accepted, explicitly labeled cases."""
    _emit_json(finalize_review(review, output), None)


@app.command("benchmark-query-rewrite")
def benchmark_query_rewrite(
    dataset: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    repository: Annotated[Path, typer.Option("--repo", exists=True, file_okay=False)],
    top_k: Annotated[int, typer.Option(min=1, max=50)] = 10,
    split: Annotated[str | None, typer.Option("--split")] = None,
    details: Annotated[bool, typer.Option("--details/--no-details")] = True,
    output: Annotated[Path | None, typer.Option("--output")] = None,
) -> None:
    """Measure hybrid retrieval against LLM rewrite + multi-query RRF."""
    runtime = build_runtime()
    if runtime.query_rewriter is None:
        raise typer.BadParameter(
            "Set CODEATLAS_QUERY_REWRITE_ENABLED=true before running this benchmark"
        )
    hybrid = HybridRetriever(
        runtime.storage,
        runtime.embedder,
        vector_index=runtime.vector_index,
        enable_graph=False,
    )
    multi_query = MultiQueryRetriever(
        hybrid,
        runtime.query_rewriter,
        rrf_k=runtime.settings.query_rewrite_rrf_k,
        candidate_multiplier=runtime.settings.query_rewrite_candidate_multiplier,
    )
    result = benchmark_ablation(
        {"hybrid": hybrid, "hybrid_multi_query": multi_query},
        repository,
        dataset,
        top_k=top_k,
        baseline="hybrid",
        split=split,
    )
    payload = result.to_dict(include_cases=details)
    payload["query_rewrite"] = {
        "configuration": {
            "model": runtime.settings.chat_model,
            "max_queries": runtime.settings.query_rewrite_max_queries,
            "rrf_k": runtime.settings.query_rewrite_rrf_k,
            "candidate_multiplier": (runtime.settings.query_rewrite_candidate_multiplier),
        },
        "statistics": runtime.query_rewriter.statistics,
        "plans": [asdict(plan) for plan in runtime.query_rewriter.plans],
    }
    _emit_json(payload, output)


@app.command("benchmark-repoprobe")
def benchmark_repoprobe_command(
    repository: Annotated[
        str, typer.Argument(help="RepoProbe repository name, for example adk-python")
    ],
    workspace: Annotated[Path, typer.Option("--workspace", file_okay=False)],
    catalog: Annotated[
        Path | None,
        typer.Option("--catalog", exists=True, file_okay=False),
    ] = None,
    catalog_url: Annotated[str, typer.Option("--catalog-url")] = DEFAULT_REPOPROBE_URL,
    max_commits: Annotated[int, typer.Option(min=1)] = 2000,
    max_cases: Annotated[int, typer.Option(min=1)] = 300,
    max_files: Annotated[int, typer.Option(min=1)] = 10,
    top_k: Annotated[int, typer.Option(min=1, max=50)] = 10,
    split: Annotated[str, typer.Option("--split")] = "test",
    details: Annotated[bool, typer.Option("--details/--no-details")] = True,
) -> None:
    """Fetch a pinned RepoProbe repository and run a retrieval benchmark."""
    result = run_repoprobe_benchmark(
        repository,
        workspace,
        catalog_root=catalog,
        catalog_url=catalog_url,
        max_commits=max_commits,
        max_cases=max_cases,
        max_files=max_files,
        top_k=top_k,
        split=split,
        include_details=details,
        progress=lambda message: typer.echo(f"[CodeAtlas] {message}"),
    )
    _emit_json(
        {
            "repository": result.repository,
            "configuration": result.configuration,
            "cold_start": result.cold_start,
            "scale": asdict(result.scale),
            "git_dataset": result.git_dataset,
            "repoprobe_questions": asdict(result.repoprobe_questions),
            "paths": result.paths,
        },
        None,
    )


@app.command("trace-repoprobe")
def trace_repoprobe_command(
    repository: Annotated[
        str, typer.Argument(help="RepoProbe repository name, for example adk-python")
    ],
    workspace: Annotated[Path, typer.Option("--workspace", exists=True, file_okay=False)],
    catalog: Annotated[
        Path | None,
        typer.Option("--catalog", exists=True, file_okay=False),
    ] = None,
    catalog_url: Annotated[str, typer.Option("--catalog-url")] = DEFAULT_REPOPROBE_URL,
    top_k: Annotated[int, typer.Option(min=1, max=50)] = 10,
    max_questions: Annotated[int | None, typer.Option(min=1)] = None,
    preview_characters: Annotated[int, typer.Option(min=0, max=5000)] = 800,
    answer: Annotated[bool, typer.Option("--answer/--retrieve-only")] = False,
    resume_answers: Annotated[bool, typer.Option("--resume/--restart")] = True,
    answer_attempts: Annotated[int, typer.Option(min=1, max=5)] = 2,
    retrieval_variant: Annotated[str | None, typer.Option("--variant")] = None,
    run_tag: Annotated[str | None, typer.Option("--run-tag")] = None,
) -> None:
    """Trace RepoProbe question retrieval and optionally generate grounded answers."""
    summary = run_repoprobe_question_traces(
        repository,
        workspace,
        catalog_root=catalog,
        catalog_url=catalog_url,
        top_k=top_k,
        max_questions=max_questions,
        preview_characters=preview_characters,
        generate_answers=answer,
        resume_answers=resume_answers,
        answer_attempts=answer_attempts,
        retrieval_variant=retrieval_variant,
        run_tag=run_tag,
        progress=lambda message: typer.echo(f"[CodeAtlas] {message}"),
    )
    _emit_json(summary.to_dict(), None)


@app.command("repoprobe-agent")
def repoprobe_agent_command(
    prompt_file: Annotated[
        Path,
        typer.Option("--prompt-file", exists=True, dir_okay=False, readable=True),
    ],
    repository: Annotated[
        Path,
        typer.Option("--repo", exists=True, file_okay=False),
    ] = Path("/app/repo"),
    state_dir: Annotated[Path, typer.Option("--state-dir", file_okay=False)] = Path(
        "/app/.codeatlas"
    ),
    gateway_url: Annotated[str | None, typer.Option("--gateway-url")] = None,
    model: Annotated[str | None, typer.Option("--model")] = None,
    top_k: Annotated[int, typer.Option(min=1, max=50)] = 12,
    update_index: Annotated[bool, typer.Option("--index/--no-index")] = True,
) -> None:
    """Answer one question through RepoProbe's stdout-only agent contract."""
    result = run_repoprobe_agent(
        prompt_file,
        repository,
        state_dir=state_dir,
        gateway_url=gateway_url,
        model=model,
        top_k=top_k,
        update_index=update_index,
        progress=lambda message: typer.echo(f"[CodeAtlas] {message}", err=True),
    )
    typer.echo(result.answer)


@app.command("score-repoprobe")
def score_repoprobe_command(
    repository: Annotated[
        str, typer.Argument(help="RepoProbe repository name, for example adk-python")
    ],
    workspace: Annotated[Path, typer.Option("--workspace", exists=True, file_okay=False)],
    catalog: Annotated[
        Path | None,
        typer.Option("--catalog", exists=True, file_okay=False),
    ] = None,
    catalog_url: Annotated[str, typer.Option("--catalog-url")] = DEFAULT_REPOPROBE_URL,
    answers: Annotated[
        Path | None,
        typer.Option("--answers", exists=True, dir_okay=False),
    ] = None,
    scoring_model: Annotated[str | None, typer.Option("--scoring-model")] = None,
    iterations: Annotated[int, typer.Option(min=1, max=10)] = 1,
    resume_scores: Annotated[bool, typer.Option("--resume/--restart")] = True,
    output_tag: Annotated[str | None, typer.Option("--output-tag")] = None,
) -> None:
    """Score generated RepoProbe answers against the official checklists."""
    summary = run_repoprobe_checklist_scoring(
        repository,
        workspace,
        catalog_root=catalog,
        catalog_url=catalog_url,
        answers_path=answers,
        scoring_model=scoring_model,
        iterations=iterations,
        resume_scores=resume_scores,
        output_tag=output_tag,
        progress=lambda message: typer.echo(f"[CodeAtlas] {message}"),
    )
    _emit_json(summary.to_dict(), None)


@app.command("trace-answer-audit")
def trace_answer_audit_command(
    dataset: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    repository: Annotated[Path, typer.Option("--repo", exists=True, file_okay=False)],
    output: Annotated[Path, typer.Option("--output")],
    baseline: Annotated[str, typer.Option("--baseline")] = "call_source",
    candidate: Annotated[str, typer.Option("--candidate")] = "call_sites",
    top_k: Annotated[int, typer.Option(min=1, max=20)] = 10,
    candidate_focus_call_sites: Annotated[
        bool, typer.Option("--candidate-focus-call-sites")
    ] = False,
    candidate_direct_call_sites: Annotated[
        bool, typer.Option("--candidate-direct-call-sites")
    ] = False,
    category: Annotated[str | None, typer.Option("--category")] = None,
) -> None:
    """Trace paired answers and the exact code evidence used."""
    if candidate_focus_call_sites and candidate_direct_call_sites:
        raise typer.BadParameter("Select one candidate answer strategy")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True, timeout=10
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repository, text=True, timeout=10
        ).strip()
    except (OSError, subprocess.SubprocessError) as error:
        raise typer.BadParameter("The repository must be a Git checkout") from error
    if dirty:
        raise typer.BadParameter("Use a clean checkout at the dataset commit for an audit")
    runtime = build_runtime()
    variants = build_ablation_retrievers(
        runtime.storage,
        runtime.embedder,
        vector_index=runtime.vector_index,
        max_chunks_per_file=runtime.settings.retrieval_max_chunks_per_file,
    )
    if baseline not in variants or candidate not in variants:
        raise typer.BadParameter(f"Choose variants from {', '.join(variants)}")
    base_answerer = runtime.answerer
    focus_answerer = None
    candidate_label = candidate
    if candidate_focus_call_sites:
        base_answerer = RepositoryAnswerer(
            variants[baseline], replace(runtime.settings, focus_call_sites=False)
        )
        focus_answerer = RepositoryAnswerer(
            variants[candidate], replace(runtime.settings, focus_call_sites=True)
        )
        candidate_label = f"{candidate}_focused"
    if candidate_direct_call_sites:
        base_answerer = RepositoryAnswerer(
            variants[baseline], replace(runtime.settings, direct_call_sites=False)
        )
        focus_answerer = RepositoryAnswerer(
            variants[candidate], replace(runtime.settings, direct_call_sites=True)
        )
        candidate_label = f"{candidate}_direct"
    try:
        report = trace_answer_audit(
            base_answerer,
            repository,
            [case for case in load_cases(dataset) if category is None or case.category == category],
            (baseline, variants[baseline]),
            (candidate_label, variants[candidate]),
            top_k=top_k,
            repository_commit=commit,
            progress=lambda message: typer.echo(message, err=True),
            candidate_answerer=focus_answerer,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    _emit_json(report, output)


@app.command("prepare-answer-review")
def prepare_answer_review_command(
    trace: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option("--output")],
) -> None:
    """Create a pending review sheet for traced answers."""
    try:
        rows = prepare_answer_review(json.loads(trace.read_text(encoding="utf-8")))
    except (ValueError, KeyError, TypeError) as error:
        raise typer.BadParameter(f"Invalid answer trace: {error}") from error
    _emit_json({"reviews": rows}, output)


@app.command("summarize-answer-audit")
def summarize_answer_audit_command(
    trace: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    review: Annotated[Path, typer.Option("--review", exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option("--output")],
) -> None:
    """Combine paired evidence coverage with reviewed answer outcomes."""
    try:
        report = summarize_answer_audit(
            json.loads(trace.read_text(encoding="utf-8")),
            json.loads(review.read_text(encoding="utf-8"))["reviews"],
        )
    except (ValueError, KeyError, TypeError) as error:
        raise typer.BadParameter(f"Invalid answer trace or review: {error}") from error
    _emit_json(report, output)


@app.command("compare-answer-traces")
def compare_answer_traces_command(
    baseline_answers: Annotated[Path, typer.Option("--baseline-answers", exists=True)],
    candidate_answers: Annotated[Path, typer.Option("--candidate-answers", exists=True)],
    output: Annotated[Path, typer.Option("--output")],
) -> None:
    """Compare prompt runs only if question text and retrieved excerpts match."""
    _emit_json(compare_answer_traces(baseline_answers, candidate_answers), output)


@app.command("compare-repoprobe-answers")
def compare_repoprobe_answers_command(
    baseline_answers: Annotated[Path, typer.Option("--baseline-answers", exists=True)],
    candidate_answers: Annotated[Path, typer.Option("--candidate-answers", exists=True)],
    baseline_scores: Annotated[Path, typer.Option("--baseline-scores", exists=True)],
    candidate_scores: Annotated[Path, typer.Option("--candidate-scores", exists=True)],
    output: Annotated[Path, typer.Option("--output")],
) -> None:
    """Compare retrieval evidence, citation grounding and checklist scores per question."""
    _emit_json(
        compare_answer_runs(
            baseline_answers,
            candidate_answers,
            baseline_scores,
            candidate_scores,
        ),
        output,
    )


@app.command("analyze-repoprobe")
def analyze_repoprobe_command(
    repository: Annotated[
        str, typer.Argument(help="RepoProbe repository name, for example adk-python")
    ],
    workspace: Annotated[Path, typer.Option("--workspace", exists=True, file_okay=False)],
    catalog: Annotated[
        Path,
        typer.Option("--catalog", exists=True, file_okay=False),
    ],
) -> None:
    """Build an aggregate failure taxonomy and Markdown benchmark report."""
    summary = analyze_repoprobe_results(
        repository,
        workspace,
        catalog_root=catalog,
    )
    _emit_json(summary.to_dict(), None)


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8000,
) -> None:
    """Run the local FastAPI service."""
    import uvicorn

    uvicorn.run("codeatlas.service:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
