from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer

from codeatlas.evaluation import benchmark_ablation, compare_retrievers, evaluate
from codeatlas.git_history import generate_git_history_cases, write_git_history_dataset
from codeatlas.retrieval import HybridRetriever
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
    stats = build_runtime().indexer.index(repository)
    typer.echo(json.dumps(asdict(stats), ensure_ascii=False, indent=2))


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Natural-language or code query")],
    repository: Annotated[Path, typer.Option("--repo", exists=True, file_okay=False)],
    top_k: Annotated[int, typer.Option(min=1, max=50)] = 10,
) -> None:
    """Search an indexed repository with BM25 + vector + graph RRF."""
    hits = build_runtime().retriever.search(repository, query, top_k=top_k)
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


@app.command()
def ask(
    question: Annotated[str, typer.Argument()],
    repository: Annotated[Path, typer.Option("--repo", exists=True, file_okay=False)],
    top_k: Annotated[int, typer.Option(min=1, max=20)] = 8,
) -> None:
    """Answer a repository question with citation-grounded context."""
    result = build_runtime().answerer.ask(repository, question, top_k=top_k)
    typer.echo(result.answer)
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
    existing_only: Annotated[
        bool, typer.Option("--existing-only/--include-deleted")
    ] = True,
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
    output: Annotated[Path | None, typer.Option("--output")] = None,
) -> None:
    """Compare BM25, vector, hybrid and graph-expanded hybrid retrieval."""
    runtime = build_runtime()
    shared = {
        "storage": runtime.storage,
        "embedder": runtime.embedder,
        "vector_index": runtime.vector_index,
    }
    retrievers = {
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
        "hybrid": HybridRetriever(**shared, enable_graph=False),
        "hybrid_graph": HybridRetriever(**shared),
    }
    result = benchmark_ablation(
        retrievers,
        repository,
        dataset,
        top_k=top_k,
        split=split,
    )
    _emit_json(result.to_dict(include_cases=details), output)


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

