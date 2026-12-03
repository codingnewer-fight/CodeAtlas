from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer

from codeatlas.evaluation import evaluate
from codeatlas.runtime import build_runtime

app = typer.Typer(no_args_is_help=True, help="CodeAtlas repository retrieval and Q&A")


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
    """Search an indexed repository with BM25 + vector RRF."""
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
) -> None:
    """Evaluate file-level Recall@K, MRR and retrieval latency."""
    result = evaluate(build_runtime().retriever, repository, dataset, top_k=top_k)
    typer.echo(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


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

