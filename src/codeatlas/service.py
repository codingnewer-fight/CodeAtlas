from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from codeatlas.index_jobs import IndexJobManager
from codeatlas.runtime import build_runtime

index_jobs = IndexJobManager()


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    index_jobs.shutdown(wait=False)


app = FastAPI(title="CodeAtlas API", version="0.4.0", lifespan=lifespan)


class IndexRequest(BaseModel):
    repository: str


class SearchRequest(BaseModel):
    repository: str
    query: str = Field(min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)


class AskRequest(SearchRequest):
    top_k: int = Field(default=8, ge=1, le=20)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/index")
def index_repository(request: IndexRequest) -> dict[str, object]:
    try:
        stats = build_runtime().indexer.index(Path(request.repository))
        return asdict(stats)
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/index/jobs", status_code=202)
def start_index_job(request: IndexRequest) -> dict[str, object]:
    """Queue an index build and return immediately with a pollable job ID."""
    try:
        return index_jobs.submit(Path(request.repository)).to_dict()
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/index/jobs")
def list_index_jobs(limit: int = 50) -> dict[str, object]:
    limit = max(1, min(limit, 200))
    return {"jobs": [job.to_dict() for job in index_jobs.list(limit=limit)]}


@app.get("/index/jobs/{job_id}")
def get_index_job(job_id: str) -> dict[str, object]:
    try:
        return index_jobs.get(job_id).to_dict()
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Index job not found") from error


@app.post("/index/jobs/{job_id}/cancel")
def cancel_index_job(job_id: str) -> dict[str, object]:
    try:
        return index_jobs.cancel(job_id).to_dict()
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Index job not found") from error


@app.post("/search")
def search(request: SearchRequest) -> dict[str, object]:
    try:
        hits = build_runtime().retriever.search(
            Path(request.repository), request.query, top_k=request.top_k
        )
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {
        "query": request.query,
        "hits": [
            {
                "score": hit.score,
                "lexical_rank": hit.lexical_rank,
                "vector_rank": hit.vector_rank,
                "graph_rank": hit.graph_rank,
                "path": hit.chunk.relative_path,
                "symbol": hit.chunk.symbol,
                "start_line": hit.chunk.start_line,
                "end_line": hit.chunk.end_line,
                "content": hit.chunk.content,
            }
            for hit in hits
        ],
    }


@app.post("/ask")
def ask(request: AskRequest) -> dict[str, object]:
    try:
        result = build_runtime().answerer.ask(
            Path(request.repository), request.query, top_k=request.top_k
        )
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {
        "answer": result.answer,
        "citations": [hit.chunk.citation for hit in result.hits],
    }

