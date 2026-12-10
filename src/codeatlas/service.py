from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from codeatlas.answering import (
    AnswerResult,
    AnswerStreamEvent,
    ChatProviderError,
    ChatProviderTimeout,
    ConversationTurn,
)
from codeatlas.index_jobs import IndexJobManager
from codeatlas.repository_catalog import repository_payload, source_excerpt
from codeatlas.runtime import Runtime, build_runtime
from codeatlas.settings import Settings

_DEFAULT_BUILD_RUNTIME = build_runtime
_runtime_lock = Lock()
_cached_runtime: tuple[Settings, Runtime] | None = None

index_jobs = IndexJobManager()
WEB_DIRECTORY = Path(__file__).parent / "web"


def _get_runtime() -> Runtime:
    if build_runtime is not _DEFAULT_BUILD_RUNTIME:
        return build_runtime()
    settings = Settings.from_env()
    global _cached_runtime
    with _runtime_lock:
        if _cached_runtime is not None and _cached_runtime[0] == settings:
            return _cached_runtime[1]
        runtime = build_runtime(settings)
        previous = _cached_runtime
        _cached_runtime = (settings, runtime)
    if previous is not None:
        previous[1].storage.close()
    return runtime


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    index_jobs.shutdown(wait=False)
    global _cached_runtime
    with _runtime_lock:
        previous = _cached_runtime
        _cached_runtime = None
    if previous is not None:
        previous[1].storage.close()


app = FastAPI(title="CodeAtlas API", version="0.21.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_DIRECTORY), name="static")


class IndexRequest(BaseModel):
    repository: str


class RepositoryCreateRequest(BaseModel):
    path: str = Field(min_length=1, max_length=4_000)
    start_index: bool = True


class SearchRequest(BaseModel):
    repository: str
    query: str = Field(min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20_000)


class AskRequest(SearchRequest):
    top_k: int = Field(default=8, ge=1, le=20)
    history: list[ConversationMessage] = Field(default_factory=list, max_length=20)


def _history(request: AskRequest) -> tuple[ConversationTurn, ...]:
    return tuple(
        ConversationTurn(role=message.role, content=message.content)
        for message in request.history
    )


def _answer_payload(result: AnswerResult) -> dict[str, object]:
    return {
        "answer": result.answer,
        "grounded": result.grounded,
        "refusal_reason": result.refusal_reason,
        "citation_audit": (
            result.citation_audit.to_dict() if result.citation_audit is not None else None
        ),
        "citations": [hit.chunk.citation for hit in result.hits],
    }


def _sse(events) -> str:
    return "".join(
        f"event: {event.event}\ndata: "
        f"{json.dumps(event.data, ensure_ascii=False, separators=(',', ':'))}\n\n"
        for event in events
    )


def _stream_events(
    events: Iterable[AnswerStreamEvent], *, started: float, retrieval_ms: float
) -> Iterator[str]:
    saw_delta = False
    try:
        for event in events:
            if event.event == "evidence":
                event = AnswerStreamEvent(event.event, event.data | {"retrieval_ms": retrieval_ms})
            elif event.event == "delta" and not saw_delta:
                saw_delta = True
                event = AnswerStreamEvent(
                    event.event, event.data | {"first_token_ms": _elapsed_ms(started)}
                )
            elif event.event == "done":
                event = AnswerStreamEvent(
                    event.event, event.data | {"total_ms": _elapsed_ms(started)}
                )
            yield _sse((event,))
    except (ChatProviderError, ValueError, KeyError) as error:
        payload: dict[str, object] = {
            "message": str(error),
            "retryable": isinstance(error, ChatProviderError),
            "total_ms": _elapsed_ms(started),
        }
        if isinstance(error, ChatProviderTimeout):
            payload["code"] = "chat_timeout"
        yield _sse((AnswerStreamEvent("error", payload),))


def _elapsed_ms(started: float) -> float:
    return round((perf_counter() - started) * 1_000, 2)


def _repository_response(runtime, repository_id: int) -> dict[str, object]:
    record = runtime.storage.repository(repository_id)
    active = index_jobs.active_for(Path(record.root_path))
    latest = index_jobs.latest_for(Path(record.root_path))
    return repository_payload(record, active, latest)


@app.get("/", include_in_schema=False)
def web_app() -> FileResponse:
    return FileResponse(WEB_DIRECTORY / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/repositories", status_code=201)
def register_repository(request: RepositoryCreateRequest) -> dict[str, object]:
    repository = Path(request.path).resolve()
    if not repository.is_dir():
        raise HTTPException(status_code=400, detail="Repository path is not a directory")
    try:
        runtime = _get_runtime()
        repository_id = runtime.storage.ensure_repository(
            str(repository), runtime.embedder.identity
        )
        if request.start_index:
            index_jobs.submit(repository)
        return _repository_response(runtime, repository_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/repositories")
def list_repositories() -> dict[str, object]:
    runtime = _get_runtime()
    return {
        "repositories": [
            repository_payload(
                record,
                index_jobs.active_for(Path(record.root_path)),
                index_jobs.latest_for(Path(record.root_path)),
            )
            for record in runtime.storage.repositories()
        ]
    }


@app.get("/repositories/{repository_id}")
def get_repository(repository_id: int) -> dict[str, object]:
    runtime = _get_runtime()
    try:
        return _repository_response(runtime, repository_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Repository not found") from error


@app.post("/repositories/{repository_id}/index", status_code=202)
def reindex_repository(repository_id: int) -> dict[str, object]:
    runtime = _get_runtime()
    try:
        record = runtime.storage.repository(repository_id)
        return index_jobs.submit(Path(record.root_path)).to_dict()
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Repository not found") from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.delete("/repositories/{repository_id}")
def delete_repository(repository_id: int) -> dict[str, object]:
    runtime = _get_runtime()
    try:
        record = runtime.storage.repository(repository_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Repository not found") from error
    active = index_jobs.active_for(Path(record.root_path))
    if active is not None:
        raise HTTPException(
            status_code=409,
            detail="Cancel or wait for the active index job before deleting the index",
        )
    runtime.storage.delete_repository(repository_id)
    if runtime.vector_index is not None:
        runtime.vector_index.invalidate(repository_id)
    return {
        "deleted_repository_id": repository_id,
        "root_path": record.root_path,
        "source_deleted": False,
    }


@app.get("/repositories/{repository_id}/source")
def repository_source(
    repository_id: int,
    path: str,
    start_line: int = 1,
    end_line: int = 1,
    context_lines: int = 3,
) -> dict[str, object]:
    runtime = _get_runtime()
    try:
        record = runtime.storage.repository(repository_id)
        return source_excerpt(
            record,
            path,
            start_line=max(1, start_line),
            end_line=max(1, end_line),
            context_lines=min(max(0, context_lines), 20),
        )
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Repository not found") from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/index")
def index_repository(request: IndexRequest) -> dict[str, object]:
    try:
        stats = _get_runtime().indexer.index(Path(request.repository))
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
        hits = _get_runtime().query_retriever.search(
            Path(request.repository), request.query, top_k=request.top_k
        )
    except RuntimeError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except (KeyError, OSError, ValueError) as error:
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
        result = _get_runtime().answerer.ask(
            Path(request.repository),
            request.query,
            history=_history(request),
            top_k=request.top_k,
        )
    except ChatProviderError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return _answer_payload(result)


@app.post("/ask/stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    started = perf_counter()
    try:
        runtime = _get_runtime()
        history = _history(request)
        hits = runtime.answerer.retrieve(
            Path(request.repository),
            request.query,
            history=history,
            top_k=request.top_k,
        )
        retrieval_ms = _elapsed_ms(started)
    except RuntimeError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    events = runtime.answerer.stream_from_hits(
        request.query,
        hits,
        history=history,
    )
    return StreamingResponse(
        _stream_events(events, started=started, retrieval_ms=retrieval_ms),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

