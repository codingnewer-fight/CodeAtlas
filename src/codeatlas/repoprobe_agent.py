from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from codeatlas.answering import AnswerResult
from codeatlas.progress import index_progress_reporter
from codeatlas.runtime import build_runtime
from codeatlas.settings import Settings

DEFAULT_REPOPROBE_GATEWAY_URL = "http://127.0.0.1:8730/api/chat"


def run_repoprobe_agent(
    prompt_file: Path,
    repository: Path,
    *,
    state_dir: Path,
    gateway_url: str | None = None,
    model: str | None = None,
    top_k: int = 12,
    update_index: bool = True,
    progress: Callable[[str], None] | None = None,
) -> AnswerResult:
    """Run CodeAtlas through RepoProbe's container agent contract.

    The caller owns stdout. This function reports diagnostics only through ``progress`` so
    the CLI adapter can keep stdout reserved for the final answer as RepoProbe requires.
    """

    prompt_file = prompt_file.resolve()
    repository = repository.resolve()
    state_dir = state_dir.resolve()
    if not prompt_file.is_file():
        raise ValueError(f"RepoProbe prompt file does not exist: {prompt_file}")
    if not repository.is_dir():
        raise ValueError(f"RepoProbe repository does not exist: {repository}")

    question = prompt_file.read_text(encoding="utf-8").strip()
    if not question:
        raise ValueError("RepoProbe prompt file is empty")

    selected_model = (model or os.getenv("REPOPROBE_MODEL", "")).strip()
    if not selected_model:
        raise ValueError("REPOPROBE_MODEL is required by the RepoProbe agent contract")
    selected_gateway = (
        gateway_url
        or os.getenv("REPOPROBE_GATEWAY_URL")
        or DEFAULT_REPOPROBE_GATEWAY_URL
    ).strip()
    if not selected_gateway:
        raise ValueError("RepoProbe gateway URL cannot be empty")

    settings = replace(
        Settings.from_env(),
        state_dir=state_dir,
        chat_provider="openai",
        chat_model=selected_model,
        chat_base_url="",
        chat_api_key="repoprobe-gateway",
        chat_completions_url=selected_gateway,
    )
    runtime = build_runtime(settings)
    notify = progress or (lambda message: None)
    if update_index:
        notify(f"updating index for {repository}")
        stats = runtime.indexer.index(
            repository,
            progress=index_progress_reporter(notify),
        )
        notify(
            "index ready: "
            f"{stats.discovered_files} files, {stats.indexed_chunks} changed chunks"
        )

    notify(f"retrieving top-{top_k} evidence passages")
    result = runtime.answerer.ask(repository, question, top_k=top_k)
    if not result.answer.strip():
        raise ValueError("CodeAtlas agent produced an empty answer")
    notify(
        f"answer complete: grounded={result.grounded}, "
        f"evidence={len(result.hits)}, refusal={result.refusal_reason or 'none'}"
    )
    return result
