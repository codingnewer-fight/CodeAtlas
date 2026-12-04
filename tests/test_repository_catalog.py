from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from codeatlas import service
from codeatlas.index_jobs import IndexJobManager
from codeatlas.repository_catalog import source_excerpt
from codeatlas.runtime import build_runtime
from codeatlas.settings import Settings


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        state_dir=tmp_path / "state",
        vector_backend="usearch",
        embedding_provider="hashing",
        embedding_model="hashing",
        embedding_base_url="",
        embedding_api_key="",
        chat_provider="openai",
        chat_model="",
        chat_base_url="",
        chat_api_key="",
    )


def _repository(tmp_path: Path) -> Path:
    repository = tmp_path / "demo-repository"
    repository.mkdir()
    (repository / "auth.py").write_text(
        "def refresh_token(token):\n"
        "    if not token:\n"
        "        raise ValueError('missing token')\n"
        "    return issue_token(token)\n",
        encoding="utf-8",
    )
    (repository / "config.json").write_text('{"retries": 3}\n', encoding="utf-8")
    return repository


def test_storage_lists_repository_scale_and_cascades_deletion(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    runtime = build_runtime(_settings(tmp_path))
    stats = runtime.indexer.index(repository)
    repository_id = runtime.storage.repository_id(str(repository.resolve()))

    records = runtime.storage.repositories()
    assert len(records) == 1
    record = records[0]
    assert record.id == repository_id
    assert record.file_count == 2
    assert record.chunk_count == stats.indexed_chunks
    assert record.symbol_count == stats.indexed_symbols
    assert record.total_bytes > 0
    assert record.languages == {"config": 1, "python": 1}

    removed = runtime.storage.delete_repository(repository_id)
    assert removed.root_path == str(repository.resolve())
    with pytest.raises(KeyError):
        runtime.storage.repository(repository_id)
    with runtime.storage.connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0] == 0


def test_source_excerpt_adds_context_and_blocks_path_traversal(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    runtime = build_runtime(_settings(tmp_path))
    runtime.indexer.index(repository)
    record = runtime.storage.repositories()[0]

    excerpt = source_excerpt(
        record,
        "auth.py",
        start_line=2,
        end_line=3,
        context_lines=1,
    )
    assert excerpt["start_line"] == 1
    assert excerpt["end_line"] == 4
    assert excerpt["highlight_start"] == 2
    assert [line["number"] for line in excerpt["lines"]] == [1, 2, 3, 4]

    outside = tmp_path / "outside.py"
    outside.write_text("secret = True\n", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes the repository root"):
        source_excerpt(
            record,
            "../outside.py",
            start_line=1,
            end_line=1,
        )


def test_repository_api_registers_previews_and_deletes_only_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = _repository(tmp_path)
    runtime = build_runtime(_settings(tmp_path))
    manager = IndexJobManager(runtime_factory=lambda: runtime)
    monkeypatch.setattr(service, "build_runtime", lambda: runtime)
    monkeypatch.setattr(service, "index_jobs", manager)
    try:
        registered = service.register_repository(
            service.RepositoryCreateRequest(path=str(repository), start_index=False)
        )
        repository_id = int(registered["id"])
        assert registered["status"] == "registered"

        runtime.indexer.index(repository)
        listed = service.list_repositories()["repositories"]
        assert listed[0]["status"] == "ready"
        assert listed[0]["file_count"] == 2

        preview = service.repository_source(
            repository_id,
            path="auth.py",
            start_line=2,
            end_line=3,
            context_lines=0,
        )
        assert preview["highlight_start"] == 2
        assert len(preview["lines"]) == 2

        deleted = service.delete_repository(repository_id)
        assert deleted["source_deleted"] is False
        assert repository.is_dir()
        assert (repository / "auth.py").is_file()
        assert runtime.vector_index is not None
        assert not runtime.vector_index.exists(repository_id)
    finally:
        manager.shutdown()


def test_repository_delete_rejects_active_index_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = _repository(tmp_path)
    runtime = build_runtime(_settings(tmp_path))
    repository_id = runtime.storage.ensure_repository(
        str(repository.resolve()), runtime.embedder.identity
    )
    active_manager = SimpleNamespace(active_for=lambda path: object())
    monkeypatch.setattr(service, "build_runtime", lambda: runtime)
    monkeypatch.setattr(service, "index_jobs", active_manager)

    with pytest.raises(HTTPException) as captured:
        service.delete_repository(repository_id)
    assert captured.value.status_code == 409
    assert runtime.storage.repository(repository_id).root_path == str(repository.resolve())


def test_web_workspace_assets_and_routes_are_packaged() -> None:
    html = (service.WEB_DIRECTORY / "index.html").read_text(encoding="utf-8")
    javascript = (service.WEB_DIRECTORY / "app.js").read_text(encoding="utf-8")
    routes = {route.path for route in service.app.routes}

    assert "CodeAtlas Workspace" in html
    assert "/ask/stream" in javascript
    assert "/repositories" in routes
    assert "/repositories/{repository_id}/source" in routes
    assert "/" in routes
