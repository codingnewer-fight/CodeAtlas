from __future__ import annotations

import re
from pathlib import Path
from time import perf_counter

from codeatlas.models import SearchHit
from codeatlas.query_rewrite import Retriever
from codeatlas.storage import Storage

_TARGET = r"(?P<target>`[\w./\\-]+`|[\w./\\-]+)"
_LOCATE = (
    re.compile(rf"where is {_TARGET}(?: defined| located)?[?!]?", re.I),
    re.compile(rf"(?:find|locate) {_TARGET}[?!]?", re.I),
    re.compile(rf"(?:请)?(?:定位|查找|找到)\s*{_TARGET}[。？！?]?"),
    re.compile(rf"{_TARGET}\s*(?:(?:定义|位于)\s*)?(?:在哪(?:里|儿)?|在何处)[。？！?]?"),
)
_FILE = re.compile(
    r"[\w.-]+(?:/[\w.-]+)*\.(?:py|pyi|js|jsx|ts|tsx|go|java|rs|cpp|c|h|hpp|md|toml|json|yaml|yml)",
    re.I,
)
_SYMBOL = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")


def _target(query: str) -> str | None:
    for pattern in _LOCATE:
        match = pattern.fullmatch(query.strip())
        if match:
            return match.group("target").strip("`").replace("\\", "/")
    return None


class ExactNavigationRetriever:
    """Serve unique definitions and paths before invoking the configured retriever."""

    def __init__(self, storage: Storage, fallback: Retriever) -> None:
        self.storage = storage
        self.fallback = fallback
        self._repo_id_cache: dict[str, int] = {}

    def _repository_id(self, repository: Path) -> int:
        resolved = str(repository.resolve())
        cached = self._repo_id_cache.get(resolved)
        if cached is not None:
            return cached
        repo_id = self.storage.repository_id(resolved)
        self._repo_id_cache[resolved] = repo_id
        return repo_id

    def _exact(self, repository: Path, query: str, top_k: int) -> tuple[str, list[SearchHit]]:
        if top_k < 1:
            raise ValueError("Top-K must be positive")
        identifier = _target(query)
        if identifier is None:
            return "hybrid", []
        if _FILE.fullmatch(identifier) and not {"..", "."}.intersection(identifier.split("/")):
            repository_id = self._repository_id(repository)
            chunks = self.storage.exact_file(repository_id, identifier, top_k)
            if chunks:
                return "exact_file", [
                    SearchHit(chunk=chunk, score=1.0 / rank) for rank, chunk in enumerate(chunks, 1)
                ]
        elif _SYMBOL.fullmatch(identifier):
            repository_id = self._repository_id(repository)
            chunk = self.storage.exact_symbol(repository_id, identifier)
            if chunk is not None:
                return "exact_symbol", [SearchHit(chunk=chunk, score=1.0)]
        return "fallback", []

    def search_with_route(
        self, repository: Path, query: str, *, top_k: int = 10
    ) -> tuple[str, list[SearchHit]]:
        route, hits = self._exact(repository, query, top_k)
        return route, hits or self.fallback.search(repository, query, top_k=top_k)

    def search(self, repository: Path, query: str, *, top_k: int = 10) -> list[SearchHit]:
        return self.search_with_route(repository, query, top_k=top_k)[1]

    def search_with_profile(
        self, repository: Path, query: str, *, top_k: int = 10
    ) -> tuple[str, list[SearchHit], dict[str, float]]:
        started = perf_counter()
        route, hits = self._exact(repository, query, top_k)
        timings = {"exact_lookup_ms": (perf_counter() - started) * 1000}
        if not hits:
            profile_fallback = getattr(self.fallback, "search_with_profile", None)
            if callable(profile_fallback):
                hits, fallback_timings = profile_fallback(repository, query, top_k=top_k)
                timings.update(fallback_timings)
            else:
                hits = self.fallback.search(repository, query, top_k=top_k)
        timings["total_ms"] = (perf_counter() - started) * 1000
        return route, hits, timings
