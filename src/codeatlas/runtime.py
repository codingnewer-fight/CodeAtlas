from __future__ import annotations

from dataclasses import dataclass

from codeatlas.answering import RepositoryAnswerer
from codeatlas.embeddings import Embedder, build_embedder
from codeatlas.indexer import RepositoryIndexer
from codeatlas.retrieval import HybridRetriever
from codeatlas.settings import Settings
from codeatlas.storage import Storage


@dataclass(slots=True)
class Runtime:
    settings: Settings
    storage: Storage
    embedder: Embedder
    indexer: RepositoryIndexer
    retriever: HybridRetriever
    answerer: RepositoryAnswerer


def build_runtime(settings: Settings | None = None) -> Runtime:
    settings = settings or Settings.from_env()
    embedder = build_embedder(settings)
    storage = Storage(settings.database_path)
    retriever = HybridRetriever(storage, embedder)
    return Runtime(
        settings=settings,
        storage=storage,
        embedder=embedder,
        indexer=RepositoryIndexer(storage, embedder),
        retriever=retriever,
        answerer=RepositoryAnswerer(retriever, settings),
    )

