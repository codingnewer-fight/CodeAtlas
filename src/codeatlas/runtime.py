from __future__ import annotations

from dataclasses import dataclass

from codeatlas.ann import PersistentVectorIndex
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
    vector_index: PersistentVectorIndex | None
    indexer: RepositoryIndexer
    retriever: HybridRetriever
    answerer: RepositoryAnswerer


def build_runtime(settings: Settings | None = None) -> Runtime:
    settings = settings or Settings.from_env()
    embedder = build_embedder(settings)
    storage = Storage(settings.database_path)
    if settings.vector_backend == "usearch":
        vector_index = PersistentVectorIndex(settings.state_dir / "vectors")
    elif settings.vector_backend == "exact":
        vector_index = None
    else:
        raise ValueError(f"Unsupported vector backend: {settings.vector_backend}")
    retriever = HybridRetriever(storage, embedder, vector_index=vector_index)
    return Runtime(
        settings=settings,
        storage=storage,
        embedder=embedder,
        vector_index=vector_index,
        indexer=RepositoryIndexer(storage, embedder, vector_index=vector_index),
        retriever=retriever,
        answerer=RepositoryAnswerer(retriever, settings),
    )

