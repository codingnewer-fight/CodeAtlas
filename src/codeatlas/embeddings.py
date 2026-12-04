from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import httpx

from codeatlas.settings import Settings
from codeatlas.text import code_tokens


class Embedder(Protocol):
    @property
    def identity(self) -> str: ...

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]: ...


def normalize(vector: Sequence[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return tuple(float(value) for value in vector)
    return tuple(float(value) / norm for value in vector)


class HashingEmbedder:
    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    @property
    def identity(self) -> str:
        return f"hashing-v1-{self.dimensions}"

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        output: list[tuple[float, ...]] = []
        for text in texts:
            counts = Counter(code_tokens(text))
            vector = [0.0] * self.dimensions
            for token, count in counts.items():
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
                index = int.from_bytes(digest[:8], "little") % self.dimensions
                sign = 1.0 if digest[8] & 1 else -1.0
                vector[index] += sign * (1.0 + math.log(count))
            output.append(normalize(vector))
        return output


class OpenAICompatibleEmbedder:
    def __init__(self, *, base_url: str, api_key: str, model: str) -> None:
        if not api_key:
            raise ValueError("CODEATLAS_EMBEDDING_API_KEY is required for openai embeddings")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    @property
    def identity(self) -> str:
        return f"openai:{self.base_url}:{self.model}"

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        response = httpx.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": list(texts)},
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
        ordered = sorted(payload["data"], key=lambda item: item["index"])
        return [normalize(item["embedding"]) for item in ordered]


class OllamaEmbedder:
    def __init__(self, *, base_url: str, model: str) -> None:
        if not model:
            raise ValueError("CODEATLAS_EMBEDDING_MODEL is required for ollama embeddings")
        self.base_url = base_url.rstrip("/")
        self.model = model

    @property
    def identity(self) -> str:
        return f"ollama:{self.base_url}:{self.model}"

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        try:
            response = httpx.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": list(texts)},
                timeout=300,
            )
            response.raise_for_status()
        except httpx.RequestError as error:
            raise RuntimeError(
                f"Cannot connect to Ollama at {self.base_url}. Start Ollama and run "
                f"`ollama pull {self.model}` first."
            ) from error
        except httpx.HTTPStatusError as error:
            detail = error.response.text.strip()
            raise RuntimeError(
                f"Ollama embedding request failed ({error.response.status_code}): {detail}"
            ) from error

        payload = response.json()
        vectors = payload.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise RuntimeError(
                "Ollama returned an invalid embedding response: expected "
                f"{len(texts)} vectors"
            )
        if any(not isinstance(vector, list) or not vector for vector in vectors):
            raise RuntimeError("Ollama returned an empty or invalid embedding vector")
        return [normalize(vector) for vector in vectors]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hashing":
        return HashingEmbedder()
    if settings.embedding_provider == "openai":
        return OpenAICompatibleEmbedder(
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key,
            model=settings.embedding_model,
        )
    if settings.embedding_provider == "ollama":
        return OllamaEmbedder(
            base_url=settings.embedding_base_url,
            model=settings.embedding_model,
        )
    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")

