from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True, frozen=True)
class Settings:
    state_dir: Path
    vector_backend: str
    embedding_provider: str
    embedding_model: str
    embedding_base_url: str
    embedding_api_key: str
    chat_model: str
    chat_base_url: str
    chat_api_key: str

    @property
    def database_path(self) -> Path:
        return self.state_dir / "codeatlas.db"

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            state_dir=Path(os.getenv("CODEATLAS_STATE_DIR", ".codeatlas")).resolve(),
            vector_backend=os.getenv("CODEATLAS_VECTOR_BACKEND", "usearch").lower(),
            embedding_provider=os.getenv("CODEATLAS_EMBEDDING_PROVIDER", "hashing").lower(),
            embedding_model=os.getenv(
                "CODEATLAS_EMBEDDING_MODEL", "text-embedding-3-small"
            ),
            embedding_base_url=os.getenv(
                "CODEATLAS_EMBEDDING_BASE_URL", "https://api.openai.com/v1"
            ),
            embedding_api_key=os.getenv("CODEATLAS_EMBEDDING_API_KEY", ""),
            chat_model=os.getenv("CODEATLAS_CHAT_MODEL", ""),
            chat_base_url=os.getenv(
                "CODEATLAS_CHAT_BASE_URL", "https://api.openai.com/v1"
            ),
            chat_api_key=os.getenv("CODEATLAS_CHAT_API_KEY", ""),
        )

