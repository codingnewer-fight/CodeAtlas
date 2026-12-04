from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import httpx

from codeatlas.models import SearchHit
from codeatlas.retrieval import HybridRetriever
from codeatlas.settings import Settings


@dataclass(slots=True, frozen=True)
class AnswerResult:
    answer: str
    hits: tuple[SearchHit, ...]


SYSTEM_PROMPT = """You answer questions about a code repository using only the supplied excerpts.
Every factual claim about the code must cite one or more excerpt markers exactly as written.
For example: [[src/auth.py:10-42]]. If evidence is insufficient, say what is missing instead
of guessing. Explain behavior, data flow and failure cases precisely. Do not invent files,
symbols or APIs."""


class RepositoryAnswerer:
    def __init__(self, retriever: HybridRetriever, settings: Settings) -> None:
        self.retriever = retriever
        self.settings = settings

    def ask(self, repository: Path, question: str, *, top_k: int = 8) -> AnswerResult:
        hits = self.retriever.search(repository, question, top_k=top_k)
        return self.answer_from_hits(question, hits)

    def answer_from_hits(
        self,
        question: str,
        hits: list[SearchHit],
    ) -> AnswerResult:
        if self.settings.chat_provider not in {"openai", "ollama"}:
            raise ValueError(f"Unsupported chat provider: {self.settings.chat_provider}")
        if not self.settings.chat_model or not self.settings.chat_api_key:
            raise ValueError(
                "Configure CODEATLAS_CHAT_MODEL and CODEATLAS_CHAT_API_KEY before using ask, "
                "or set CODEATLAS_CHAT_PROVIDER=ollama"
            )
        context = self._context(hits)
        response = httpx.post(
            f"{self.settings.chat_base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {self.settings.chat_api_key}"},
            json={
                "model": self.settings.chat_model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Question:\n{question}\n\nRepository excerpts:\n{context}",
                    },
                ],
            },
            timeout=180,
        )
        response.raise_for_status()
        answer = response.json()["choices"][0]["message"]["content"]
        return AnswerResult(answer=answer, hits=tuple(hits))

    @staticmethod
    def _context(hits: list[SearchHit], max_chars: int = 40_000) -> str:
        sections: list[str] = []
        used = 0
        for hit in hits:
            marker = f"[[{hit.chunk.citation}]]"
            section = f"{marker}\n{hit.chunk.content}\n"
            if sections and used + len(section) > max_chars:
                break
            sections.append(section)
            used += len(section)
        return "\n".join(sections)

