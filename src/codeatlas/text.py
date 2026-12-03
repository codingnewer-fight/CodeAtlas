from __future__ import annotations

import re

CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[\u4e00-\u9fff]+|\d+")


def code_tokens(text: str) -> list[str]:
    """Tokenize identifiers while preserving useful code and Chinese query terms."""
    tokens: list[str] = []
    for raw in TOKEN_RE.findall(text):
        if "\u4e00" <= raw[0] <= "\u9fff":
            tokens.append(raw)
            tokens.extend(raw[index : index + 2] for index in range(max(0, len(raw) - 1)))
            continue
        for snake_part in raw.split("_"):
            if not snake_part:
                continue
            parts = CAMEL_BOUNDARY.sub(" ", snake_part).split()
            tokens.extend(part.lower() for part in parts)
            if len(parts) > 1:
                tokens.append(snake_part.lower())
    return tokens


def lexical_document(*parts: str) -> str:
    return " ".join(code_tokens("\n".join(parts)))


def fts_query(text: str) -> str:
    tokens = list(dict.fromkeys(code_tokens(text)))
    if not tokens:
        return '"__empty_query__"'
    return " OR ".join(f'"{token.replace(chr(34), chr(34) * 2)}"' for token in tokens[:64])

