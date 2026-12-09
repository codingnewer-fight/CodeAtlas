from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass

from codeatlas.models import SearchHit

CITATION_PATTERN = re.compile(r"\[\[([^\[\]\r\n]+)\]\]")


@dataclass(slots=True, frozen=True)
class CitationAudit:
    cited: tuple[str, ...]
    valid: tuple[str, ...]
    invalid: tuple[str, ...]
    precision: float

    @property
    def grounded(self) -> bool:
        return bool(self.valid) and not self.invalid

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_FENCE = re.compile(r"^ {0,3}(```+|~{3,})([^\r\n]*)")


def markdown_lines(text: str) -> Iterator[tuple[str, bool]]:
    """Yield line text and whether the line is outside a Markdown code fence."""
    opening = ""
    for line in text.splitlines(keepends=True):
        match = _FENCE.match(line)
        if opening:
            yield line, False
            if match and match[1].startswith(opening) and not match[2].strip():
                opening = ""
        elif match and (match[1].startswith("~") or "`" not in match[2]):
            opening = match[1]
            yield line, False
        else:
            yield line, True


def audit_citations(answer: str, hits: Sequence[SearchHit]) -> CitationAudit:
    cited = tuple(
        dict.fromkeys(
            marker
            for line, is_prose in markdown_lines(answer)
            if is_prose
            for marker in CITATION_PATTERN.findall(line)
        )
    )
    allowed = {hit.chunk.citation for hit in hits}
    valid = tuple(item for item in cited if item in allowed)
    invalid = tuple(item for item in cited if item not in allowed)
    return CitationAudit(
        cited=cited,
        valid=valid,
        invalid=invalid,
        precision=len(valid) / len(cited) if cited else 0.0,
    )
