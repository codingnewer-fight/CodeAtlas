from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass

from codeatlas.models import SearchHit

CITATION_PATTERN = re.compile(r"\[\[([^\[\]\r\n]+)\]\]")
_RANGE_MARKER = re.compile(r"^(?P<path>[^:\r\n]+):(?P<start>\d+)(?:-(?P<end>\d+))?$")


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


def _is_covered_citation(
    marker: str,
    allowed: set[str],
    spans_by_path: dict[str, list[tuple[int, int]]],
) -> bool:
    if marker in allowed:
        return True
    match = _RANGE_MARKER.fullmatch(marker)
    if match is None:
        return False
    spans = spans_by_path.get(match.group("path"))
    if not spans:
        return False
    start = int(match.group("start"))
    end = int(match.group("end") or start)
    if start < 1 or end < start:
        return False
    return any(chunk_start <= start and end <= chunk_end for chunk_start, chunk_end in spans)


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
    spans_by_path: dict[str, list[tuple[int, int]]] = {}
    for hit in hits:
        spans_by_path.setdefault(hit.chunk.relative_path, []).append(
            (hit.chunk.start_line, hit.chunk.end_line)
        )
    valid = tuple(
        item for item in cited if _is_covered_citation(item, allowed, spans_by_path)
    )
    invalid = tuple(
        item for item in cited if not _is_covered_citation(item, allowed, spans_by_path)
    )
    return CitationAudit(
        cited=cited,
        valid=valid,
        invalid=invalid,
        precision=len(valid) / len(cited) if cited else 0.0,
    )
