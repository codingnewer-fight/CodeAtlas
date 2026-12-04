from __future__ import annotations

import re
from collections.abc import Sequence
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


def audit_citations(answer: str, hits: Sequence[SearchHit]) -> CitationAudit:
    cited = tuple(dict.fromkeys(CITATION_PATTERN.findall(answer)))
    allowed = {hit.chunk.citation for hit in hits}
    valid = tuple(item for item in cited if item in allowed)
    invalid = tuple(item for item in cited if item not in allowed)
    return CitationAudit(
        cited=cited,
        valid=valid,
        invalid=invalid,
        precision=len(valid) / len(cited) if cited else 0.0,
    )
