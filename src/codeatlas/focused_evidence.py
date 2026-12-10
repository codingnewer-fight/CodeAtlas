from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import PurePosixPath

from codeatlas.call_ranking import (
    _EXPLICIT_NON_RUNTIME,
    prefers_runtime_code,
    runtime_weight,
)
from codeatlas.direct_calls import named_call_request
from codeatlas.models import CodeChunk
from codeatlas.text import code_tokens

_EXPLANATION = re.compile(
    r"^(?:how|what|why|when|explain)\b|^in what\b|如何|怎样|为什[么麼]|何时|什么时候",
    re.IGNORECASE,
)
_HANDOFF = re.compile(r"\b(?:hands?|passing|pass(?:es|ed)?)\b.{0,100}\bto\b", re.IGNORECASE)
_ACTION_LOCATION = re.compile(
    r"^where\s+(?:does|do|did)\b|从哪里|在哪.{0,12}(?:处理|关闭|发送|调用)|在何处",
    re.IGNORECASE,
)
_CALL_LINE = re.compile(r"\b\w+\s*\(")
_STOP_WORDS = frozenset(
    "a an the to of on in its their from by is are was be been it they he she that this those "
    "than as if for and or with each when where which how who what does do will did can should "
    "would while make using before after into performing own itself once somewhere during then "
    "code implementation".split()
)
_CALL_ALIASES = {
    "args": "argument",
    "func": "function",
    "callable": "function",
    "lookup": "get",
    "load": "get",
    "fetch": "get",
    "retrieve": "get",
    "read": "get",
    "读取": "get",
    "获取": "get",
    "wrapper": "wrap",
    "wrapp": "wrap",
    "invok": "invoke",
    "invocation": "invoke",
}


def call_evidence_query(query: str) -> bool:
    """Find a call question that does not already name both sides of a call."""
    return (
        len(query) <= 240
        and bool(prefers_runtime_code(query) or _HANDOFF.search(query))
        and named_call_request(query) is None
    )


def architecture_evidence_query(query: str) -> bool:
    return bool(
        _EXPLANATION.search(query.strip())
        and not (prefers_runtime_code(query) or _HANDOFF.search(query))
    )


def module_evidence_query(query: str) -> bool:
    return named_call_request(query) is None and bool(
        architecture_evidence_query(query) or _ACTION_LOCATION.search(query.strip())
    )


def lexical_module_query(query: str) -> bool:
    """Allow a file anchor for explanatory phrasing that also describes a call."""
    return bool(_EXPLANATION.search(query.strip()) and named_call_request(query) is None)


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ied"):
        return token[:-3] + "y"
    for suffix, minimum in (("ing", 5), ("ed", 4)):
        if len(token) > minimum and token.endswith(suffix):
            stem = token[: -len(suffix)]
            return stem[:-1] if stem[-1:] == stem[-2:-1] else stem
    if len(token) > 4 and token.endswith("es") and token[-3] in "shxz":
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _terms(text: str, *, aliases: bool = False) -> set[str]:
    stems = {
        _stem(token)
        for token in code_tokens(text)
        if len(token) > 1 and token not in _STOP_WORDS and not token.isdigit()
    }
    return {_CALL_ALIASES.get(term, term) for term in stems} if aliases else stems


def _title(chunk: CodeChunk) -> str:
    return f"{chunk.symbol} {PurePosixPath(chunk.relative_path).stem}"


def rank_call_evidence(query: str, candidates: Sequence[CodeChunk]) -> list[CodeChunk]:
    terms = _terms(query, aliases=True)
    ranked: list[tuple[tuple[int, int], CodeChunk]] = []
    for chunk in candidates:
        if chunk.kind not in {"function", "method"} or runtime_weight(chunk.relative_path) < 1:
            continue
        lines = (
            line
            for line in chunk.content.splitlines()
            if _CALL_LINE.search(line)
            and not line.lstrip().startswith(("#", "def ", "async def ", "class "))
        )
        call_match = max((len(terms & _terms(line, aliases=True)) for line in lines), default=0)
        if call_match:
            title_match = len(terms & _terms(_title(chunk), aliases=True))
            coverage = len(terms & _terms(chunk.content, aliases=True))
            ranked.append(((min(call_match, 2) + title_match, coverage), chunk))
    return [chunk for _, chunk in sorted(ranked, key=lambda item: item[0], reverse=True)]


def rank_architecture_evidence(
    query: str, candidates: Sequence[CodeChunk], seeds: Sequence[CodeChunk]
) -> list[CodeChunk]:
    terms = _terms(query)
    seed_files = {chunk.relative_path for chunk in seeds}

    def score(chunk: CodeChunk) -> tuple[bool, int, int]:
        return (
            chunk.relative_path in seed_files,
            len(terms & _terms(chunk.content)),
            len(terms & _terms(_title(chunk))),
        )

    ranked = [
        (score(chunk), chunk) for chunk in candidates if runtime_weight(chunk.relative_path) == 1
    ]
    return [
        chunk
        for relevance, chunk in sorted(ranked, key=lambda item: item[0], reverse=True)
        if relevance[1] or relevance[2]
    ]


def rank_module_evidence(query: str, candidates: Sequence[CodeChunk]) -> list[CodeChunk]:
    terms = _terms(query, aliases=True)
    ranked = []
    for chunk in candidates:
        if chunk.kind not in {"function", "method", "class", "preamble", "module"}:
            continue
        title = len(terms & _terms(_title(chunk), aliases=True))
        body = len(terms & _terms(chunk.content, aliases=True))
        if title + body >= 2:
            ranked.append(((title * 2 + body, title, body), chunk))
    return [chunk for _, chunk in sorted(ranked, key=lambda item: item[0], reverse=True)]


def lexical_module_anchor(
    query: str, lexical: Sequence[CodeChunk], excluded_paths: set[str]
) -> str | None:
    """Pick a file whose complete compound name occurs in the query's terms."""
    terms = _terms(query)
    if len(terms) < 2:
        return None
    matches: dict[str, set[str]] = {}
    for chunk in lexical:
        path = chunk.relative_path
        if path in excluded_paths or path in matches or runtime_weight(path) < 1:
            continue
        name = _terms(PurePosixPath(path).stem)
        if len(name) >= 2 and name <= terms:
            matches[path] = name
    if not matches:
        return None
    anchor = max(matches, key=lambda path: len(matches[path]))
    # Avoid guessing between equally specific files with the same name.
    if sum(name == matches[anchor] for name in matches.values()) > 1:
        return None
    return anchor


def module_evidence_slot(
    first_pass: list[str],
    evidence: Sequence[CodeChunk],
    chunks: dict[str, CodeChunk],
    max_chunks_per_file: int | None,
    protected: set[str],
) -> tuple[list[str], list[str]]:
    if len(first_pass) < 2:
        return first_pass, []
    for candidate in evidence:
        same_file = [
            rank
            for rank, chunk_id in enumerate(first_pass)
            if chunks[chunk_id].relative_path == candidate.relative_path
        ]
        eligible = range(1, len(first_pass))
        if max_chunks_per_file is not None and len(same_file) >= max_chunks_per_file:
            eligible = same_file
        replace_at = next(
            (index for index in reversed(eligible) if index and first_pass[index] not in protected),
            None,
        )
        if replace_at is not None:
            retained = first_pass[:replace_at] + first_pass[replace_at + 1 :]
            return [*retained, candidate.id], [candidate.id]
    return first_pass, []


def reserve_evidence_slots(
    first_pass: list[str],
    evidence: Sequence[CodeChunk],
    chunks: dict[str, CodeChunk],
    *,
    slots: int,
    max_chunks_per_file: int | None,
) -> tuple[list[str], list[str]]:
    """Use only the result tail for additional evidence, preserving file diversity."""
    slots = min(slots, len(first_pass) - 1)
    if slots <= 0 or not evidence:
        return first_pass, []
    prefix = first_pass[:-slots]
    first_pass_ids = set(first_pass)
    result_counts: dict[str, int] = {}
    for chunk_id in prefix:
        path = chunks[chunk_id].relative_path
        result_counts[path] = result_counts.get(path, 0) + 1

    added: list[str] = []
    for chunk in evidence:
        if chunk.id in first_pass_ids:
            continue
        count = result_counts.get(chunk.relative_path, 0)
        if max_chunks_per_file is not None and count >= max_chunks_per_file:
            continue
        added.append(chunk.id)
        result_counts[chunk.relative_path] = count + 1
        if len(added) >= slots:
            break

    if not added:
        return first_pass, []
    retained = []
    for chunk_id in first_pass[-slots:]:
        path = chunks[chunk_id].relative_path
        count = result_counts.get(path, 0)
        if max_chunks_per_file is None or count < max_chunks_per_file:
            retained.append(chunk_id)
            result_counts[path] = count + 1
    return [*prefix, *retained[: slots - len(added)], *added], added


def _test_module_stem(path: str) -> str | None:
    stem = PurePosixPath(path).stem.casefold()
    if stem.startswith("test_") and len(stem) > 5:
        return stem[5:]
    if stem.endswith("_test") and len(stem) > 5:
        return stem[:-5]
    return None


def is_test_path(path: str) -> bool:
    parts = path.casefold().split("/")
    if any(part in {"tests", "test"} for part in parts[:-1]):
        return True
    return _test_module_stem(path) is not None


def wants_runtime_implementation(query: str) -> bool:
    return not bool(_EXPLICIT_NON_RUNTIME.search(query.strip()))


def rank_test_implementation_evidence(
    query: str,
    candidates: Sequence[tuple[CodeChunk, str, str, CodeChunk]],
    *,
    test_rank_by_id: dict[str, int],
) -> list[tuple[str, CodeChunk]]:
    """Rank runtime implementation chunks invoked by top-ranked unit tests."""
    query_terms = _terms(query, aliases=True)
    best_by_chunk: dict[str, tuple[tuple[int, int, int, int], str, CodeChunk]] = {}
    for test_chunk, sym_name, sym_qualified_name, target in candidates:
        if runtime_weight(target.relative_path) < 1.0:
            continue
        if target.kind not in {"function", "method", "class"}:
            continue
        structural = 0
        test_stem = _test_module_stem(test_chunk.relative_path)
        target_stem = PurePosixPath(target.relative_path).stem.casefold()
        if test_stem and (
            target_stem == test_stem
            or target_stem.rstrip("s") == test_stem.rstrip("s")
        ):
            structural += 3
        if "." in sym_qualified_name and sym_qualified_name in test_chunk.content:
            structural += 4
        elif "." in sym_qualified_name:
            owner = sym_qualified_name.split(".", 1)[0]
            if owner in test_chunk.content:
                structural += 3
        elif sym_name in test_chunk.symbol:
            structural += 2
        if structural < 4:
            continue
        overlap = len(query_terms & _terms(f"{_title(target)} {target.content}", aliases=True))
        test_rank = test_rank_by_id.get(test_chunk.id, 99)
        key = (structural, -test_rank, overlap, -target.start_line)
        previous = best_by_chunk.get(target.id)
        if previous is None or key > previous[0]:
            best_by_chunk[target.id] = (key, test_chunk.id, target)
    ordered = sorted(best_by_chunk.values(), key=lambda item: item[0], reverse=True)
    return [(test_id, target) for _, test_id, target in ordered]


def replace_test_with_implementation(
    first_pass: list[str],
    resolved: Sequence[tuple[str, CodeChunk]],
    chunks: dict[str, CodeChunk],
    *,
    max_chunks_per_file: int | None,
    protected: set[str],
    max_replacements: int = 1,
) -> tuple[list[str], list[str]]:
    """Swap a high-confidence runtime implementation in place of its retrieved test chunk."""
    if not first_pass or not resolved or max_replacements < 1:
        return first_pass, []
    result = list(first_pass)
    added: list[str] = []
    file_counts: dict[str, int] = {}
    for chunk_id in result:
        path = chunks[chunk_id].relative_path
        file_counts[path] = file_counts.get(path, 0) + 1

    for test_id, target in resolved:
        if len(added) >= max_replacements:
            break
        if target.id in result:
            continue
        if (
            max_chunks_per_file is not None
            and file_counts.get(target.relative_path, 0) >= max_chunks_per_file
        ):
            continue
        replace_index: int | None = None
        if test_id in result and test_id not in protected:
            replace_index = result.index(test_id)
        else:
            replace_index = next(
                (
                    idx
                    for idx in range(len(result) - 1, -1, -1)
                    if result[idx] not in protected
                    and is_test_path(chunks[result[idx]].relative_path)
                ),
                None,
            )
        if replace_index is None:
            continue
        old_path = chunks[result[replace_index]].relative_path
        file_counts[old_path] = max(0, file_counts.get(old_path, 1) - 1)
        result[replace_index] = target.id
        file_counts[target.relative_path] = file_counts.get(target.relative_path, 0) + 1
        added.append(target.id)
    return result, added
