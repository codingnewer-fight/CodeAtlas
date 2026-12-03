from __future__ import annotations

import ast
import hashlib
import re
from collections.abc import Iterable

from codeatlas.models import CodeChunk
from codeatlas.symbols import ParsedStructure, analyze_source, structural_regions

SYMBOL_PATTERNS = [
    re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)"),
    re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_$][\w$]*)"),
    re.compile(r"^\s*(?:public\s+|private\s+|protected\s+|static\s+|final\s+)*class\s+(\w+)"),
    re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?(\w+)\s*\("),
    re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+(\w+)\s*\("),
    re.compile(r"^\s*(?:def|class)\s+(\w+)"),
    re.compile(r"^\s*[\w:<>,*&\s]+\s+(\w+)\s*\([^;]*\)\s*(?:\{|$)"),
]


def _deduplicate_chunks(chunks: Iterable[CodeChunk]) -> list[CodeChunk]:
    unique: dict[str, CodeChunk] = {}
    for chunk in chunks:
        unique.setdefault(chunk.id, chunk)
    return list(unique.values())


def _chunk_id(path: str, start_line: int, end_line: int, content: str) -> tuple[str, str]:
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    raw = f"{path}:{start_line}:{end_line}:{content_hash}".encode()
    return hashlib.sha256(raw).hexdigest(), content_hash


def _make_chunk(
    *,
    path: str,
    language: str,
    symbol: str,
    kind: str,
    start_line: int,
    lines: list[str],
) -> CodeChunk:
    content = "\n".join(lines).strip("\n")
    end_line = start_line + max(0, len(lines) - 1)
    chunk_id, content_hash = _chunk_id(path, start_line, end_line, content)
    return CodeChunk(
        id=chunk_id,
        relative_path=path,
        language=language,
        symbol=symbol,
        kind=kind,
        start_line=start_line,
        end_line=end_line,
        content=content,
        content_hash=content_hash,
    )


def _windows(
    lines: list[str],
    *,
    path: str,
    language: str,
    symbol: str,
    kind: str,
    base_line: int,
    max_lines: int,
    overlap: int,
) -> Iterable[CodeChunk]:
    if not lines:
        return
    step = max(1, max_lines - overlap)
    for offset in range(0, len(lines), step):
        window = lines[offset : offset + max_lines]
        if not any(line.strip() for line in window):
            continue
        suffix = f"#{offset // step + 1}" if len(lines) > max_lines else ""
        yield _make_chunk(
            path=path,
            language=language,
            symbol=f"{symbol}{suffix}",
            kind=kind,
            start_line=base_line + offset,
            lines=window,
        )
        if offset + max_lines >= len(lines):
            break


def _python_regions(source: str) -> list[tuple[int, int, str, str]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    regions: list[tuple[int, int, str, str]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            regions.append((node.lineno, node.end_lineno or node.lineno, node.name, "function"))
        elif isinstance(node, ast.ClassDef):
            methods = [
                child
                for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            header_end = min(
                (method.lineno - 1 for method in methods),
                default=node.end_lineno or node.lineno,
            )
            regions.append((node.lineno, max(node.lineno, header_end), node.name, "class"))
            for method in methods:
                regions.append(
                    (
                        method.lineno,
                        method.end_lineno or method.lineno,
                        f"{node.name}.{method.name}",
                        "method",
                    )
                )
    return sorted(regions)


def _generic_regions(lines: list[str]) -> list[tuple[int, int, str, str]]:
    starts: list[tuple[int, str]] = []
    for line_number, line in enumerate(lines, start=1):
        for pattern in SYMBOL_PATTERNS:
            match = pattern.match(line)
            if match:
                starts.append((line_number, match.group(1)))
                break
    regions: list[tuple[int, int, str, str]] = []
    for index, (start, symbol) in enumerate(starts):
        end = starts[index + 1][0] - 1 if index + 1 < len(starts) else len(lines)
        regions.append((start, end, symbol, "symbol"))
    return regions


def chunk_source(
    source: str,
    *,
    relative_path: str,
    language: str,
    max_lines: int = 120,
    overlap: int = 20,
    structure: ParsedStructure | None = None,
) -> list[CodeChunk]:
    lines = source.splitlines()
    if language == "python":
        regions = _python_regions(source)
    else:
        if structure is None:
            try:
                structure = analyze_source(source, language)
            except (ImportError, ValueError):
                structure = ParsedStructure(definitions=(), edges=())
        regions = structural_regions(structure) or _generic_regions(lines)
    chunks: list[CodeChunk] = []

    if not regions:
        chunks.extend(
            _windows(
                lines,
                path=relative_path,
                language=language,
                symbol="<module>",
                kind="module",
                base_line=1,
                max_lines=max_lines,
                overlap=overlap,
            )
        )
        return _deduplicate_chunks(chunks)

    first_start = regions[0][0]
    if first_start > 1 and any(line.strip() for line in lines[: first_start - 1]):
        chunks.extend(
            _windows(
                lines[: first_start - 1],
                path=relative_path,
                language=language,
                symbol="<preamble>",
                kind="module",
                base_line=1,
                max_lines=max_lines,
                overlap=overlap,
            )
        )

    for start, end, symbol, kind in regions:
        chunks.extend(
            _windows(
                lines[start - 1 : end],
                path=relative_path,
                language=language,
                symbol=symbol,
                kind=kind,
                base_line=start,
                max_lines=max_lines,
                overlap=overlap,
            )
        )
    return _deduplicate_chunks(chunks)

