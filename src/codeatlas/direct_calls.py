from __future__ import annotations

import ast
import re
import textwrap
from collections.abc import Iterator, Sequence

from codeatlas.models import SearchHit

_NAME = r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"
_QUESTION = re.compile(
    rf"where (?:does|do) (?P<caller>`?{_NAME}`?) "
    rf"(?:call|invoke) (?P<target>`?{_NAME}`?)(?:\(\))?"
    r"(?: to [A-Za-z][\w -]{0,75})?\??",
    re.IGNORECASE,
)
_COMPOUND = re.compile(r"\b(?:and|or|then|also|when|while|why|before|after)\b", re.I)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _calls_in_body(function: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[ast.Call]:
    stack: list[ast.AST] = list(reversed(function.body))
    while stack:
        node = stack.pop()
        if isinstance(node, (*_FUNCTIONS, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Call):
            yield node
        stack.extend(reversed(list(ast.iter_child_nodes(node))))


def _callee(node: ast.AST) -> str | None:
    names = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        names.append(node.id)
        return ".".join(reversed(names))
    return None


def named_call_request(question: str) -> tuple[str, str] | None:
    question = question.strip()
    match = _QUESTION.fullmatch(question)
    if match is None or _COMPOUND.search(question) or len(question) > 200:
        return None
    return match["caller"].strip("`"), match["target"].strip("`")


def direct_call_evidence(
    question: str, hits: Sequence[SearchHit]
) -> list[tuple[SearchHit, str, str]]:
    """Find syntactic calls inside the named Python caller's indexed method body."""
    request = named_call_request(question)
    if request is None:
        return []
    caller, target = request
    result = []
    for hit in hits:
        if hit.scoped_call_rank is None or hit.chunk.language != "python":
            continue
        symbol = hit.chunk.symbol.partition("#")[0]
        if not (symbol == caller or symbol.startswith(caller + ".")):
            continue
        try:
            program = ast.parse(textwrap.dedent(hit.chunk.content))
        except (SyntaxError, ValueError):
            continue
        if len(program.body) != 1 or not isinstance(program.body[0], _FUNCTIONS):
            continue
        function = program.body[0]
        if function.name != symbol.rsplit(".", 1)[-1]:
            continue
        matches = {
            name
            for call in _calls_in_body(function)
            if (name := _callee(call.func)) is not None
            and (name == target or name.endswith("." + target))
        }
        for name in sorted(matches):
            result.append((hit, symbol, name))
    return result
