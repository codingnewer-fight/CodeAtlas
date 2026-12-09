from __future__ import annotations

import re
from collections.abc import Sequence

from codeatlas.direct_calls import named_call_request
from codeatlas.models import CodeChunk
from codeatlas.text import code_tokens

_CALL_INTENT = re.compile(
    r"调用链|谁调用|调用了谁|哪里调用|哪里触发|被.{0,12}调用|"
    r"\b(?:calls?|caller|callees?|invok(?:e|es|ed|ing)|"
    r"delegat(?:e|es|ed|ing)|hands? off|call sites?|trace)\b",
    re.IGNORECASE,
)
_EXPLICIT_NON_RUNTIME = re.compile(
    r"测试|样例|示例|文档|\b(?:tests?|testing|fixtures?|examples?|samples?|"
    r"docs?|documentation|benchmarks?)\b",
    re.IGNORECASE,
)
_NON_RUNTIME_DIRS = {
    "tests",
    "test",
    "examples",
    "samples",
    "docs",
    "contributing",
    "benchmarks",
}


def prefers_runtime_code(query: str) -> bool:
    query = query.strip()
    return (
        len(query) <= 240
        and bool(_CALL_INTENT.search(query))
        and not _EXPLICIT_NON_RUNTIME.search(query)
    )


def runtime_weight(path: str) -> float:
    directories = path.casefold().split("/")[:-1]
    return 0.4 if _NON_RUNTIME_DIRS.intersection(directories) else 1.0


_SOURCE_CUE = re.compile(r"\b(?:where|how)\s+(?:do|does|did)\s+([\w.]+)", re.I)
_INBOUND = re.compile(r"谁调用|被.{0,12}调用|\b(?:who|what) calls?\b|\bcallers? of\b", re.I)
_SCOPE_NAME = re.compile(r"\b(?:[A-Z][A-Za-z0-9_]*|[A-Za-z_]\w*(?=\.\w+))(?:\.[A-Za-z_]\w*)*")
_CALL_STOP = set(
    "the and to does did which where during normal method function call calls calling chain "
    "invoke invokes invoked invoking trace async asynchronous code from into implementation "
    "inside using before after takes arguments delegates delegate located".split()
)
_READ_CUES = {"读取": ("get", "read", "load"), "获取": ("get", "read", "load")}


def scoped_call_request(query: str, seeds: Sequence[CodeChunk]) -> tuple[str, set[str]] | None:
    """Find a named caller that is already supported by a seed result."""
    if not prefers_runtime_code(query) or _INBOUND.search(query):
        return None
    symbols = [
        seed.symbol.split("#", 1)[0] for seed in seeds if runtime_weight(seed.relative_path) == 1.0
    ]
    cue = _CALL_INTENT.search(query)
    assert cue is not None
    if re.search(r"[\u4e00-\u9fff]", query):
        candidates = _SCOPE_NAME.findall(query)
    else:
        candidates = _SCOPE_NAME.findall(query[: cue.start()])
    match = _SOURCE_CUE.search(query)
    if match and match.start(1) < cue.start():
        candidates.insert(0, match.group(1).rstrip("."))
    explicit = named_call_request(query)
    if explicit:
        candidates.insert(0, explicit[0])
    for name in sorted(dict.fromkeys(candidates), key=lambda item: "." in item, reverse=True):
        if not any(symbol == name or symbol.startswith(name + ".") for symbol in symbols):
            continue
        terms = {
            token
            for token in code_tokens(query)
            if token.isascii() and len(token) >= 3 and token not in _CALL_STOP
        } - set(code_tokens(name))
        if explicit and name == explicit[0]:
            terms.update(code_tokens(explicit[1]))
        for cue, aliases in _READ_CUES.items():
            if cue in query:
                terms.update(aliases)
        if terms:
            return name, terms
    return None
