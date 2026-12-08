from __future__ import annotations

import re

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
