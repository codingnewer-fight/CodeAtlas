from codeatlas.chunking import chunk_source
from codeatlas.models import SymbolDefinition
from codeatlas.symbols import ParsedStructure


def test_python_chunking_preserves_symbols_and_lines() -> None:
    source = '''"""module docs"""

class Greeter:
    def hello(self, name: str) -> str:
        return f"hello {name}"

def add(left: int, right: int) -> int:
    return left + right
'''
    chunks = chunk_source(source, relative_path="src/sample.py", language="python")
    symbols = {chunk.symbol for chunk in chunks}
    assert "Greeter.hello" in symbols
    assert "add" in symbols
    hello = next(chunk for chunk in chunks if chunk.symbol == "Greeter.hello")
    assert hello.start_line == 4
    assert "return f" in hello.content


def test_chunking_deduplicates_identical_structural_regions() -> None:
    definition = SymbolDefinition(
        name="run",
        qualified_name="run",
        kind="function",
        start_line=1,
        end_line=1,
    )
    structure = ParsedStructure(definitions=(definition, definition), edges=())

    chunks = chunk_source(
        "function run() { return 1; }\n",
        relative_path="generated.js",
        language="javascript",
        structure=structure,
    )

    assert len(chunks) == 1
    assert chunks[0].symbol == "run"

