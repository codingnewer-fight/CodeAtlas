from codeatlas.symbols import analyze_source, structural_regions


def test_javascript_symbols_calls_and_structural_regions() -> None:
    source = """
class AuthService {
  refresh(token) {
    return loadToken(token);
  }
}

function loadToken(token) {
  return token;
}
""".strip()
    structure = analyze_source(source, "javascript")
    names = {definition.qualified_name for definition in structure.definitions}
    assert "AuthService" in names
    assert "AuthService.refresh" in names
    assert "loadToken" in names
    assert any(
        edge.source_qualified_name == "AuthService.refresh"
        and edge.target_name == "loadToken"
        and edge.kind == "call"
        for edge in structure.edges
    )
    regions = structural_regions(structure)
    assert any(symbol == "AuthService.refresh" for _, _, symbol, _ in regions)


def test_typescript_and_java_are_supported() -> None:
    typescript = "export function parseUser(id: string) { return loadUser(id); }"
    java = "class UserService { User loadUser(String id) { return find(id); } }"
    ts_structure = analyze_source(typescript, "typescript")
    java_structure = analyze_source(java, "java")
    assert any(definition.name == "parseUser" for definition in ts_structure.definitions)
    assert any(definition.name == "loadUser" for definition in java_structure.definitions)


def test_structure_output_has_unique_database_identities() -> None:
    structure = analyze_source(
        "function run() { return helper(); }\n",
        "javascript",
    )

    definition_keys = {
        (definition.qualified_name, definition.start_line)
        for definition in structure.definitions
    }
    assert len(definition_keys) == len(structure.definitions)
    assert len(set(structure.edges)) == len(structure.edges)

