from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from typing import Any

from tree_sitter import Language, Node, Parser

from codeatlas.models import SymbolDefinition, SymbolEdge

IDENTIFIER_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")

DEFINITION_TYPES: dict[str, dict[str, str]] = {
    "python": {
        "class_definition": "class",
        "function_definition": "function",
    },
    "javascript": {
        "class_declaration": "class",
        "function_declaration": "function",
        "method_definition": "method",
        "generator_function_declaration": "function",
    },
    "typescript": {
        "class_declaration": "class",
        "interface_declaration": "interface",
        "function_declaration": "function",
        "method_definition": "method",
        "method_signature": "method",
        "type_alias_declaration": "type",
    },
    "java": {
        "class_declaration": "class",
        "interface_declaration": "interface",
        "enum_declaration": "enum",
        "method_declaration": "method",
        "constructor_declaration": "constructor",
    },
    "go": {
        "function_declaration": "function",
        "method_declaration": "method",
        "type_spec": "type",
    },
    "rust": {
        "function_item": "function",
        "struct_item": "struct",
        "enum_item": "enum",
        "trait_item": "trait",
        "impl_item": "impl",
    },
    "c": {
        "function_definition": "function",
        "struct_specifier": "struct",
        "enum_specifier": "enum",
    },
    "cpp": {
        "function_definition": "function",
        "class_specifier": "class",
        "struct_specifier": "struct",
        "enum_specifier": "enum",
    },
}

CALL_TYPES = {
    "call",
    "call_expression",
    "method_invocation",
}

IMPORT_TYPES = {
    "import_declaration",
    "import_from_statement",
    "import_spec",
    "import_statement",
    "preproc_include",
    "use_declaration",
}

CONTAINER_KINDS = {"class", "enum", "impl", "interface", "struct", "trait", "type"}


@dataclass(slots=True, frozen=True)
class ParsedStructure:
    definitions: tuple[SymbolDefinition, ...]
    edges: tuple[SymbolEdge, ...]
    has_errors: bool = False


def _unique_definitions(
    definitions: list[SymbolDefinition],
) -> tuple[SymbolDefinition, ...]:
    unique: dict[tuple[str, int], SymbolDefinition] = {}
    for definition in definitions:
        unique.setdefault(
            (definition.qualified_name, definition.start_line),
            definition,
        )
    return tuple(unique.values())


def _unique_edges(edges: list[SymbolEdge]) -> tuple[SymbolEdge, ...]:
    return tuple(dict.fromkeys(edges))


def _language_capsule(language: str) -> Any:
    if language == "python":
        import tree_sitter_python

        return tree_sitter_python.language()
    if language == "javascript":
        import tree_sitter_javascript

        return tree_sitter_javascript.language()
    if language == "typescript":
        import tree_sitter_typescript

        return tree_sitter_typescript.language_typescript()
    if language == "java":
        import tree_sitter_java

        return tree_sitter_java.language()
    if language == "go":
        import tree_sitter_go

        return tree_sitter_go.language()
    if language == "rust":
        import tree_sitter_rust

        return tree_sitter_rust.language()
    if language == "c":
        import tree_sitter_c

        return tree_sitter_c.language()
    if language == "cpp":
        import tree_sitter_cpp

        return tree_sitter_cpp.language()
    raise ValueError(f"Tree-sitter language is not configured: {language}")


@cache
def parser_for(language: str) -> Parser:
    return Parser(Language(_language_capsule(language)))


def _text(node: Node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _first_identifier(node: Node | None) -> Node | None:
    if node is None:
        return None
    if node.type in {"field_identifier", "identifier", "namespace_identifier", "type_identifier"}:
        return node
    for child in node.named_children:
        found = _first_identifier(child)
        if found is not None:
            return found
    return None


def _definition_name(node: Node, source: bytes) -> str:
    name_node = node.child_by_field_name("name")
    if name_node is None:
        name_node = _first_identifier(node.child_by_field_name("declarator"))
    if name_node is None:
        name_node = _first_identifier(node)
    return _text(name_node, source) if name_node is not None else "<anonymous>"


def _target_name(node: Node, source: bytes) -> str:
    target = node.child_by_field_name("name") or node.child_by_field_name("function")
    raw = _text(target, source) if target is not None else _text(node, source)
    identifiers = IDENTIFIER_RE.findall(raw)
    return identifiers[-1] if identifiers else raw[:120]


def analyze_source(source_text: str, language: str) -> ParsedStructure:
    if language not in DEFINITION_TYPES:
        return ParsedStructure(definitions=(), edges=())
    source = source_text.encode("utf-8")
    tree = parser_for(language).parse(source)
    definitions: list[SymbolDefinition] = []
    edges: list[SymbolEdge] = []

    def visit(node: Node, containers: tuple[str, ...], current_symbol: str) -> None:
        kind = DEFINITION_TYPES[language].get(node.type)
        next_containers = containers
        next_symbol = current_symbol
        if kind is not None:
            name = _definition_name(node, source)
            qualified = ".".join((*containers, name)) if containers else name
            definitions.append(
                SymbolDefinition(
                    name=name,
                    qualified_name=qualified,
                    kind=kind,
                    start_line=node.start_point.row + 1,
                    end_line=node.end_point.row + 1,
                )
            )
            next_symbol = qualified
            if kind in CONTAINER_KINDS:
                next_containers = (*containers, name)

        if node.type in CALL_TYPES:
            target_name = _target_name(node, source)
            if target_name:
                edges.append(
                    SymbolEdge(
                        source_qualified_name=current_symbol,
                        target_name=target_name,
                        kind="call",
                        line=node.start_point.row + 1,
                    )
                )
        elif node.type in IMPORT_TYPES:
            target = _text(node, source).strip().replace("\n", " ")[:240]
            edges.append(
                SymbolEdge(
                    source_qualified_name=current_symbol,
                    target_name=target,
                    kind="import",
                    line=node.start_point.row + 1,
                )
            )

        for child in node.named_children:
            visit(child, next_containers, next_symbol)

    visit(tree.root_node, (), "<module>")
    return ParsedStructure(
        definitions=_unique_definitions(definitions),
        edges=_unique_edges(edges),
        has_errors=tree.root_node.has_error,
    )


def structural_regions(structure: ParsedStructure) -> list[tuple[int, int, str, str]]:
    regions: list[tuple[int, int, str, str]] = []
    definitions = sorted(structure.definitions, key=lambda item: (item.start_line, item.end_line))
    for definition in definitions:
        end_line = definition.end_line
        if definition.kind in CONTAINER_KINDS:
            nested_starts = [
                other.start_line
                for other in definitions
                if other.start_line > definition.start_line
                and other.end_line <= definition.end_line
            ]
            if nested_starts:
                end_line = max(definition.start_line, min(nested_starts) - 1)
        regions.append(
            (
                definition.start_line,
                end_line,
                definition.qualified_name,
                definition.kind,
            )
        )
    return regions
