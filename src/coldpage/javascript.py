"""Structural outlines for JavaScript, TypeScript and JSX/TSX."""

from functools import lru_cache

import tree_sitter_javascript as js
import tree_sitter_typescript as ts
from tree_sitter import Language, Parser

from .outline import Scope, join_guard, short


@lru_cache(maxsize=3)
def language(kind):
    return Language(
        {"js": js.language, "ts": ts.language_typescript, "tsx": ts.language_tsx}[kind]()
    )


def _first_error_line(node):
    if node.type == "ERROR" or node.is_missing:
        return node.start_point.row + 1
    for child in node.children:
        if child.has_error or child.is_missing:
            line = _first_error_line(child)
            if line is not None:
                return line
    return node.start_point.row + 1


def javascript_scopes(path, source, kind):
    parser = Parser(language(kind))
    tree = parser.parse(source)
    scopes = [Scope(path)]

    def text(node):
        return " ".join(source[node.start_byte : node.end_byte].decode("utf-8").split())

    def symbol(node, signature, parent="", is_container=False):
        child = Scope(path, f"L{node.start_point.row + 1} {short(' '.join(signature.split()))}")
        name = node.child_by_field_name("name")
        raw_name = text(name) if name else ""
        child.symbol = f"{parent}.{raw_name}" if parent and raw_name else raw_name
        child.is_container = is_container
        start = node.parent if node.parent and node.parent.type == "export_statement" else node
        child.ranges = ((start.start_point.row + 1, node.end_point.row + 1),)
        scopes.append(child)
        return child

    def visit(node, scope, parent="", guard=""):
        typ = node.type
        if typ in ("comment", "hash_bang_line"):
            return
        if typ in (
            "program",
            "statement_block",
            "class_body",
            "export_statement",
            "ambient_declaration",
            "else_clause",
            "interface_body",
            "enum_body",
            "switch_body",
        ):
            for child in node.named_children:
                visit(child, scope, parent, guard)
            return
        if typ == "type_alias_declaration":
            symbol(node, text(node), parent)
            return
        body = node.child_by_field_name("body")
        if (
            typ
            in (
                "function_declaration",
                "generator_function_declaration",
                "class_declaration",
                "abstract_class_declaration",
                "method_definition",
                "interface_declaration",
                "enum_declaration",
            )
            and body
        ):
            is_container = typ in (
                "class_declaration",
                "abstract_class_declaration",
                "interface_declaration",
                "enum_declaration",
            )
            signature = source[node.start_byte : body.start_byte].decode().strip()
            child = symbol(node, signature, parent, is_container=is_container)
            visit(body, child, child.symbol or parent)
            return
        if typ in ("lexical_declaration", "variable_declaration"):
            for child in node.named_children:
                visit(child, scope, parent, guard)
            return
        if typ == "variable_declarator":
            value = node.child_by_field_name("value")
            if value and value.type in (
                "arrow_function",
                "function_expression",
                "generator_function",
            ):
                body = value.child_by_field_name("body")
                if body:
                    head = source[node.start_byte : body.start_byte].decode().strip()
                    child = symbol(node, head, parent)
                    visit(body, child, child.symbol or parent)
                    return
        if typ == "if_statement":
            cond = node.child_by_field_name("condition")
            for field in ("consequence", "alternative"):
                branch = node.child_by_field_name(field)
                if branch:
                    branch_guard = ("else " if field == "alternative" else "") + text(cond)
                    visit(branch, scope, parent, join_guard(guard, branch_guard))
            return
        if typ == "switch_statement":
            value = node.child_by_field_name("value")
            switch_body = node.child_by_field_name("body")
            if switch_body:
                prefix = f"switch {text(value)} " if value else "switch "
                for clause in switch_body.named_children:
                    if clause.type == "switch_case":
                        val = clause.child_by_field_name("value")
                        case_guard = join_guard(
                            guard, prefix + f"case {text(val)}" if val else prefix + "case"
                        )
                        for child in clause.named_children:
                            if child != val:
                                visit(child, scope, parent, case_guard)
                    elif clause.type == "switch_default":
                        case_guard = join_guard(guard, prefix + "default")
                        for child in clause.named_children:
                            visit(child, scope, parent, case_guard)
            return
        if body and typ in (
            "for_statement",
            "for_in_statement",
            "while_statement",
            "catch_clause",
            "do_statement",
            "finally_clause",
        ):
            context = source[node.start_byte : body.start_byte].decode().strip()
            visit(body, scope, parent, join_guard(guard, context or typ))
            return
        if typ == "try_statement":
            for child in node.named_children:
                visit(child, scope, parent, guard)
            return
        weight = (
            1
            + (typ in ("return_statement", "throw_statement"))
            + (typ == "variable_declarator" and scope is scopes[0])
        )
        scope.add(node.start_point.row + 1, text(node), weight, guard)

    if tree.root_node.has_error:
        error = SyntaxError("syntax error")
        error.lineno = _first_error_line(tree.root_node)
        raise error
    visit(tree.root_node, scopes[0])
    return scopes
