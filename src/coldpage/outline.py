"""Rank declarations and guarded statements, then fit the rendered text to a budget."""

import ast
import json
import math
from dataclasses import dataclass, field


def short(text, limit=260):
    return text if len(text) <= limit else text[: limit * 2 // 3] + " … " + text[-limit // 4 :]


def join_guard(outer, inner):
    if not outer:
        return inner
    if not inner:
        return outer
    return f"{outer} & {inner}"


@dataclass
class Scope:
    path: str
    header: str = ""
    rows: list[tuple[str, int]] = field(default_factory=list)

    symbol: str = ""
    # Inclusive source ranges allow exact symbol reads with standalone docstrings elided.
    ranges: tuple[tuple[int, int], ...] = ()
    is_stub: bool = False
    is_container: bool = False

    def add(self, line, text, weight, guard=""):
        context = f"[{short(guard, 80)}] " if guard else ""
        self.rows.append((f"L{line} {context}{short(text)}", weight + bool(guard)))


def python_scopes(path, source):
    tree = ast.parse(source, filename=path)
    scopes = [Scope(path)]

    def visit(nodes, scope, parent="", guard=""):
        for node in nodes:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = (parent + "." if parent else "") + node.name
                if isinstance(node, ast.ClassDef):
                    bases = ", ".join(ast.unparse(b) for b in node.bases)
                    head = f"class {name}" + (f"({bases})" if bases else "")
                else:
                    head = (
                        "async " if isinstance(node, ast.AsyncFunctionDef) else ""
                    ) + f"def {name}({ast.unparse(node.args)})"
                    if node.returns:
                        head += " -> " + ast.unparse(node.returns)
                child = Scope(path, f"L{node.lineno} {short(head)}")
                child.symbol = name
                child.is_container = isinstance(node, ast.ClassDef)
                start = min((d.lineno for d in node.decorator_list), default=node.lineno)
                first = node.body[0]
                child.ranges = ((start, node.end_lineno),)
                if (
                    ast.get_docstring(node, clean=False) is not None
                    and first.lineno > node.lineno
                    and (len(node.body) == 1 or node.body[1].lineno > first.end_lineno)
                ):
                    child.ranges = (
                        (start, first.lineno - 1),
                        (first.end_lineno + 1, node.end_lineno),
                    )
                scopes.append(child)
                visit(node.body, child, name)
            elif isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                if isinstance(node, (ast.For, ast.AsyncFor)):
                    cond = f"for {ast.unparse(node.target)} in {ast.unparse(node.iter)}"
                else:
                    cond = ast.unparse(node.test)
                visit(node.body, scope, parent, join_guard(guard, cond))
                visit(node.orelse, scope, parent, join_guard(guard, "else " + cond))
            elif isinstance(node, (ast.Try, ast.TryStar)):
                visit(node.body, scope, parent, guard)
                for handler in node.handlers:
                    visit(
                        handler.body,
                        scope,
                        parent,
                        join_guard(
                            guard, "except " + (ast.unparse(handler.type) if handler.type else "*")
                        ),
                    )
                visit(node.orelse, scope, parent, join_guard(guard, "try/else"))
                visit(node.finalbody, scope, parent, join_guard(guard, "finally"))
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                visit(
                    node.body,
                    scope,
                    parent,
                    join_guard(guard, "with " + ", ".join(ast.unparse(i) for i in node.items)),
                )
            elif isinstance(node, ast.Match):
                for case in node.cases:
                    cond = "case " + ast.unparse(case.pattern)
                    if case.guard:
                        cond += " if " + ast.unparse(case.guard)
                    visit(case.body, scope, parent, join_guard(guard, cond))
            elif (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue
            elif not isinstance(node, (ast.Pass, ast.Global, ast.Nonlocal)):
                weight = 1 + isinstance(node, (ast.Return, ast.Raise))
                if isinstance(node, ast.Expr) and isinstance(
                    node.value, (ast.Yield, ast.YieldFrom)
                ):
                    weight += 1
                has_signal = any(
                    (isinstance(n, ast.Constant) and type(n.value) in (float, int))
                    or isinstance(n, ast.JoinedStr)
                    or (
                        isinstance(n, ast.BinOp)
                        and isinstance(n.op, ast.Mod)
                        and isinstance(n.left, ast.Constant)
                        and isinstance(n.left.value, str)
                    )
                    or (
                        isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Attribute)
                        and n.func.attr == "format"
                        and isinstance(n.func.value, ast.Constant)
                        and isinstance(n.func.value.value, str)
                    )
                    for n in ast.walk(node)
                )
                weight += has_signal
                if not parent and isinstance(node, (ast.Assign, ast.AnnAssign)):
                    weight += 2
                scope.add(node.lineno, ast.unparse(node), weight, guard)

    visit(tree.body, scopes[0])
    return scopes


def render(scopes, measure, budget, header):
    ranked = []
    scope_numbers = {}
    for i, scope in enumerate(scopes):
        ordinal = scope_numbers.get(scope.path, 0)
        scope_numbers[scope.path] = ordinal + 1
        # Share declaration space across files when the whole tree won't fit;
        # keep .pyi stubs behind implementations when both exist.
        decl_tier = -1 if scope.is_stub else -2
        ranked.append((decl_tier, ordinal, i, -1))
        order = sorted(range(len(scope.rows)), key=lambda j: -scope.rows[j][1])
        stub_scale = 4.0 if scope.is_stub else 1.0
        for rank, j in enumerate(order, 1):
            priority = stub_scale * rank / math.sqrt(len(order)) / scope.rows[j][1]
            ranked.append((priority, 0, i, j))
    ranked.sort()

    def materialize(n):
        selected = {}
        for _, _, sid, row in ranked[:n]:
            selected.setdefault(sid, []).append(row)
        lines = [header]
        path = None
        for sid in sorted(selected):
            scope = scopes[sid]
            if path != scope.path:
                path = scope.path
                lines.append("FILE " + json.dumps(path, ensure_ascii=False))
            if scope.header:
                lines.append(scope.header)
            lines.extend(scope.rows[j][0] for j in sorted(selected[sid]) if j >= 0)
        return "\n".join(lines) + "\n"

    return fit_packet(materialize, len(ranked), measure, budget)


def fit_packet(packet, count, measure, budget):
    if measure(packet(0)) > budget:
        raise ValueError("Budget is too small for the outline header")
    lo, hi = 0, count
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if measure(packet(mid)) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return packet(lo)
