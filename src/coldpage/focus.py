"""Select contiguous verbatim source passages for an issue or symbol within a packet budget."""

import json
import math
import re
from collections import Counter

WORDS = re.compile(r"[^\W_]+", re.UNICODE)
SPLIT = re.compile(r"(?<=[a-z])(?=[A-Z0-9])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[0-9])(?=[A-Za-z])")
IDENT = re.compile(r"\b[A-Za-z_][A-Za-z0-9_.]*\b")
DECL_PREFIX = re.compile(
    r"^(?:async\s+def|def|class|async\s+function|function|interface|type|enum|const|let|var)\s+"
)
STOP = frozenset(
    "a an and are as at be by for from in is it not of on or that the this to when with should".split()
)


def _stem(word):
    if len(word) <= 3:
        return word
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 5 and word.endswith("ing"):
        root = word[:-3]
        if len(root) >= 3 and root[-1] == root[-2]:
            root = root[:-1]
        return root
    if len(word) > 4 and word.endswith("ed"):
        root = word[:-2]
        if len(root) >= 3 and root[-1] == root[-2]:
            root = root[:-1]
        return root
    if len(word) > 4 and word.endswith(("ches", "shes", "xes", "zes", "ses")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    if len(word) > 4 and word.endswith("e"):
        return word[:-1]
    return word


def terms(text):
    out = set()
    for token in WORDS.findall(SPLIT.sub(" ", text)):
        low = token.lower()
        if low in STOP:
            continue
        out.add(low)
        stemmed = _stem(low)
        if stemmed not in STOP:
            out.add(stemmed)
    return out


def _normalize_symbol_query(query):
    text = query.strip()
    text = DECL_PREFIX.sub("", text).strip()
    text = re.sub(r"\(.*\)\s*:?$", "", text).rstrip(":").strip()
    return text


def _scope_lines(scope, source):
    lines = []
    for start, end in scope.ranges:
        hi = min(end, len(source))
        for n in range(max(1, start), hi + 1):
            lines.append((scope.path, n))
    return lines


def _render(header, sources, selected):
    out = [header]
    last_path, last_line = None, -1
    for path, line in sorted(selected):
        if path != last_path:
            out.append("FILE " + json.dumps(path, ensure_ascii=False))
        if path != last_path or line != last_line + 1:
            out.append(f"L{line}")
        out.append(sources[path][line - 1])
        last_path, last_line = path, line
    return "\n".join(out) + "\n"


def _exact_symbol_matches(scopes, sources, query):
    name = _normalize_symbol_query(query)
    if not name or any(ch.isspace() for ch in name):
        return []
    matches = [
        s
        for s in scopes
        if s.symbol
        and s.path in sources
        and name in (s.symbol, s.symbol.rsplit(".", 1)[-1])
    ]
    if not matches:
        low = name.lower()
        matches = [
            s
            for s in scopes
            if s.symbol
            and s.path in sources
            and low in (s.symbol.lower(), s.symbol.rsplit(".", 1)[-1].lower())
        ]
    non_stubs = [s for s in matches if not s.is_stub]
    return non_stubs or matches


def focused_packet(scopes, sources, query, measure, budget, header):
    # An unambiguous symbol may fit in full. Preserve its implementation, including
    # intervening blank lines, so a caller can use the text for an exact replacement.
    exact_matches = _exact_symbol_matches(scopes, sources, query)
    if len(exact_matches) == 1:
        scope = exact_matches[0]
        exact = _render(header, sources, _scope_lines(scope, sources[scope.path]))
        if measure(exact) <= budget:
            return exact

    wanted = terms(query)
    if not wanted:
        raise ValueError("Focus needs a symbol or descriptive words")

    query_idents = set(IDENT.findall(query))
    query_idents_low = {ident.lower() for ident in query_idents}
    exact_ids = {id(s) for s in exact_matches}

    # Count scopes containing each normalized query term for IDF weighting.
    matches = []
    frequency = Counter()
    for scope in scopes:
        if scope.path not in sources:
            continue
        heading = scope.header.partition(" ")[2]
        declaration = heading.split("(", 1)[0]
        names = terms(declaration) & wanted
        path_words = terms(scope.path) & wanted
        rows = [
            (int(t.split(" ", 1)[0][1:]), terms(t.partition(" ")[2]) & wanted)
            for t, _ in scope.rows
        ]
        present = path_words | names | (terms(heading) & wanted)
        for _, words in rows:
            present.update(words)
        frequency.update(present)
        if present or id(scope) in exact_ids:
            matches.append((scope, names, path_words, rows, present))

    weights = {w: math.log1p(len(scopes) / n) for w, n in frequency.items()}

    def weight(words):
        return sum(weights[w] for w in words if w in weights)

    # Identify classes/containers explicitly named in the query so their methods get a boost.
    mentioned_containers = set()
    for scope in scopes:
        if scope.is_container and scope.symbol:
            short_sym = scope.symbol.rsplit(".", 1)[-1]
            if short_sym in query_idents or short_sym.lower() in query_idents_low:
                mentioned_containers.add((scope.path, scope.symbol))

    scored_scopes = []
    for scope, names, path_words, rows, present in matches:
        stub_scale = 0.2 if scope.is_stub else 1.0
        short_sym = scope.symbol.rsplit(".", 1)[-1] if scope.symbol else ""
        parent_sym = scope.symbol.rsplit(".", 1)[0] if "." in scope.symbol else ""

        symbol_boost = 0.0
        if id(scope) in exact_ids:
            symbol_boost += 20.0
        elif short_sym and (short_sym in query_idents or short_sym.lower() in query_idents_low):
            symbol_boost += 12.0 if not scope.is_container else 4.0
        if parent_sym and (scope.path, parent_sym) in mentioned_containers:
            symbol_boost += 6.0

        decl_score = 3.0 * weight(names)
        path_score = 0.2 * weight(path_words)
        body_score = sum(weight(words) for _, words in rows if words)
        coverage = 0.5 * weight(present)
        total = stub_scale * (symbol_boost + decl_score + path_score + coverage + min(body_score, 8.0))
        if scope.is_container:
            total *= 0.45
        if total > 0:
            scored_scopes.append((total, scope, names, path_words, rows, present, stub_scale))

    scored_scopes.sort(key=lambda item: (-item[0], item[1].path, item[1].header))

    note = (
        "\nExact source ranges follow; gaps omit lines."
        if scored_scopes
        else "\nNo matching source terms."
    )
    full_header = header + note
    if measure(full_header + "\n") > budget:
        raise ValueError("Budget is too small for the outline header")
    if not scored_scopes:
        return full_header + "\n"

    selected = set()
    current = full_header + "\n"

    def try_add(keys):
        nonlocal current
        new_keys = [k for k in keys if k not in selected]
        if not new_keys:
            return True
        trial_set = selected | set(new_keys)
        rendered = _render(full_header, sources, trial_set)
        if measure(rendered) <= budget:
            selected.update(new_keys)
            current = rendered
            return True
        return False

    def fallback_lines_for_scope(scope, names, path_words, rows, present):
        lines = sources[scope.path]
        allowed = None
        if scope.ranges:
            allowed = {n for _, n in _scope_lines(scope, lines)}
        context = 3.0 * weight(names) + 0.2 * weight(path_words)
        relevance = 0.2 * weight(present)
        anchors = [(line, weight(words)) for line, words in rows if words or context]
        if scope.header.startswith("L"):
            anchors.append((int(scope.header.partition(" ")[0][1:]), weight(names) + 1.0))
        priorities = {}
        for line, direct in anchors:
            for offset in (0, -1, 1, -2, 2):
                n = line + offset
                if 1 <= n <= len(lines) and lines[n - 1].strip():
                    if allowed is not None and n not in allowed:
                        continue
                    key = (scope.path, n)
                    score = (direct + context + relevance) / (1 + 0.3 * abs(offset))
                    priorities[key] = max(score, priorities.get(key, 0.0))
        # Prioritize signature lines first if inside a symbol, then ranked lines.
        ordered = sorted(priorities, key=lambda key: (-priorities[key], key))[:80]
        misses = 0
        for key in ordered:
            if try_add([key]):
                misses = 0
            else:
                misses += 1
                if misses >= 8:
                    break

    # Pass 1: pack top matching non-container symbols contiguously so the caller can edit directly.
    # If a top-tier symbol exceeds the budget, immediately extract its best contiguous lines
    # before lower-ranked symbols consume the budget.
    top_score = scored_scopes[0][0]
    remaining_fallbacks = []
    packed_symbols = set()
    for score, scope, names, path_words, rows, present, _ in scored_scopes[:24]:
        if scope.is_stub and scope.symbol and scope.symbol in packed_symbols:
            continue
        if scope.symbol and scope.ranges and not scope.is_container:
            keys = _scope_lines(scope, sources[scope.path])
            if try_add(keys):
                packed_symbols.add(scope.symbol)
            else:
                if score >= 0.7 * top_score:
                    fallback_lines_for_scope(scope, names, path_words, rows, present)
                else:
                    remaining_fallbacks.append((scope, names, path_words, rows, present))
        else:
            remaining_fallbacks.append((scope, names, path_words, rows, present))

    # Pass 2: if nothing fit whole yet, or if a high-scoring scope was skipped,
    # backfill meaningful lines from remaining matched scopes (avoiding tiny orphan fragments).
    for scope, names, path_words, rows, present in remaining_fallbacks[:6]:
        if scope.is_stub and scope.symbol and scope.symbol in packed_symbols:
            continue
        if selected and len(scope.rows) == 0 and scope.is_container:
            continue
        snap_selected = selected.copy()
        snap_current = current
        fallback_lines_for_scope(scope, names, path_words, rows, present)
        added = selected - snap_selected
        if snap_selected and len(added) == 1:
            only_path, only_line = next(iter(added))
            if len(sources[only_path][only_line - 1].strip()) < 24:
                selected = snap_selected
                current = snap_current

    return current
