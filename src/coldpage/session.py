"""Deterministic, context-replacing session compactor for long-horizon coding chats."""

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from .javascript import javascript_scopes
from .outline import python_scopes, render

# Default heuristic calibrated for code-heavy prompts when no HF tokenizer is supplied.
DEFAULT_BYTES_PER_TOKEN = 3.5
# Message fields that carry a model's thinking. Servers differ: llama.cpp/vLLM use reasoning_content,
# OpenRouter-style clients (Hermes among them) send reasoning, Ollama uses thinking. Splash accepts
# reasoning as a fallback for reasoning_content, so all three reach the prompt and must be counted and stripped.
REASONING_KEYS = ("thinking", "reasoning_content", "reasoning")
LEDGER_MARKER = "[FRONTIER SESSION LEDGER — compacted earlier turns]"

FILE_LINE_RE = re.compile(r"(?m)^(\d+):\s(.*)$")
PATH_HINT_RE = re.compile(
    r"(?:FILE\s+\"([^\"]+)\"|path[\"']?\s*[:=]\s*[\"']([^\"']+)[\"']|([A-Za-z0-9_./-]+\.(?:py|pyi|js|jsx|ts|tsx|mjs|cjs|mts|cts)))"
)
EDIT_PATH_RE = re.compile(r"\"path\"\s*:\s*\"([^\"]+)\"")
TEST_FAIL_RE = re.compile(
    r"(?m)^(?:FAILED\s+.*|ERROR\s+.*|E\s+.*|.*AssertionError.*|.*Error:.*|\d+\s+failed.*)$"
)
REVISION_WORD_RE = re.compile(
    r"\b(now|instead|changed|replaced|moved|switched|updated|actually|nevermind|override)\b",
    re.I,
)
WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
STOP_WORDS = frozenset(
    "a an and are as at be by for from has have in is it of on or that the to was were will with".split()
)


def content_to_text(content) -> str:
    """Flatten str or OpenAI multimodal list content into searchable text without base64 bloat."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, str):
                chunks.append(part)
            elif isinstance(part, dict):
                ptype = part.get("type", "")
                if ptype in ("text", "input_text", "output_text") and isinstance(part.get("text"), str):
                    chunks.append(part["text"])
                elif ptype in ("image_url", "input_image", "image"):
                    chunks.append("[image]")
                elif ptype in ("input_audio", "audio"):
                    chunks.append("[audio]")
                elif isinstance(part.get("text"), str):
                    chunks.append(part["text"])
        return "\n".join(chunks)
    return str(content)


def _count_media_parts(content) -> int:
    if not isinstance(content, list):
        return 0
    return sum(
        1
        for part in content
        if isinstance(part, dict) and part.get("type") in ("image_url", "input_image", "image", "input_audio", "audio")
    )


def estimate_tokens(text, bytes_per_token=DEFAULT_BYTES_PER_TOKEN):
    if not text:
        return 0
    if not isinstance(text, str):
        text = content_to_text(text)
    return max(1, int(len(text.encode("utf-8")) / bytes_per_token) + 1)


def _message_text_size(msg):
    parts = [str(msg.get("role", "")), content_to_text(msg.get("content"))]
    for key in REASONING_KEYS:
        if msg.get(key):
            parts.append(str(msg[key]))
    if msg.get("tool_calls"):
        parts.append(json.dumps(msg["tool_calls"], ensure_ascii=False))
    return "\n".join(parts)


def estimate_request_tokens(messages, tools=None, measure=None, bytes_per_token=DEFAULT_BYTES_PER_TOKEN):
    count_fn = measure or (lambda s: estimate_tokens(s, bytes_per_token))
    total = 0
    for msg in messages:
        total += count_fn(_message_text_size(msg)) + 8 + 1024 * _count_media_parts(msg.get("content"))
    if tools:
        total += count_fn(json.dumps(tools, ensure_ascii=False))
    return total


def _excerpt(text, limit_bytes):
    raw = text.encode("utf-8")
    if len(raw) <= limit_bytes:
        return text
    if limit_bytes < 80:
        return raw[:limit_bytes].decode("utf-8", "ignore")
    half = (limit_bytes - 48) // 2
    head = raw[:half].decode("utf-8", "ignore")
    tail = raw[-half:].decode("utf-8", "ignore")
    omitted = len(raw) - len(head.encode("utf-8")) - len(tail.encode("utf-8"))
    return f"{head}\n[... {omitted} bytes omitted ...]\n{tail}"


def _extract_tool_target(msg, prev_msg=None):
    """Best-effort extraction of (kind, target_key) from a tool reply or preceding assistant action."""
    tool_name = msg.get("tool_name") or msg.get("name") or ""
    content = content_to_text(msg.get("content"))
    if prev_msg and prev_msg.get("role") == "assistant":
        # Check structured tool_calls
        tcalls = prev_msg.get("tool_calls") or []
        tc_id = msg.get("tool_call_id")
        for call in tcalls:
            if tc_id and call.get("id") != tc_id:
                continue
            fn = call.get("function") or {}
            tool_name = tool_name or fn.get("name") or ""
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            if isinstance(args, dict):
                path = args.get("path") or args.get("file") or args.get("file_path")
                if path:
                    line = args.get("line") or args.get("start_line") or ""
                    return tool_name or "read", f"{path}:{line}" if line else str(path)
                if args.get("pattern") or args.get("query"):
                    return tool_name or "search", str(args.get("pattern") or args.get("query"))
                if args.get("command") or args.get("cmd"):
                    return tool_name or "exec", str(args.get("command") or args.get("cmd"))[:80]
        # Check JSON-action protocol (e.g. benchmarks/patches/run.py)
        prev_content = content_to_text(prev_msg.get("content")).strip()
        if prev_content.startswith("{") and prev_content.endswith("}"):
            try:
                action = json.loads(prev_content)
                if isinstance(action, dict) and "action" in action:
                    act = str(action["action"])
                    if act == "read":
                        p = action.get("path", "")
                        return "read", f"{p}:{action.get('line', 1)}+{action.get('count', 55)}"
                    if act == "search":
                        return "search", str(action.get("pattern", ""))
                    if act == "focus":
                        return "focus", str(action.get("query", ""))
                    if act in ("test", "run_tests", "pytest"):
                        return "test", str(action.get("selector", "pytest"))
                    if act in ("edit", "submit", "patch"):
                        edits = action.get("edits") or []
                        paths = sorted({e.get("path", "") for e in edits if isinstance(e, dict)})
                        return "edit", ",".join(paths)
                    return act, ""
            except ValueError:
                pass
    match = PATH_HINT_RE.search(content[:400])
    if match:
        path = next(g for g in match.groups() if g)
        return tool_name or "file", path
    return tool_name or "tool", ""


@lru_cache(maxsize=256)
def _try_code_outline(text, path_hint, max_bytes):
    """Compress raw or line-numbered Python/JS/TS tool output into a budgeted structural outline."""
    lines = text.splitlines()
    numbered = [FILE_LINE_RE.match(line) for line in lines]
    if lines and sum(bool(m) for m in numbered) >= max(3, int(len(lines) * 0.7)):
        first_line = int(next(m.group(1) for m in numbered if m))
        code = "\n".join(m.group(2) if m else line for m, line in zip(numbered, lines))
    else:
        first_line = 1
        code = text

    ext = ""
    if path_hint:
        base = path_hint.split(":", 1)[0]
        if "." in base:
            ext = "." + base.rsplit(".", 1)[-1].lower()
    display = path_hint.split(":", 1)[0] if path_hint else "snippet"

    scopes = None
    try:
        if ext in (".py", ".pyi") or (not ext and ("def " in code or "class " in code)):
            scopes = python_scopes(display, code)
        elif ext in (".js", ".jsx", ".mjs", ".cjs"):
            scopes = javascript_scopes(display, code.encode("utf-8"), "js")
        elif ext in (".ts", ".mts", ".cts"):
            scopes = javascript_scopes(display, code.encode("utf-8"), "ts")
        elif ext == ".tsx":
            scopes = javascript_scopes(display, code.encode("utf-8"), "tsx")
    except (SyntaxError, ValueError, UnicodeError, RecursionError):
        scopes = None

    if not scopes:
        return None
    # Shift line numbers when input came from a numbered slice starting after line 1.
    if first_line > 1:
        offset = first_line - 1
        shift_re = re.compile(r"^L(\d+)\b")
        for s in scopes:
            if s.header:
                s.header = shift_re.sub(lambda m: f"L{int(m.group(1)) + offset}", s.header)
            s.rows = [
                (shift_re.sub(lambda m: f"L{int(m.group(1)) + offset}", row), w)
                for row, w in s.rows
            ]

    header = f"[compacted code read: {path_hint or display} | original {len(text.encode())}B]"
    try:
        outlined = render(scopes, lambda s: len(s.encode("utf-8")), max_bytes, header)
        if len(outlined.encode("utf-8")) < len(text.encode("utf-8")):
            return outlined.strip()
    except ValueError:
        pass
    return None


def _compact_tool_output(content, kind, target, ref_id, max_bytes=900):
    raw_len = len(content.encode("utf-8"))
    if raw_len <= max_bytes:
        return content

    # 1. Test / traceback output: keep failures, assertions, and summary lines.
    if kind in ("test", "run_tests", "pytest") or "FAILED " in content or "Traceback (" in content:
        key_lines = TEST_FAIL_RE.findall(content)
        tail_lines = [l for l in content.splitlines()[-6:] if l.strip()]
        picked = []
        seen = set()
        for line in key_lines[:10] + tail_lines:
            if line not in seen:
                seen.add(line)
                picked.append(line)
        summary = (
            f"[compacted {kind} output {ref_id} | {raw_len}B]\n" + "\n".join(picked)
            if picked
            else f"[compacted {kind} output {ref_id} | {raw_len}B]\n{_excerpt(content, max_bytes - 80)}"
        )
        return _excerpt(summary, max_bytes)

    # 2. Search output: keep file counts and top hits.
    if kind == "search":
        lines = [l for l in content.splitlines() if l.strip()]
        files = {}
        for l in lines:
            f = l.split(":", 1)[0]
            files[f] = files.get(f, 0) + 1
        file_summary = ", ".join(f"{f}({c})" for f, c in list(files.items())[:8])
        head = "\n".join(lines[:6])
        summary = (
            f"[compacted search {ref_id} for {target!r} | {len(lines)} hits across {file_summary}]\n"
            f"{head}"
        )
        return _excerpt(summary, max_bytes)

    # 3. Code reads / outlines: structurally outline if parseable.
    if kind in ("read", "focus", "file", "compress_code"):
        outlined = _try_code_outline(content, target, max_bytes)
        if outlined:
            return outlined

    # 4. Generic deterministic head+tail excerpt with pointer.
    label = f"{kind} {target}".strip()
    prefix = f"[compacted {label} {ref_id} | original {raw_len}B; re-read if exact lines needed]\n"
    return prefix + _excerpt(content, max(120, max_bytes - len(prefix.encode("utf-8"))))


def _content_words(text):
    return {w.lower() for w in WORD_RE.findall(text)} - STOP_WORDS


def _supersedes(earlier, later):
    """Detect when a later operational note revises an earlier one."""
    if not REVISION_WORD_RE.search(later):
        return False
    old_w, new_w = _content_words(earlier), _content_words(later)
    return len(old_w & new_w) >= 2


@dataclass
class CompactionResult:
    messages: list[dict]
    compacted: bool
    stage: int
    estimated_before: int
    estimated_after: int
    evicted_messages: int
    compacted_tool_messages: int
    ledger_bytes: int
    artifacts: dict[str, str] = field(default_factory=dict)


class SessionCompactor:
    """Bounds a multi-turn agent conversation while preserving decisions, edits, and pointers."""

    def __init__(
        self,
        soft_limit=42000,
        target_limit=28000,
        hard_limit=44500,
        keep_recent=6,
        tool_compact_bytes=900,
        ledger_max_bytes=2400,
        measure=None,
        bytes_per_token=DEFAULT_BYTES_PER_TOKEN,
    ):
        if target_limit > soft_limit:
            raise ValueError("target_limit must be <= soft_limit")
        self.soft_limit = soft_limit
        self.target_limit = target_limit
        self.hard_limit = hard_limit
        self.keep_recent = max(2, keep_recent)
        self.tool_compact_bytes = max(200, tool_compact_bytes)
        self.ledger_max_bytes = max(400, ledger_max_bytes)
        self.measure = measure
        self.bytes_per_token = bytes_per_token

    def calibrate(self, messages, tools, provider_prompt_tokens):
        """Update bytes-per-token heuristic from actual provider token counts."""
        if self.measure is not None or provider_prompt_tokens <= 0:
            return
        total_bytes = sum(len(_message_text_size(m).encode("utf-8")) for m in messages)
        if tools:
            total_bytes += len(json.dumps(tools, ensure_ascii=False).encode("utf-8"))
        if total_bytes > 500:
            observed = total_bytes / provider_prompt_tokens
            # Smooth update clamped to [1.0, 6.0]; the floor sits low enough to absorb prompt text
            # the estimator does not see (chat-template overhead, unknown message fields).
            observed = max(1.0, min(6.0, observed))
            self.bytes_per_token = 0.5 * self.bytes_per_token + 0.5 * observed

    def _tokens(self, messages, tools=None):
        return estimate_request_tokens(
            messages, tools=tools, measure=self.measure, bytes_per_token=self.bytes_per_token
        )

    def _is_tool_like(self, msg, prev_msg):
        if msg.get("role") == "tool":
            return True
        if msg.get("role") == "user" and prev_msg and prev_msg.get("role") == "assistant":
            prev_text = content_to_text(prev_msg.get("content")).strip()
            if prev_text.startswith("{") and '"action"' in prev_text:
                return True
        return False

    def _build_ledger(self, dropped_messages, artifacts):
        """Extract a bounded, revision-aware state ledger from evicted middle turns."""
        decisions = []
        touched_files = []
        tool_events = []
        failures = []

        for idx, msg in enumerate(dropped_messages):
            role = msg.get("role", "")
            content = content_to_text(msg.get("content")).strip()
            prev = dropped_messages[idx - 1] if idx > 0 else None

            if role == "user" and not self._is_tool_like(msg, prev):
                # Split into sentences so directives inside multi-sentence paragraphs are captured.
                for raw_line in content.splitlines():
                    for sent in re.split(r"(?<=[.!?])\s+", raw_line.strip()):
                        sent = sent.strip()
                        if not sent:
                            continue
                        if len(sent) > 240:
                            sent = sent[:237] + "..."
                        decisions = [d for d in decisions if not _supersedes(d, sent)]
                        if sent not in decisions:
                            decisions.append(sent)
            elif role == "assistant":
                # Record edits, actions, or concise conclusions.
                for path in EDIT_PATH_RE.findall(content):
                    if path not in touched_files:
                        touched_files.append(path)
                if content.startswith("{") and '"action"' in content:
                    try:
                        act = json.loads(content)
                        name = act.get("action", "")
                        if name in ("edit", "submit", "patch"):
                            paths = [e.get("path", "") for e in (act.get("edits") or []) if isinstance(e, dict)]
                            tool_events.append(f"edited {', '.join(paths)}")
                        elif name == "read":
                            tool_events.append(f"read {act.get('path')}:{act.get('line')}")
                        elif name == "search":
                            tool_events.append(f"searched {act.get('pattern')!r}")
                        elif name in ("test", "run_tests", "pytest"):
                            tool_events.append(f"ran tests {act.get('selector', '')}".strip())
                    except ValueError:
                        pass
                elif content:
                    first = content.splitlines()[0][:180]
                    if first and not first.startswith("{"):
                        decisions.append(f"assistant: {first}")
            elif self._is_tool_like(msg, prev):
                if "Tool error:" in content or "FAILED " in content or "AssertionError" in content:
                    err_lines = [
                        l.strip()
                        for l in content.splitlines()
                        if any(tok in l for tok in ("Tool error:", "FAILED ", "AssertionError", "Error:"))
                    ]
                    if err_lines:
                        failures.append(err_lines[0][:180])

        sections = [LEDGER_MARKER]
        if decisions:
            sections.append("Decisions & notes:\n" + "\n".join(f"- {d}" for d in decisions[-8:]))
        if touched_files:
            sections.append("Files touched: " + ", ".join(touched_files[-12:]))
        if tool_events:
            # Deduplicate consecutive identical events while preserving order
            uniq = list(dict.fromkeys(tool_events))[-12:]
            sections.append("Earlier actions: " + "; ".join(uniq))
        if failures:
            uniq_fail = list(dict.fromkeys(failures))[-6:]
            sections.append("Earlier failures (avoid repeating):\n" + "\n".join(f"- {f}" for f in uniq_fail))
        if artifacts:
            refs = ", ".join(list(artifacts.keys())[-10:])
            sections.append(f"Evicted outputs archived ({len(artifacts)} total; latest refs: {refs}). Re-read source files if exact lines are needed.")

        ledger = "\n".join(sections)
        return _excerpt(ledger, self.ledger_max_bytes)

    def compact(self, messages, tools=None):
        """Return a CompactionResult with messages bounded below soft/hard limits."""
        est_before = self._tokens(messages, tools)
        if est_before <= self.soft_limit:
            return CompactionResult(
                messages=messages,
                compacted=False,
                stage=0,
                estimated_before=est_before,
                estimated_after=est_before,
                evicted_messages=0,
                compacted_tool_messages=0,
                ledger_bytes=0,
            )

        working = copy.deepcopy(messages)
        artifacts = {}
        compacted_tools = 0
        evicted_count = 0
        stage = 0

        # Preserve leading system messages and the initial user task prompt.
        lead_end = 0
        while lead_end < len(working) and working[lead_end].get("role") == "system":
            lead_end += 1
        first_user = lead_end if lead_end < len(working) and working[lead_end].get("role") == "user" else -1
        tail_start = max(lead_end + (1 if first_user >= 0 else 0), len(working) - self.keep_recent)

        # Stage 0: Strip older reasoning/thinking blocks outside the final message.
        stage = 1
        for i in range(lead_end, max(lead_end, len(working) - 1)):
            for key in REASONING_KEYS:
                working[i].pop(key, None)

        if self._tokens(working, tools) <= self.target_limit:
            est_after = self._tokens(working, tools)
            return CompactionResult(
                messages=working,
                compacted=True,
                stage=stage,
                estimated_before=est_before,
                estimated_after=est_after,
                evicted_messages=0,
                compacted_tool_messages=0,
                ledger_bytes=0,
                artifacts=artifacts,
            )

        # Stage 1: Deduplicate superseded tool reads & structurally compact stale tool outputs.
        latest_by_target = {}
        edited_after = {}
        targets = {}
        for i in range(lead_end, len(working)):
            prev = working[i - 1] if i > 0 else None
            if self._is_tool_like(working[i], prev):
                kind, target = _extract_tool_target(working[i], prev)
                targets[i] = (kind, target)
                if target:
                    latest_by_target[(kind, target)] = i
                if kind == "edit":
                    for p in target.split(","):
                        if p:
                            edited_after[p] = i

        for i in range(lead_end, tail_start):
            if i not in targets:
                continue
            kind, target = targets[i]
            raw_c = working[i].get("content")
            if not isinstance(raw_c, str):
                continue
            content = raw_c or ""
            if len(content.encode("utf-8")) <= 240:
                continue
            ref_id = "ref:" + hashlib.blake2s(f"{i}:{content}".encode("utf-8"), digest_size=3).hexdigest()
            artifacts[ref_id] = content
            file_part = target.split(":", 1)[0] if target else ""
            superseded = (
                (target and latest_by_target.get((kind, target), -1) > i)
                or (kind == "read" and file_part and edited_after.get(file_part, -1) > i)
            )
            new_content = (
                f"[evicted stale {kind} {target} ({ref_id}, {len(content.encode())}B) — superseded by later turn]"
                if superseded
                else _compact_tool_output(
                    content, kind, target, ref_id, max_bytes=self.tool_compact_bytes
                )
            )
            if len(new_content.encode("utf-8")) < len(content.encode("utf-8")):
                working[i]["content"] = new_content
                compacted_tools += 1

        est_after = self._tokens(working, tools)
        if est_after <= self.target_limit:
            return CompactionResult(
                messages=working,
                compacted=True,
                stage=stage,
                estimated_before=est_before,
                estimated_after=est_after,
                evicted_messages=0,
                compacted_tool_messages=compacted_tools,
                ledger_bytes=0,
                artifacts=artifacts,
            )

        # Stage 2: Evict oldest middle turns into a bounded revision-aware Session State Ledger.
        stage = 2
        middle_start = lead_end + (1 if first_user >= 0 else 0)
        # Never split an assistant tool_call from its tool response when finding eviction boundary.
        drop_end = middle_start
        ledger_text = ""
        def _with_ledger(base_messages, ledger_block, end_idx):
            prefix = copy.deepcopy(base_messages[:middle_start])
            if first_user >= 0:
                base_raw = prefix[first_user].get("content")
                if isinstance(base_raw, list):
                    prefix[first_user]["content"] = list(base_raw) + [{"type": "text", "text": "\n\n" + ledger_block}]
                else:
                    base_text = base_raw or ""
                    if LEDGER_MARKER in base_text:
                        base_text = base_text.split("\n\n" + LEDGER_MARKER, 1)[0]
                    prefix[first_user]["content"] = base_text + "\n\n" + ledger_block
                return prefix + base_messages[end_idx:]
            return prefix + [{"role": "user", "content": ledger_block}] + base_messages[end_idx:]

        # Preserve earlier ledger decisions if compact() is called repeatedly on stateful history.
        prior_ledger_lines = []
        first_user_text = content_to_text(working[first_user].get("content")) if first_user >= 0 else ""
        if first_user >= 0 and LEDGER_MARKER in first_user_text:
            prior_block = first_user_text.split(LEDGER_MARKER, 1)[1]
            for line in prior_block.splitlines():
                if line.startswith("- "):
                    prior_ledger_lines.append({"role": "user", "content": line[2:].strip()})

        while drop_end < tail_start:
            # Advance by a clean turn group (assistant + its tool replies, or single user/assistant turn).
            next_end = drop_end + 1
            while next_end < tail_start and self._is_tool_like(working[next_end], working[next_end - 1]):
                next_end += 1
            drop_end = next_end
            dropped = working[middle_start:drop_end]
            ledger_text = self._build_ledger(prior_ledger_lines + dropped, artifacts)
            candidate = _with_ledger(working, ledger_text, drop_end)
            if self._tokens(candidate, tools) <= self.target_limit:
                working = candidate
                evicted_count = len(dropped)
                break
        else:
            if drop_end > middle_start:
                dropped = working[middle_start:drop_end]
                ledger_text = self._build_ledger(prior_ledger_lines + dropped, artifacts)
                working = _with_ledger(working, ledger_text, drop_end)
                evicted_count = len(dropped)

        # Stage 3: Hard safety bound — compact oversized tool outputs even inside the recent tail.
        est_after = self._tokens(working, tools)
        if est_after > self.hard_limit:
            stage = 3
            for i in range(len(working) - 1, lead_end - 1, -1):
                if self._tokens(working, tools) <= self.hard_limit:
                    break
                prev = working[i - 1] if i > 0 else None
                if self._is_tool_like(working[i], prev):
                    raw_c = working[i].get("content")
                    if not isinstance(raw_c, str):
                        continue
                    content = raw_c or ""
                    if len(content.encode("utf-8")) > self.tool_compact_bytes:
                        kind, target = _extract_tool_target(working[i], prev)
                        ref_id = "ref:" + hashlib.blake2s(
                            f"hard:{i}:{content}".encode("utf-8"), digest_size=3
                        ).hexdigest()
                        artifacts[ref_id] = content
                        working[i]["content"] = _compact_tool_output(
                            content, kind, target, ref_id, max_bytes=self.tool_compact_bytes
                        )
                        compacted_tools += 1
            est_after = self._tokens(working, tools)

        return CompactionResult(
            messages=working,
            compacted=True,
            stage=stage,
            estimated_before=est_before,
            estimated_after=est_after,
            evicted_messages=evicted_count,
            compacted_tool_messages=compacted_tools,
            ledger_bytes=len(ledger_text.encode("utf-8")),
            artifacts=artifacts,
        )
