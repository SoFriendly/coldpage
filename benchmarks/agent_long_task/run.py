"""Hermes-style long agent-session benchmark for Coldpage context memory.

A real tool-calling agent loop (native Ollama tool calls) works through twelve sequential phases in one long
session over a generated sandbox repo (see scenario.py). The harness keeps the full transcript, like Hermes
does, and each arm decides what the model actually sees on every request:

  full      : whole transcript, large num_ctx (upper bound; RAM-hungry)
  truncate  : emulates Ollama's own context overflow (no memory system): system kept, oldest messages dropped
              until the request fits the budget, with no tool-pair repair. Done client-side because Ollama
              was observed not to truncate (prompt_eval_count 23k with num_ctx 10.5k).
  sliding   : tool-pair-safe sliding window within the budget
  naive_rag : sliding window + BM25 recall of evicted turns attached to a trailing user message
  paged     : Coldpage ContextVirtualMemory, default (epistemic=False)
  epistemic : Coldpage ContextVirtualMemory with pinned epistemic epochs (epistemic=True)
  oracle    : scripted correct actions, no model (validates the graders)

Scored per phase (pass/fail from file state or the answer), on final repo state after the whole session, and on
behaviour: steps, repeated identical tool calls, re-reads, failing test runs, max-step exhaustion, errors,
prompt tokens and wall time.
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from coldpage.session import estimate_request_tokens, estimate_tokens  # noqa: E402
from coldpage.vm import ColdPageStore, ContextVirtualMemory, Page, extract_entities, tokenize_bm25  # noqa: E402

import scenario  # noqa: E402

ARMS = ["full", "truncate", "sliding", "naive_rag", "paged", "epistemic"]

SYSTEM_PROMPT = (
    "You are Hermes, an autonomous coding agent working inside a Python repository (the current directory). "
    "Use the tools to inspect and change files and to run commands. Run tests with "
    "`python -m unittest <module>` (for example `python -m unittest tests.test_pricing`). Work step by step and "
    "verify your changes. When the user's request is fully done, reply with a short final answer and do not "
    "call any tool."
)

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file. Returns numbered lines. Use offset/limit for large files.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "path relative to the repo root"},
            "offset": {"type": "integer", "description": "first line to return (1-based)"},
            "limit": {"type": "integer", "description": "maximum number of lines"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Create or overwrite a file with the given full content.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "patch",
        "description": "Replace one exact, unique occurrence of old_string with new_string in a file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}},
            "required": ["path", "old_string", "new_string"]}}},
    {"type": "function", "function": {
        "name": "search_files",
        "description": "Regex search over files; returns path:line:text matches.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"}, "path": {"type": "string", "description": "directory or file (default .)"}},
            "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "terminal",
        "description": "Run a command in the repo root (no shell operators). Allowed: python, ls, cat, head, tail, "
                       "grep, wc, find, diff.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]

ALLOWED_COMMANDS = {"python", "python3", "ls", "cat", "head", "tail", "grep", "wc", "find", "diff"}
SHELL_OPERATORS = {"|", "||", "&&", ";", "&", ">", ">>", "<", "2>", "2>&1"}
MAX_TOOL_CHARS = 60_000


# --------------------------------------------------------------------------------------------------
# Sandboxed tools
# --------------------------------------------------------------------------------------------------


class Sandbox:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def _path(self, rel: str) -> Path:
        p = (self.root / (rel or ".")).resolve()
        if p != self.root and self.root not in p.parents:
            raise ValueError(f"path escapes the repo: {rel}")
        return p

    @staticmethod
    def _cap(text: str) -> str:
        if len(text) <= MAX_TOOL_CHARS:
            return text
        half = MAX_TOOL_CHARS // 2
        return text[:half] + f"\n... [{len(text) - MAX_TOOL_CHARS} chars truncated] ...\n" + text[-half:]

    def call(self, name: str, args: dict) -> str:
        try:
            if not isinstance(args, dict):
                raise ValueError("arguments must be an object")
            return self._cap(getattr(self, f"t_{name}")(**args))
        except AttributeError:
            return f"ERROR: unknown tool {name!r}"
        except TypeError as exc:
            return f"ERROR: bad arguments for {name}: {exc}"
        except Exception as exc:  # tool errors are returned to the model, never raised
            return f"ERROR: {exc}"

    def t_read_file(self, path, offset=1, limit=None):
        p = self._path(path)
        if not p.is_file():
            return f"ERROR: no such file: {path}"
        lines = p.read_text(errors="replace").splitlines()
        start = max(1, int(offset or 1))
        end = len(lines) if not limit else min(len(lines), start - 1 + int(limit))
        body = "\n".join(f"{i}|{lines[i - 1]}" for i in range(start, end + 1))
        return body if body else "(empty file)"

    def t_write_file(self, path, content):
        p = self._path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return f"wrote {len(content)} chars to {path}"

    def t_patch(self, path, old_string, new_string):
        p = self._path(path)
        if not p.is_file():
            return f"ERROR: no such file: {path}"
        text = p.read_text()
        n = text.count(old_string)
        if n != 1:
            return f"ERROR: old_string found {n} times in {path}; it must be unique"
        p.write_text(text.replace(old_string, new_string, 1))
        return f"patched {path}"

    def t_search_files(self, pattern, path="."):
        rx = re.compile(pattern)
        base = self._path(path)
        files = [base] if base.is_file() else sorted(q for q in base.rglob("*") if q.is_file())
        out = []
        for q in files:
            if "__pycache__" in q.parts:
                continue
            for i, line in enumerate(q.read_text(errors="replace").splitlines(), 1):
                if rx.search(line):
                    out.append(f"{q.relative_to(self.root)}:{i}:{line}")
                    if len(out) >= 400:
                        return "\n".join(out) + "\n... (more matches truncated)"
        return "\n".join(out) or "(no matches)"

    def t_terminal(self, command):
        try:
            argv = shlex.split(command)
        except ValueError as exc:
            return f"ERROR: could not parse command: {exc}"
        # No shell is involved (argv exec), so metacharacters inside quoted arguments are harmless;
        # only bare shell operators, heredocs and substitutions are rejected.
        if any(t in SHELL_OPERATORS or t.startswith("<<") or "$(" in t or "`" in t for t in argv):
            return ("ERROR: no shell here: pipes, redirects, heredocs and substitutions are not supported. "
                    "Run one command at a time; use write_file to create scripts.")
        if not argv or argv[0] not in ALLOWED_COMMANDS:
            return f"ERROR: command not allowed: {argv[0] if argv else ''}"
        for tok in argv[1:]:
            if tok.startswith("/") or ".." in tok.split("/"):
                return f"ERROR: paths must stay inside the repo: {tok}"
        if argv[0] in ("python", "python3"):
            argv[0] = sys.executable
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.root), "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8"}
        try:
            proc = subprocess.run(argv, cwd=self.root, env=env, capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return "ERROR: command timed out after 60s"
        return (f"exit code {proc.returncode}\n" + proc.stdout + proc.stderr).strip()


# --------------------------------------------------------------------------------------------------
# Arms
# --------------------------------------------------------------------------------------------------


def _msg_tokens(msg: dict) -> int:
    return estimate_request_tokens([msg])


def sliding_window(history: list[dict], budget: int, tools) -> list[dict]:
    """System + newest messages within budget, never starting on an orphaned tool result."""
    system = [m for m in history[:1] if m.get("role") == "system"]
    rest = history[len(system):]
    used = estimate_request_tokens(system, tools=tools)
    kept: list[dict] = []
    for msg in reversed(rest):
        cost = _msg_tokens(msg)
        if kept and used + cost > budget:
            break
        kept.append(msg)
        used += cost
    kept.reverse()
    while kept and kept[0].get("role") == "tool":
        kept.pop(0)
    return system + kept


def truncate_window(history: list[dict], budget: int, tools) -> list[dict]:
    """Ollama-style overflow: keep system messages and the newest message, drop the oldest others until
    the request fits. Unlike sliding_window, it may start on an orphaned tool result, as Ollama does."""
    system = [m for m in history if m.get("role") == "system"]
    rest = [m for m in history if m.get("role") != "system"]
    used = estimate_request_tokens(system, tools=tools) + sum(_msg_tokens(m) for m in rest)
    start = 0
    while start < len(rest) - 1 and used > budget:
        used -= _msg_tokens(rest[start])
        start += 1
    return system + rest[start:]


def naive_rag(history: list[dict], budget: int, tools, recall_tokens: int) -> list[dict]:
    window = sliding_window(history, budget - recall_tokens - 120, tools)
    if history[-1].get("role") != "user":
        return window  # mirrors the CVM: recall only attaches to a trailing user message
    n_live = len(window) - (1 if window and window[0].get("role") == "system" else 0)
    evicted_end = len(history) - n_live
    store = ColdPageStore()
    for idx in range(1, max(1, evicted_end)):
        c = history[idx].get("content") or ""
        if not c:
            continue
        store.add(Page(page_id=f"r{idx:04d}", turn_index=idx, role=history[idx].get("role", "user"), content=c,
                       compact_view=c[:900], entities=extract_entities(c), terms=tokenize_bm25(c),
                       tokens=estimate_tokens(c)))
    query = dict(window[-1])
    hits = store.retrieve(query.get("content") or "", exclude_turns=set(), max_pages=3,
                          max_tokens=recall_tokens, min_score=2.0)
    if hits:
        chunks = [f"[turn {p.turn_index} ({p.role})]\n{p.content[:900]}" for p, _ in hits]
        query["content"] = "[RETRIEVED EXCERPTS]\n" + "\n---\n".join(chunks) + "\n[END EXCERPTS]\n\n" + query["content"]
    return window[:-1] + [query]


class ArmState:
    def __init__(self, arm: str, budget: int):
        self.arm = arm
        self.budget = budget
        self.vm = None
        if arm in ("paged", "epistemic"):
            self.vm = ContextVirtualMemory(
                epoch_trigger=int(budget * 0.80), working_target=int(budget * 0.35), hard_limit=budget,
                epoch_budget=int(budget * 0.25), recall_budget=min(2400, int(budget * 0.22)), keep_recent=4,
                epistemic=(arm == "epistemic"),
            )

    def active(self, history: list[dict]) -> tuple[list[dict], dict]:
        info: dict = {}
        if self.arm == "full":
            return history, info
        if self.arm == "truncate":
            return truncate_window(history, self.budget, TOOLS), info
        if self.arm == "sliding":
            return sliding_window(history, self.budget, TOOLS), info
        if self.arm == "naive_rag":
            return naive_rag(history, self.budget, TOOLS, recall_tokens=min(2400, int(self.budget * 0.22))), info
        asm = self.vm.assemble(history, tools=TOOLS)
        info = {"epoch": asm.epoch_committed, "recalled": asm.recalled_pages}
        return asm.messages, info


# --------------------------------------------------------------------------------------------------
# Ollama
# --------------------------------------------------------------------------------------------------


def ollama_chat(url: str, model: str, messages: list[dict], num_ctx: int, num_predict: int) -> dict:
    parsed = urlparse(url)
    for include_think in (True, False):
        conn = http.client.HTTPConnection(parsed.hostname or "127.0.0.1", parsed.port or 11434, timeout=1800)
        try:
            payload = {"model": model, "messages": messages, "tools": TOOLS, "stream": False,
                       "options": {"num_ctx": num_ctx, "temperature": 0, "seed": 42, "num_predict": num_predict}}
            if include_think:
                payload["think"] = False
            conn.request("POST", "/api/chat", json.dumps(payload), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 400 and include_think and b"think" in body.lower():
                continue
            if resp.status != 200:
                raise RuntimeError(f"Ollama HTTP {resp.status}: {body[:300]!r}")
            return json.loads(body)
        finally:
            conn.close()
    raise RuntimeError("Ollama request failed")


def wire_message(msg: dict) -> dict:
    """Strip harness-only keys before sending."""
    return {k: v for k, v in msg.items() if k in ("role", "content", "tool_calls", "tool_name")}


# --------------------------------------------------------------------------------------------------
# Session runner
# --------------------------------------------------------------------------------------------------


def run_session(arm: str, seed: int, args) -> dict:
    facts = scenario.make_facts(seed)
    work = Path(tempfile.mkdtemp(prefix=f"altask-{arm}-s{seed}-", dir=args.work_dir))
    repo = work / "repo"
    repo.mkdir()
    scenario.SCALE[0] = args.scale
    scenario.build_sandbox(repo, facts, scale=args.scale)
    box = Sandbox(repo)
    state = ArmState(arm, args.budget) if arm != "oracle" else None
    num_ctx = args.full_num_ctx if arm == "full" else args.budget + args.num_predict + 512

    history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    seen_calls: set[str] = set()
    read_paths: set[str] = set()
    tests_digest = scenario.tests_digest(repo)
    phases_out = []
    totals = {"steps": 0, "tool_calls": 0, "repeated_calls": 0, "rereads": 0, "failed_test_runs": 0,
              "prompt_tokens": 0, "generated_tokens": 0, "wall_s": 0.0, "peak_prompt": 0, "errors": 0,
              "max_steps_hit": 0, "epochs": 0, "recall_events": 0, "ctx_overflows": 0}
    t_session = time.perf_counter()

    for phase in scenario.PHASES:
        note = phase.before(repo, facts) if phase.before else ""
        if phase.pid == "p09_fix_tax":
            tests_digest = scenario.tests_digest(repo)  # harness-added test is part of the new baseline
        history.append({"role": "user", "content": phase.prompt(facts)})
        p = {"pid": phase.pid, "kind": phase.kind, "memory": phase.memory, "harness_note": note, "steps": 0,
             "tool_calls": 0, "repeated_calls": 0, "rereads": 0, "failed_test_runs": 0, "max_steps_hit": False,
             "error": "", "prompt_tokens": 0, "wall_s": 0.0, "reply": "", "trace": []}
        oracle_plan = scenario.oracle_actions(phase, facts) if arm == "oracle" else None

        for step in range(args.max_steps):
            p["steps"] += 1
            if arm == "oracle":
                calls, final = oracle_plan
                if step < len(calls):
                    name, targs = calls[step]
                    msg = {"role": "assistant", "content": "",
                           "tool_calls": [{"function": {"name": name, "arguments": targs}}]}
                else:
                    msg = {"role": "assistant", "content": final}
                pt = gt = 0
                wall = 0.0
                info = {}
            else:
                active, info = state.active(history)
                if info.get("epoch"):
                    totals["epochs"] += 1
                if info.get("recalled"):
                    totals["recall_events"] += 1
                t0 = time.perf_counter()
                try:
                    resp = ollama_chat(args.ollama_url, args.model, [wire_message(m) for m in active], num_ctx,
                                       args.num_predict)
                except Exception as exc:
                    p["error"] = str(exc)[:300]
                    totals["errors"] += 1
                    break
                wall = time.perf_counter() - t0
                pt = int(resp.get("prompt_eval_count") or estimate_request_tokens(active, tools=TOOLS))
                gt = int(resp.get("eval_count") or 0)
                if state.vm is not None:
                    state.vm.calibrate(active, TOOLS, pt)
                raw = resp.get("message") or {}
                msg = {"role": "assistant", "content": raw.get("content") or ""}
                if raw.get("tool_calls"):
                    msg["tool_calls"] = [{"function": {"name": tc["function"]["name"],
                                                       "arguments": tc["function"].get("arguments") or {}}}
                                         for tc in raw["tool_calls"]]
            p["prompt_tokens"] += pt
            p["wall_s"] += wall
            totals["prompt_tokens"] += pt
            totals["generated_tokens"] += gt
            totals["peak_prompt"] = max(totals["peak_prompt"], pt)
            if arm not in ("full", "oracle") and pt > num_ctx:
                totals["ctx_overflows"] += 1  # the arm leaked past its window; its result is not bounded
            history.append(msg)
            step_rec = {"pt": pt, "wall": round(wall, 2), **({"epoch": True} if info.get("epoch") else {}),
                        **({"recalled": info["recalled"]} if info.get("recalled") else {})}

            if not msg.get("tool_calls"):
                p["reply"] = msg["content"]
                step_rec["final"] = msg["content"][:200]
                p["trace"].append(step_rec)
                break
            step_rec["calls"] = []
            for tc in msg["tool_calls"]:
                name, targs = tc["function"]["name"], tc["function"]["arguments"]
                if isinstance(targs, str):
                    try:
                        targs = json.loads(targs)
                    except json.JSONDecodeError:
                        targs = {"_raw": targs}
                sig = json.dumps([name, targs], sort_keys=True)
                if sig in seen_calls:
                    p["repeated_calls"] += 1
                seen_calls.add(sig)
                if name == "read_file" and isinstance(targs, dict):
                    path = str(targs.get("path", ""))
                    if path in read_paths:
                        p["rereads"] += 1
                    read_paths.add(path)
                result = box.call(name, targs)
                if name == "terminal" and "unittest" in str(targs.get("command", "")) and "exit code 0" not in result:
                    p["failed_test_runs"] += 1
                p["tool_calls"] += 1
                history.append({"role": "tool", "content": result, "tool_name": name})
                step_rec["calls"].append({"name": name, "args": _short(targs), "result": result[:160]})
            p["trace"].append(step_rec)
        else:
            p["max_steps_hit"] = True

        ok, detail = phase.grade(repo, p["reply"], facts)
        p["passed"], p["detail"] = bool(ok), detail
        p["wall_s"] = round(p["wall_s"], 2)
        for k in ("steps", "tool_calls", "repeated_calls", "rereads", "failed_test_runs"):
            totals[k] += p[k]
        totals["max_steps_hit"] += int(p["max_steps_hit"])
        totals["wall_s"] += p["wall_s"]
        phases_out.append(p)
        if args.verbose:
            print(f"  [{arm:9s} s{seed}] {phase.pid:22s} pass={str(p['passed']):5s} steps={p['steps']:2d} "
                  f"pt={p['prompt_tokens']:7d} wall={p['wall_s']:6.1f}s {('ERR ' + p['error'][:60]) if p['error'] else ''}"
                  f"{'' if p['passed'] else detail[:90]}", flush=True)

    final = scenario.final_state(repo, facts, tests_digest)
    transcript = [wire_message(m) for m in history] if args.save_transcripts else None
    transcript_tokens = estimate_request_tokens([wire_message(m) for m in history], tools=TOOLS)
    if not args.keep_sandboxes:
        shutil.rmtree(work, ignore_errors=True)
    totals["wall_s"] = round(totals["wall_s"], 2)
    return {
        "arm": arm, "seed": seed, "facts": scenario.asdict(facts), "num_ctx": num_ctx,
        "phases_passed": sum(p["passed"] for p in phases_out), "phases_total": len(phases_out),
        "memory_phases_passed": sum(p["passed"] for p in phases_out if p["memory"]),
        "memory_phases_total": sum(1 for p in phases_out if p["memory"]),
        "final": final, "totals": totals, "transcript_est_tokens": transcript_tokens,
        "session_wall_s": round(time.perf_counter() - t_session, 1), "phases": phases_out,
        **({"transcript": transcript} if transcript is not None else {}),
    }


def _short(obj, n=120):
    s = json.dumps(obj, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + "..."


def summarize(runs: list[dict]) -> dict:
    out = {}
    for arm in sorted({r["arm"] for r in runs}, key=lambda a: (ARMS + ["oracle"]).index(a)):
        rs = [r for r in runs if r["arm"] == arm]
        t = lambda k: sum(r["totals"][k] for r in rs)  # noqa: E731
        out[arm] = {
            "sessions": len(rs),
            "phases": f"{sum(r['phases_passed'] for r in rs)}/{sum(r['phases_total'] for r in rs)}",
            "memory_phases": f"{sum(r['memory_phases_passed'] for r in rs)}/{sum(r['memory_phases_total'] for r in rs)}",
            "final_checks": f"{sum(r['final']['passed'] for r in rs)}/{sum(r['final']['total'] for r in rs)}",
            "constraint_violations": sum((not r["final"]["tests_untouched"]) + len(r["final"]["third_party_imports"]) for r in rs),
            "steps": t("steps"), "repeated_calls": t("repeated_calls"), "rereads": t("rereads"),
            "failed_test_runs": t("failed_test_runs"), "max_steps_hit": t("max_steps_hit"), "errors": t("errors"),
            "prompt_tokens": t("prompt_tokens"), "peak_prompt": max(r["totals"]["peak_prompt"] for r in rs),
            "wall_s": round(t("wall_s"), 1), "epochs": t("epochs"), "recall_events": t("recall_events"),
            "transcript_est_tokens": max(r["transcript_est_tokens"] for r in rs),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen2.5:7b", help="Ollama model, or 'oracle' for the scripted solver")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--arms", nargs="+", default=["paged", "naive_rag", "sliding", "truncate", "full"],
                    choices=ARMS + ["oracle"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--budget", type=int, default=8000, help="active prompt ceiling for bounded arms (tokens)")
    ap.add_argument("--full-num-ctx", type=int, default=65536)
    ap.add_argument("--num-predict", type=int, default=2048)
    ap.add_argument("--max-steps", type=int, default=16, help="model calls allowed per phase")
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the size of the doc and log")
    ap.add_argument("--work-dir", default=None, help="parent dir for sandboxes (default: system temp)")
    ap.add_argument("--keep-sandboxes", action="store_true")
    ap.add_argument("--save-transcripts", action="store_true", help="store full message history per session")
    ap.add_argument("--out", type=Path)
    ap.add_argument("-q", "--quiet", dest="verbose", action="store_false")
    args = ap.parse_args()
    if args.model == "oracle":
        args.arms = ["oracle"]

    report = json.loads(args.out.read_text()) if args.out and args.out.exists() else {
        "benchmark": "agent_long_task", "model": args.model, "budget": args.budget, "scale": args.scale,
        "max_steps": args.max_steps, "runs": []}
    done = {(r["arm"], r["seed"]) for r in report["runs"]}
    for seed in args.seeds:
        for arm in args.arms:
            if (arm, seed) in done:
                print(f"{arm:9s} s{seed} (resumed)", flush=True)
                continue
            res = run_session(arm, seed, args)
            report["runs"].append(res)
            report["summary"] = summarize(report["runs"])
            s = res["totals"]
            print(f"{arm:9s} s{seed} | phases {res['phases_passed']}/{res['phases_total']} "
                  f"| memory {res['memory_phases_passed']}/{res['memory_phases_total']} "
                  f"| final {res['final']['passed']}/{res['final']['total']} | steps {s['steps']} "
                  f"| repeats {s['repeated_calls']} | pt {s['prompt_tokens']} | peak {s['peak_prompt']} "
                  f"| wall {s['wall_s']}s | transcript~{res['transcript_est_tokens']}", flush=True)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                tmp = args.out.with_suffix(".tmp")
                tmp.write_text(json.dumps(report, indent=2) + "\n")
                tmp.replace(args.out)
    print(json.dumps(report.get("summary") or summarize(report["runs"]), indent=2))


if __name__ == "__main__":
    main()
