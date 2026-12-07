"""Does Coldpage's slot cache (coldpage.slots.SlotCache) save a re-read after a llama-server restart?

Runs the long-conversation benchmark conversation (full context, ~30k tokens on Qwen4) against a
llama-server it starts itself with --slot-save-path:

1. question 1 of conversation A (cold prefill);
2. one turn of an unrelated conversation D, which makes SlotCache save A to disk;
3. restart llama-server (its in-memory prompt cache is lost);
4. question 2 of A: with --restore, SlotCache restores A from disk first; without, A is re-read.

Prints prefill time, cached vs processed prompt tokens, and SlotCache save/restore times and file
size. Requests go straight to llama-server's OpenAI endpoint.

    python benchmarks/slot_cache/restart.py --model m-00001.gguf --restore -- <llama-server flags>
"""

from __future__ import annotations

import argparse
import http.client
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks" / "long_conversation"))

from coldpage.slots import SlotCache  # noqa: E402
from run import QUESTIONS, build_conversation, distractor_messages  # noqa: E402


def post(port: int, path: str, body: dict) -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    try:
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {raw[:300]!r}")
        return json.loads(raw)
    finally:
        conn.close()


def chat(port: int, messages: list[dict]) -> dict:
    data = post(
        port,
        "/v1/chat/completions",
        {"messages": messages, "max_tokens": 64, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}},
    )
    t = data.get("timings") or {}
    return {
        "reply": (data["choices"][0]["message"].get("content") or "")[:80],
        "prompt_tokens": data["usage"]["prompt_tokens"],
        "cache_n": t.get("cache_n"),
        "prompt_n": t.get("prompt_n"),
        "prompt_s": round((t.get("prompt_ms") or 0) / 1000, 2),
    }


def start_server(args, log) -> subprocess.Popen:
    cmd = [args.server, "-m", args.model, "--port", str(args.port), "--jinja", "--slot-save-path", str(args.dir), *args.extra]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=2)
            conn.request("GET", "/health")
            if b'"ok"' in conn.getresponse().read():
                return proc
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError("llama-server not ready")


def stop_server(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--dir", type=Path, default=Path("/tmp/coldpage-slot-cache-test"))
    ap.add_argument("--restore", action="store_true", help="use SlotCache (otherwise the baseline re-read)")
    ap.add_argument("--server", default="llama-server")
    ap.add_argument("--log", type=Path, default=Path("/tmp/coldpage-slot-cache-test.log"))
    ap.add_argument("extra", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    args.extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
    shutil.rmtree(args.dir, ignore_errors=True)
    args.dir.mkdir(parents=True)

    conv = build_conversation()
    a1 = conv + [{"role": "user", "content": QUESTIONS[0]["question"]}]
    out: dict = {"restore": args.restore}
    with open(args.log, "w") as log:
        proc = start_server(args, log)
        cache = SlotCache(f"http://127.0.0.1:{args.port}", args.dir) if args.restore else None
        try:
            for name, key, msgs in (("A_q1", "A", a1), ("D", "D", distractor_messages(0))):
                if cache:
                    cache.before_request(key)
                out[name] = chat(args.port, msgs)
                if cache:
                    cache.after_request(key)
                if name == "A_q1":
                    a2 = a1 + [
                        {"role": "assistant", "content": out[name]["reply"]},
                        {"role": "user", "content": QUESTIONS[1]["question"]},
                    ]
            files = list(args.dir.glob("coldpage-*.bin"))
            out["saved_files_mb"] = [round(f.stat().st_size / 1e6, 1) for f in files]
        finally:
            stop_server(proc)
        t0 = time.perf_counter()
        proc = start_server(args, log)
        out["restart_s"] = round(time.perf_counter() - t0, 1)
        try:
            if cache:
                cache.before_request("A")
            t0 = time.perf_counter()
            out["A_q2_after_restart"] = chat(args.port, a2)
            out["A_q2_after_restart"]["request_s"] = round(time.perf_counter() - t0, 2)
            if cache:
                cache.after_request("A")
                out["slot_cache"] = cache.snapshot()
        finally:
            stop_server(proc)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
