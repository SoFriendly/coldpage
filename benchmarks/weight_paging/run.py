"""Measure llama-server speed and memory for one configuration of a GGUF model.

Starts llama-server with the given extra flags, then runs:
- decode: a short coding prompt, greedy, thinking off, `--n-predict` tokens out (decode tok/s and,
  with --spec-type draft-mtp, the draft acceptance rate);
- prefill: a long synthetic prompt of about `--prefill-tokens` tokens (prefill tok/s);
- decode_long: a long, varied output of up to `--long-n-predict` tokens, where MTP acceptance drops;
and records the server's resident memory, system free memory and per-group / per-expert residency
of the model files (tensor_map.py). One JSON line per run is appended to --out.

    python run.py --name mtp-on --model m-00001.gguf --model m-00002.gguf \
        --out results.jsonl -- -ngl 999 -fa on -c 32768 -ot per_layer_token_embd=CPU \
        --spec-type draft-mtp --spec-draft-n-max 2

Pass --purge to drop the OS file cache before starting (needs passwordless sudo), so the run starts
with no weights in RAM.
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from tensor_map import report, tensor_layout  # noqa: E402

DECODE_PROMPT = (
    "Write a Python function is_prime(n) that returns True when n is prime, with a docstring, "
    "type hints and a short explanation of its complexity. Then write five unit tests for it."
)


LONG_OUTPUT_PROMPT = (
    "Write a complete single-file HTML page with an inline <canvas> animation of a black hole bending "
    "the light of a star field, with orbiting particles, a glowing accretion disk and mouse-controlled "
    "camera rotation. No external libraries or images. Include detailed comments throughout."
)


def http_json(port: int, method: str, path: str, body: dict | None = None, timeout: float = 3600) -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {raw[:500]!r}")
        return json.loads(raw)
    finally:
        conn.close()


def wait_ready(port: int, proc: subprocess.Popen, timeout: float) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode}")
        try:
            if http_json(port, "GET", "/health", timeout=5).get("status") == "ok":
                return time.perf_counter() - t0
        except (OSError, RuntimeError, json.JSONDecodeError):
            pass
        time.sleep(1)
    raise TimeoutError("llama-server did not become ready")


def chat(port: int, content: str, n_predict: int) -> dict:
    body = {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": n_predict,
        "temperature": 0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    data = http_json(port, "POST", "/v1/chat/completions", body)
    timings = data.get("timings") or {}
    out = {
        "wall_s": round(time.perf_counter() - t0, 2),
        "prompt_n": timings.get("prompt_n"),
        "prompt_tok_s": round(timings.get("prompt_per_second") or 0, 1),
        "predicted_n": timings.get("predicted_n"),
        "decode_tok_s": round(timings.get("predicted_per_second") or 0, 2),
    }
    if timings.get("draft_n"):
        out["draft_n"] = timings["draft_n"]
        out["draft_accepted"] = timings.get("draft_n_accepted")
        out["acceptance"] = round(timings.get("draft_n_accepted", 0) / timings["draft_n"], 3)
    return out


def long_prompt(n_tokens: int) -> str:
    # Varied, non-repeating prose so the n-gram table and experts see realistic token traffic.
    words = []
    i = 0
    while len(words) < int(n_tokens * 0.75):
        words += (
            f"Record {i}: the shipment to warehouse {i % 37} contained {i * 7 % 101} crates of part "
            f"SKU-{i * 13 % 9973:04d}, inspected by team {chr(65 + i % 26)} on day {i % 365}, "
            f"with {i % 5} damaged units and a note about route {i * 3 % 89}."
        ).split()
        i += 1
    return " ".join(words) + "\n\nHow many crates did record 42 contain? Answer with the number only."


def server_memory(pid: int) -> dict:
    rss_kb = int(subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip() or 0)
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", vm).group(1))

    def pages(label: str) -> int:
        m = re.search(rf"{label}:\s+(\d+)", vm)
        return int(m.group(1)) if m else 0

    return {
        "server_rss_gb": round(rss_kb / 1e6, 2),
        "sys_free_gb": round(pages("Pages free") * page / 1e9, 2),
        "sys_file_backed_gb": round(pages("File-backed pages") * page / 1e9, 2),
        "sys_wired_gb": round(pages("Pages wired down") * page / 1e9, 2),
        "sys_compressed_gb": round(pages("Pages occupied by compressor") * page / 1e9, 2),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", action="append", required=True, help="GGUF file(s); first is passed to -m")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--n-predict", type=int, default=512)
    ap.add_argument("--prefill-tokens", type=int, default=16000)
    ap.add_argument("--long-n-predict", type=int, default=4096, help="long-output decode test; 0 skips it")
    ap.add_argument("--purge", action="store_true")
    ap.add_argument("--server", default="llama-server")
    ap.add_argument("--log", type=Path, help="llama-server log file")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="extra llama-server flags after --")
    args = ap.parse_args(argv)
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra

    if args.purge:
        subprocess.run(["sudo", "-n", "purge"], check=True)
    cmd = [args.server, "-m", args.model[0], "--port", str(args.port), "--jinja", *extra]
    log = open(args.log or Path(args.out).with_suffix(f".{args.name}.log"), "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    home = str(Path.home())
    rec: dict = {"name": args.name, "cmd": " ".join(cmd).replace(home, "~"), "t": time.strftime("%Y-%m-%d %H:%M:%S")}
    layout = tensor_layout(args.model)
    try:
        rec["load_s"] = round(wait_ready(args.port, proc, timeout=3600), 1)
        rec["after_load"] = {**server_memory(proc.pid), **{"resident_gb": report(layout)["resident_gb"]}}
        chat(args.port, "Say OK.", 8)  # warmup
        rec["decode"] = chat(args.port, DECODE_PROMPT, args.n_predict)
        rec["decode_repeat"] = chat(args.port, DECODE_PROMPT + " Use a different algorithm.", args.n_predict)
        rec["prefill"] = chat(args.port, long_prompt(args.prefill_tokens), 16)
        if args.long_n_predict:
            rec["decode_long"] = chat(args.port, LONG_OUTPUT_PROMPT, args.long_n_predict)
        res = report(layout)
        rec["after_runs"] = {**server_memory(proc.pid)}
        rec["residency"] = {
            "resident_gb": res["resident_gb"],
            "groups": {k: {"resident_gb": round(v["resident"] / 1e9, 2), "pct": v["pct"]} for k, v in res["groups"].items()},
            "experts_resident_mean": res["experts_resident_mean"],
        }
    except Exception as exc:  # record failures (OOM, crash) as results too
        rec["error"] = repr(exc)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
    with open(args.out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
