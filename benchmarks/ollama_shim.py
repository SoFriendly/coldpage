"""Ollama /api/chat shim in front of an OpenAI-compatible server such as llama.cpp's llama-server.

The benchmark runners speak Ollama's non-streaming /api/chat. This shim translates those requests to
/v1/chat/completions and translates the reply back, so every runner (and `coldpage proxy`) can target
llama-server unchanged:

    llama-server -m model.gguf --port 8080 ...
    python benchmarks/ollama_shim.py --upstream http://127.0.0.1:8080 --port 11437
    python benchmarks/long_conversation/run.py --ollama-url http://127.0.0.1:11437 --model qwen4 ...

Mapping:
- options.temperature/top_p/top_k/min_p/seed/presence_penalty/repeat_penalty pass through;
  options.num_predict becomes max_tokens. options.num_ctx is ignored (llama-server's -c is fixed at
  launch); a request whose estimated size exceeds the server's context is reported by the server.
- think=False becomes chat_template_kwargs {"enable_thinking": false}; think="low"/"high"/... becomes
  {"reasoning_effort": <value>}. think=True leaves the template default.
- Ollama tool calls (arguments as objects, tool replies matched by order) become OpenAI tool calls
  (arguments as JSON strings, tool replies matched by tool_call_id), and back.
- The reply carries Ollama's prompt_eval_count / eval_count and nanosecond durations, plus two extra
  fields from llama-server's timings: cache_n (prompt tokens reused from the prompt cache) and
  prompt_n (prompt tokens actually processed). With --log, each request's counts go to a JSONL file.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

OPTION_MAP = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": "min_p",
    "seed": "seed",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
    "repeat_penalty": "repeat_penalty",
    "num_predict": "max_tokens",
    "stop": "stop",
}


def to_openai_messages(messages: list[dict]) -> list[dict]:
    """Convert Ollama chat messages to OpenAI chat messages."""
    out: list[dict] = []
    pending_ids: list[str] = []  # tool_call ids awaiting their tool replies, in order
    counter = 0
    for msg in messages:
        role = msg.get("role")
        conv: dict = {"role": role, "content": msg.get("content") or ""}
        if role == "assistant" and msg.get("tool_calls"):
            calls = []
            pending_ids = []
            for call in msg["tool_calls"]:
                fn = call.get("function") or {}
                args = fn.get("arguments", {})
                call_id = call.get("id") or f"call_{counter}"
                counter += 1
                pending_ids.append(call_id)
                calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": fn.get("name", ""),
                            "arguments": args if isinstance(args, str) else json.dumps(args),
                        },
                    }
                )
            conv["tool_calls"] = calls
        elif role == "tool":
            conv["tool_call_id"] = msg.get("tool_call_id") or (pending_ids.pop(0) if pending_ids else f"call_{counter}")
            if msg.get("tool_name"):
                conv["name"] = msg["tool_name"]
        if msg.get("images"):
            conv["content"] = [{"type": "text", "text": conv["content"]}] + [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}} for img in msg["images"]
            ]
        out.append(conv)
    return out


def to_openai_request(body: dict) -> dict:
    req: dict = {"model": body.get("model", ""), "messages": to_openai_messages(body.get("messages", [])), "stream": False}
    for key, target in OPTION_MAP.items():
        if key in (body.get("options") or {}):
            req[target] = body["options"][key]
    if body.get("tools"):
        req["tools"] = body["tools"]
    think = body.get("think")
    if think is False:
        req["chat_template_kwargs"] = {"enable_thinking": False}
    elif isinstance(think, str):
        req["chat_template_kwargs"] = {"reasoning_effort": think}
    if body.get("format") == "json":
        req["response_format"] = {"type": "json_object"}
    return req


def to_ollama_response(model: str, data: dict, wall_s: float) -> dict:
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    out_msg: dict = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("reasoning_content"):
        out_msg["thinking"] = msg["reasoning_content"]
    if msg.get("tool_calls"):
        calls = []
        for call in msg["tool_calls"]:
            fn = call.get("function") or {}
            args = fn.get("arguments") or "{}"
            try:
                parsed = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError:
                parsed = {"_raw": args}
            calls.append({"id": call.get("id"), "function": {"name": fn.get("name", ""), "arguments": parsed}})
        out_msg["tool_calls"] = calls
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    pred_ms = float(timings.get("predicted_ms") or 0.0)
    return {
        "model": model,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "message": out_msg,
        "done": True,
        "done_reason": "length" if choice.get("finish_reason") == "length" else "stop",
        "total_duration": int(wall_s * 1e9),
        "load_duration": 0,
        "prompt_eval_count": int(usage.get("prompt_tokens") or 0),
        "prompt_eval_duration": int(prompt_ms * 1e6),
        "eval_count": int(usage.get("completion_tokens") or 0),
        "eval_duration": int(pred_ms * 1e6),
        "cache_n": int(timings.get("cache_n") or 0),
        "prompt_n": int(timings.get("prompt_n") or 0),
    }


class Shim(BaseHTTPRequestHandler):
    upstream = urlparse("http://127.0.0.1:8080")
    log_path: str | None = None
    log_lock = threading.Lock()

    def log_message(self, fmt, *args):  # quiet default access log
        pass

    def _send(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _upstream(self, method: str, path: str, body: dict | None = None) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection(self.upstream.hostname, self.upstream.port or 80, timeout=3600)
        try:
            data = json.dumps(body).encode() if body is not None else None
            conn.request(method, path, data, {"Content-Type": "application/json"})
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def do_GET(self):
        if self.path == "/api/version":
            return self._send(200, {"version": "ollama-shim"})
        if self.path == "/api/tags":
            status, raw = self._upstream("GET", "/v1/models")
            models = json.loads(raw).get("data", []) if status == 200 else []
            return self._send(200, {"models": [{"name": m.get("id"), "model": m.get("id")} for m in models]})
        if self.path == "/":
            return self._send(200, {"status": "ok"})
        self._send(404, {"error": f"unsupported path {self.path}"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError as exc:
            return self._send(400, {"error": f"bad json: {exc}"})
        if self.path != "/api/chat":
            return self._send(404, {"error": f"unsupported path {self.path}"})
        if body.get("stream", True):
            return self._send(400, {"error": "ollama-shim supports stream=false only"})
        t0 = time.perf_counter()
        status, raw = self._upstream("POST", "/v1/chat/completions", to_openai_request(body))
        wall = time.perf_counter() - t0
        if status != 200:
            return self._send(status, {"error": raw[:2000].decode(errors="replace")})
        out = to_ollama_response(body.get("model", ""), json.loads(raw), wall)
        if self.log_path:
            rec = {k: out[k] for k in ("prompt_eval_count", "eval_count", "cache_n", "prompt_n")}
            rec.update(t=time.time(), wall_s=round(wall, 3), prompt_ms=out["prompt_eval_duration"] / 1e6)
            with self.log_lock, open(self.log_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        self._send(200, out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--upstream", default="http://127.0.0.1:8080", help="OpenAI-compatible server base URL")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=11437)
    ap.add_argument("--log", help="append per-request token/cache counts to this JSONL file")
    args = ap.parse_args(argv)
    Shim.upstream = urlparse(args.upstream)
    Shim.log_path = args.log
    server = ThreadingHTTPServer((args.host, args.port), Shim)
    print(f"ollama-shim on http://{args.host}:{args.port} -> {args.upstream}", file=sys.stderr, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
