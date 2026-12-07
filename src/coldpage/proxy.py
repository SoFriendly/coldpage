"""Local Ollama/OpenAI-compatible reverse proxy powered by Coldpage Context Virtual Memory."""

import hashlib
import http.client
import json
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .vm import ContextVirtualMemory


class ProxyStats:
    def __init__(self, log_path=None):
        self._lock = threading.Lock()
        self.log_path = Path(log_path) if log_path else None
        self.requests = 0
        self.compacted_requests = 0
        self.epoch_commits = 0
        self.page_fault_recalls = 0
        self.total_estimated_before = 0
        self.total_estimated_after = 0
        self.total_provider_prompt_tokens = 0
        self.total_provider_generated_tokens = 0
        self.max_provider_prompt_tokens = 0
        self.total_compaction_ms = 0.0
        self.events = []

    def record(self, event):
        with self._lock:
            self.requests += 1
            if event.get("compacted"):
                self.compacted_requests += 1
            if event.get("epoch_committed"):
                self.epoch_commits += 1
            if event.get("recalled_pages"):
                self.page_fault_recalls += 1
            self.total_estimated_before += event.get("estimated_before", 0)
            self.total_estimated_after += event.get("estimated_after", 0)
            pt = event.get("provider_prompt_tokens", 0)
            gt = event.get("provider_generated_tokens", 0)
            self.total_provider_prompt_tokens += pt
            self.total_provider_generated_tokens += gt
            self.max_provider_prompt_tokens = max(self.max_provider_prompt_tokens, pt)
            self.total_compaction_ms += event.get("compaction_ms", 0.0)
            self.events.append(event)
            if len(self.events) > 200:
                self.events = self.events[-200:]
            if self.log_path:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event) + "\n")

    def snapshot(self, engine):
        with self._lock:
            snap = {
                "requests": self.requests,
                "compacted_requests": self.compacted_requests,
                "epoch_commits": self.epoch_commits,
                "page_fault_recalls": self.page_fault_recalls,
                "total_estimated_before": self.total_estimated_before,
                "total_estimated_after": self.total_estimated_after,
                "total_provider_prompt_tokens": self.total_provider_prompt_tokens,
                "total_provider_generated_tokens": self.total_provider_generated_tokens,
                "max_provider_prompt_tokens": self.max_provider_prompt_tokens,
                "total_compaction_ms": round(self.total_compaction_ms, 3),
                "recent_events": self.events[-10:],
            }
            if isinstance(engine, VMRouter):
                snap["mode"] = "vm"
                snap["active_sessions"] = len(engine.sessions)
                snap["limits"] = engine.vm_kwargs
            else:
                snap["mode"] = "compact"
                snap["bytes_per_token"] = round(engine.bytes_per_token, 4)
                snap["limits"] = {
                    "soft": engine.soft_limit,
                    "target": engine.target_limit,
                    "hard": engine.hard_limit,
                }
            return snap


def conversation_key(messages) -> str:
    """Conversation identity: leading system messages plus the first user turn."""
    anchor = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content")
        if content is not None and not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        anchor.append((role, (content or "")[:512]))
        if role == "user":
            break
    raw = json.dumps(anchor, ensure_ascii=False).encode("utf-8")
    return hashlib.blake2s(raw, digest_size=8).hexdigest()


class VMRouter:
    """Maintains per-conversation ContextVirtualMemory instances for stateless HTTP clients."""

    def __init__(self, max_sessions=32, **vm_kwargs):
        self._lock = threading.Lock()
        self.max_sessions = max_sessions
        self.vm_kwargs = vm_kwargs
        self.sessions: OrderedDict[str, ContextVirtualMemory] = OrderedDict()

    def _fingerprint(self, messages):
        return conversation_key(messages)

    def get_session(self, messages) -> ContextVirtualMemory:
        key = self._fingerprint(messages)
        with self._lock:
            vm = self.sessions.get(key)
            if vm is None:
                vm = ContextVirtualMemory(**self.vm_kwargs)
                self.sessions[key] = vm
                while len(self.sessions) > self.max_sessions:
                    self.sessions.popitem(last=False)
            else:
                self.sessions.move_to_end(key)
            return vm


def compact_chat_payload(payload, path, engine):
    """Rewrite an Ollama/OpenAI chat payload via VMRouter or SessionCompactor."""
    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
        return None
    t0 = time.perf_counter()
    tools = payload.get("tools")
    if isinstance(engine, VMRouter):
        vm = engine.get_session(payload["messages"])
        asm = vm.assemble(payload["messages"], tools=tools)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        compacted = asm.active_tokens < asm.raw_tokens or bool(asm.recalled_pages) or asm.epoch_committed
        payload["messages"] = asm.messages
        event = {
            "path": path,
            "mode": "vm",
            "compacted": compacted,
            "stage": 2 if asm.major_compaction else (1 if asm.epoch_committed else 0),
            "epoch_committed": asm.epoch_committed,
            "major_compaction": asm.major_compaction,
            "recalled_pages": asm.recalled_pages,
            "active_commitments": asm.active_commitments,
            "superseded_commitments": asm.superseded_commitments,
            "cold_pages_total": asm.cold_pages_total,
            "estimated_before": asm.raw_tokens,
            "estimated_after": asm.active_tokens,
            "zone1_tokens": asm.zone1_tokens,
            "zone2_tokens": asm.zone2_tokens,
            "zone3_tokens": asm.zone3_tokens,
            "compaction_ms": round(elapsed_ms, 3),
            "stream": bool(payload.get("stream", False)),
        }
        return event, asm.messages, tools, vm

    result = engine.compact(payload["messages"], tools=tools)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if result.compacted:
        payload["messages"] = result.messages
    event = {
        "path": path,
        "mode": "compact",
        "compacted": result.compacted,
        "stage": result.stage,
        "estimated_before": result.estimated_before,
        "estimated_after": result.estimated_after,
        "evicted_messages": result.evicted_messages,
        "compacted_tool_messages": result.compacted_tool_messages,
        "ledger_bytes": result.ledger_bytes,
        "compaction_ms": round(elapsed_ms, 3),
        "stream": bool(payload.get("stream", False)),
    }
    return event, result.messages, tools, engine


def create_proxy_server(
    listen_host="127.0.0.1",
    listen_port=11435,
    upstream_url="http://127.0.0.1:11434",
    compactor=None,
    vm_router=None,
    log_path=None,
    slot_cache=None,
):
    parsed = urlparse(upstream_url)
    upstream_host = parsed.hostname or "127.0.0.1"
    upstream_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    use_https = parsed.scheme == "https"
    engine = vm_router if vm_router is not None else (compactor if compactor is not None else VMRouter())
    stats = ProxyStats(log_path=log_path)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def _connect(self):
            cls = http.client.HTTPSConnection if use_https else http.client.HTTPConnection
            return cls(upstream_host, upstream_port, timeout=1200)

        def _send_json(self, status, payload):
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/coldpage/stats", "/stats"):
                snap = stats.snapshot(engine)
                if slot_cache is not None:
                    snap["slot_cache"] = slot_cache.snapshot()
                self._send_json(200, snap)
                return
            self._forward("GET", b"")

        def do_DELETE(self):
            self._forward("DELETE", b"")

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            compaction_event = None
            compacted_messages = None
            compacted_tools = None
            calibrator = None
            conv_key = None
            if self.path in ("/api/chat", "/v1/chat/completions") and raw:
                try:
                    payload = json.loads(raw)
                except ValueError:
                    payload = None
                if isinstance(payload, dict) and isinstance(payload.get("messages"), list):
                    conv_key = conversation_key(payload["messages"])
                    try:
                        outcome = compact_chat_payload(payload, self.path, engine)
                    except Exception as exc:
                        print(f"coldpage proxy: compaction error ({exc}); forwarding raw payload", file=sys.stderr)
                        outcome = None
                    if outcome is not None:
                        compaction_event, compacted_messages, compacted_tools, calibrator = outcome
                        if compaction_event["compacted"]:
                            raw = json.dumps(payload).encode("utf-8")
            forward = lambda: self._forward(  # noqa: E731
                "POST",
                raw,
                compaction_event=compaction_event,
                compacted_messages=compacted_messages,
                compacted_tools=compacted_tools,
                calibrator=calibrator,
            )
            if slot_cache is None or conv_key is None:
                forward()
                return
            # Hold the cache lock across the request so no other conversation takes the slot
            # between restoring this conversation's state and using it.
            with slot_cache.lock:
                slot_cache.before_request(conv_key)
                try:
                    forward()
                finally:
                    slot_cache.after_request(conv_key)

        def _forward(
            self,
            method,
            body,
            compaction_event=None,
            compacted_messages=None,
            compacted_tools=None,
            calibrator=None,
        ):
            headers = {}
            for k, v in self.headers.items():
                low = k.lower()
                if low in ("host", "content-length", "connection", "accept-encoding"):
                    continue
                headers[k] = v
            headers["Host"] = f"{upstream_host}:{upstream_port}"
            if body:
                headers["Content-Length"] = str(len(body))
            conn = self._connect()
            headers_sent = False
            try:
                conn.request(method, self.path, body=body if body else None, headers=headers)
                resp = conn.getresponse()
                ctype = (resp.getheader("Content-Type") or "").lower()
                is_streaming = (
                    (compaction_event is not None and compaction_event.get("stream"))
                    or "text/event-stream" in ctype
                    or "ndjson" in ctype
                )
                self.send_response(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    low = k.lower()
                    if low in ("transfer-encoding", "content-length", "connection"):
                        continue
                    self.send_header(k, v)
                if compaction_event is not None:
                    self.send_header(
                        "X-Coldpage-Compacted", "1" if compaction_event["compacted"] else "0"
                    )
                    self.send_header("X-Coldpage-Mode", compaction_event.get("mode", "vm"))
                    self.send_header("X-Coldpage-Stage", str(compaction_event["stage"]))
                    if compaction_event.get("recalled_pages"):
                        self.send_header(
                            "X-Coldpage-Recalled", ",".join(compaction_event["recalled_pages"])
                        )

                if is_streaming:
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    headers_sent = True
                    tail_buf = bytearray()
                    read_fn = getattr(resp, "read1", resp.read)
                    while True:
                        chunk = read_fn(4096)
                        if not chunk:
                            break
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                        self.wfile.flush()
                        tail_buf.extend(chunk)
                        if len(tail_buf) > 16384:
                            del tail_buf[:-8192]
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    resp_body = bytes(tail_buf)
                else:
                    resp_body = resp.read()
                    self.send_header("Content-Length", str(len(resp_body)))
                    self.end_headers()
                    headers_sent = True
                    self.wfile.write(resp_body)
                    self.wfile.flush()

                if compaction_event is not None and resp.status == 200:
                    pt, gt = _extract_usage(resp_body)
                    compaction_event["provider_prompt_tokens"] = pt
                    compaction_event["provider_generated_tokens"] = gt
                    if pt > 0 and compacted_messages is not None and calibrator is not None:
                        calibrator.calibrate(compacted_messages, compacted_tools, pt)
                    stats.record(compaction_event)
            except (OSError, BrokenPipeError) as error:
                if not headers_sent:
                    self._send_json(502, {"error": f"Upstream error: {error}"})
            finally:
                conn.close()

    server = ThreadingHTTPServer((listen_host, listen_port), Handler)
    # Non-daemon handler threads: server_close() waits for in-flight requests (including long
    # streamed generations) instead of cutting them off when the proxy stops or reloads.
    server.daemon_threads = False
    server.block_on_close = True
    server.coldpage_engine = engine
    server.coldpage_stats = stats
    return server


def _extract_usage(resp_body):
    """Extract (prompt_tokens, generated_tokens) from Ollama or OpenAI JSON / NDJSON response."""
    text = resp_body.decode("utf-8", "ignore").strip()
    if not text:
        return 0, 0
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        if line.startswith("data:"):
            line = line[5:].strip()
        if not line or line == "[DONE]":
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            if "prompt_eval_count" in obj:
                return int(obj.get("prompt_eval_count") or 0), int(obj.get("eval_count") or 0)
            usage = obj.get("usage")
            if isinstance(usage, dict) and "prompt_tokens" in usage:
                return int(usage.get("prompt_tokens") or 0), int(
                    usage.get("completion_tokens") or 0
                )
    return 0, 0
