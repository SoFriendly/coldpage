import http.client
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from coldpage.proxy import (
    ProxyStats,
    VMRouter,
    _extract_usage,
    compact_chat_payload,
    create_proxy_server,
)
from coldpage.session import SessionCompactor, estimate_request_tokens


class SessionCompactorTests(unittest.TestCase):
    def test_passthrough_under_soft_limit(self):
        compactor = SessionCompactor(soft_limit=5000, target_limit=3000, hard_limit=5500)
        messages = [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Fix bug in foo.py"},
            {"role": "assistant", "content": '{"action":"read","path":"foo.py","line":1,"count":20}'},
            {"role": "user", "content": "1: def foo():\n2:     return 1"},
        ]
        res = compactor.compact(messages)
        self.assertFalse(res.compacted)
        self.assertEqual(res.stage, 0)
        self.assertEqual(res.messages, messages)

    def test_stage1_evicts_superseded_reads_and_outlines_code(self):
        big_py = "\n".join(
            f"{i}: def helper_{i}(x):\n{i+1}:     if x > {i}:\n{i+2}:         return x + {i}"
            for i in range(1, 240, 3)
        )
        # Re-read of same file later + edit of another file
        messages = [
            {"role": "system", "content": "Fix the bug."},
            {"role": "user", "content": "Fix billing rounding in billing.py"},
            {
                "role": "assistant",
                "thinking": "Long stale chain of thought " * 150,
                "content": '{"action":"read","path":"billing.py","line":1,"count":80}',
            },
            {"role": "user", "content": big_py},
            {
                "role": "assistant",
                "content": '{"action":"read","path":"utils.py","line":1,"count":80}',
            },
            {"role": "user", "content": big_py},
            {
                "role": "assistant",
                "content": '{"action":"edit","edits":[{"path":"billing.py","old":"a","new":"b"}]}',
            },
            {"role": "user", "content": "Patch applied to billing.py"},
            {
                "role": "assistant",
                "content": '{"action":"read","path":"billing.py","line":1,"count":80}',
            },
            {"role": "user", "content": "1: def billing():\n2:     return 42"},
            {"role": "assistant", "content": '{"action":"test","selector":"tests/test_billing.py"}'},
            {"role": "user", "content": "1 passed in 0.02s"},
        ]
        compactor = SessionCompactor(
            soft_limit=1200, target_limit=900, hard_limit=1400, keep_recent=4, tool_compact_bytes=600
        )
        res = compactor.compact(messages)
        self.assertTrue(res.compacted)
        self.assertLessEqual(res.estimated_after, 1400)
        self.assertNotIn("thinking", res.messages[2])
        # Old read of billing.py was superseded by later edit & re-read
        self.assertIn("evicted stale read billing.py:1+80", res.messages[3]["content"])
        # Old read of utils.py was structurally outlined, not raw full source
        self.assertIn("compacted code read: utils.py:1+80", res.messages[5]["content"])
        # Recent tail stays verbatim
        self.assertEqual(res.messages[-1]["content"], "1 passed in 0.02s")

    def test_stage2_ledger_supersedes_revised_decisions_and_keeps_failures(self):
        big_log = "\n".join(f"test_case_{i} PASSED" for i in range(180))
        fail_log = big_log + "\nFAILED tests/test_math.py::test_zero - AssertionError: expected 0\n"
        messages = [
            {"role": "system", "content": "System prompt."},
            {"role": "user", "content": "Initial task: fix zero handling in math.py"},
            {"role": "user", "content": "The target branch is main."},
            {"role": "assistant", "content": '{"action":"test","selector":"tests/test_math.py"}'},
            {"role": "user", "content": fail_log},
            {"role": "user", "content": "Actually the target branch is now release-v2."},
            {"role": "assistant", "content": '{"action":"read","path":"math.py","line":1,"count":90}'},
            {"role": "user", "content": "\n".join(f"{i}: x_{i} = {i}" for i in range(1, 220))},
            {"role": "assistant", "content": '{"action":"edit","edits":[{"path":"math.py","old":"0","new":"1"}]}'},
            {"role": "user", "content": "Applied"},
            {"role": "assistant", "content": '{"action":"read","path":"math.py","line":1,"count":20}'},
            {"role": "user", "content": "1: def zero():\n2:     return 0"},
        ]
        compactor = SessionCompactor(
            soft_limit=300, target_limit=180, hard_limit=360, keep_recent=2, tool_compact_bytes=300
        )
        res = compactor.compact(messages)
        self.assertTrue(res.compacted)
        self.assertGreaterEqual(res.stage, 2)
        self.assertGreater(res.evicted_messages, 0)
        self.assertLessEqual(res.estimated_after, 360)
        # Ledger is merged into first user prompt to keep turn alternation clean
        merged_first_user = res.messages[1]["content"]
        self.assertIn("FRONTIER SESSION LEDGER", merged_first_user)
        self.assertIn("release-v2", merged_first_user)
        self.assertNotIn("The target branch is main.", merged_first_user)
        self.assertIn("math.py", merged_first_user)
        self.assertIn("FAILED tests/test_math.py::test_zero", merged_first_user)

    def test_stage3_hard_bounds_giant_recent_tool_output(self):
        giant = "\n".join(f"line {i}: " + "x" * 100 for i in range(400))
        messages = [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Inspect output"},
            {"role": "assistant", "content": '{"action":"search","pattern":"foo"}'},
            {"role": "user", "content": giant},
        ]
        compactor = SessionCompactor(
            soft_limit=600, target_limit=400, hard_limit=800, keep_recent=4, tool_compact_bytes=500
        )
        res = compactor.compact(messages)
        self.assertTrue(res.compacted)
        self.assertEqual(res.stage, 3)
        self.assertLessEqual(res.estimated_after, 800)
        self.assertIn("compacted search", res.messages[-1]["content"])

    def test_calibration_updates_bytes_per_token(self):
        compactor = SessionCompactor(bytes_per_token=3.5)
        msgs = [{"role": "user", "content": "a" * 2000}]
        before = estimate_request_tokens(msgs, bytes_per_token=compactor.bytes_per_token)
        compactor.calibrate(msgs, None, provider_prompt_tokens=1000)
        after = estimate_request_tokens(msgs, bytes_per_token=compactor.bytes_per_token)
        self.assertGreater(after, before)

    def test_multi_sentence_paragraph_revision_and_repeated_stateful_compaction(self):
        big_read = "\n".join(f"{i}: x_{i} = {i}" for i in range(1, 200))
        messages = [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Task 1: fix parser. Policy: use tag V1_LEDGER."},
            {"role": "assistant", "content": '{"action":"read","path":"a.py","line":1,"count":150}'},
            {"role": "user", "content": big_read},
            {
                "role": "user",
                "content": "Task 2: fix rates. Actually the header tag is now LEDGER_V2_FINAL instead of V1_LEDGER. Verify with tests.",
            },
            {"role": "assistant", "content": '{"action":"read","path":"b.py","line":1,"count":150}'},
            {"role": "user", "content": big_read},
            {"role": "assistant", "content": '{"action":"test"}'},
            {"role": "user", "content": "OK"},
        ]
        compactor = SessionCompactor(
            soft_limit=300, target_limit=180, hard_limit=360, keep_recent=2, tool_compact_bytes=240
        )
        first = compactor.compact(messages)
        self.assertIn("LEDGER_V2_FINAL", first.messages[1]["content"])
        # Now append more turns to the already-compacted state and compact a second time
        stateful = list(first.messages) + [
            {"role": "assistant", "content": '{"action":"read","path":"c.py","line":1,"count":150}'},
            {"role": "user", "content": big_read},
            {"role": "assistant", "content": '{"action":"test"}'},
            {"role": "user", "content": "OK 2"},
        ]
        second = compactor.compact(stateful)
        self.assertTrue(second.compacted)
        # Should never duplicate the ledger header and must preserve prior decision
        self.assertEqual(second.messages[1]["content"].count("FRONTIER SESSION LEDGER"), 1)
        self.assertIn("LEDGER_V2_FINAL", second.messages[1]["content"])


class ProxyRoundTripTests(unittest.TestCase):
    def test_proxy_payload_compaction_usage_and_stats_in_process(self):
        compactor = SessionCompactor(
            soft_limit=400, target_limit=240, hard_limit=480, keep_recent=2, tool_compact_bytes=260
        )
        stats = ProxyStats()
        big_msg = "\n".join(f"{i}: value_{i} = {i}" for i in range(1, 200))
        payload = {
            "model": "qwen2.5:7b",
            "stream": False,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Fix bug"},
                {"role": "assistant", "content": '{"action":"read","path":"a.py","line":1,"count":100}'},
                {"role": "user", "content": big_msg},
                {"role": "assistant", "content": '{"action":"read","path":"a.py","line":1,"count":100}'},
                {"role": "user", "content": "1: x = 1"},
            ],
        }
        before_len = len(json.dumps(payload))
        event, msgs, tools, _ = compact_chat_payload(payload, "/api/chat", compactor)
        self.assertTrue(event["compacted"])
        self.assertLess(len(json.dumps(payload)), before_len)

        ollama_ndjson = (
            b'{"message":{"content":"hi"},"done":false}\n'
            b'{"message":{"content":""},"done":true,"prompt_eval_count":290,"eval_count":14}\n'
        )
        pt, gt = _extract_usage(ollama_ndjson)
        self.assertEqual((pt, gt), (290, 14))
        openai_sse = b'data: {"usage":{"prompt_tokens":310,"completion_tokens":22}}\ndata: [DONE]\n'
        self.assertEqual(_extract_usage(openai_sse), (310, 22))

        compactor.calibrate(msgs, tools, pt)
        event["provider_prompt_tokens"] = pt
        event["provider_generated_tokens"] = gt
        stats.record(event)
        snap = stats.snapshot(compactor)
        self.assertEqual(snap["requests"], 1)
        self.assertEqual(snap["compacted_requests"], 1)
        self.assertEqual(snap["total_provider_prompt_tokens"], 290)

    def test_proxy_compacts_chat_request_and_reports_stats(self):
        received = []

        class MockUpstream(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n))
                received.append(payload)
                resp = json.dumps(
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "prompt_eval_count": 320,
                        "eval_count": 12,
                        "done": True,
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        try:
            upstream = HTTPServer(("127.0.0.1", 0), MockUpstream)
        except PermissionError:
            self.skipTest("Local socket bind disallowed in this environment")
        u_port = upstream.server_address[1]
        u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        u_thread.start()

        compactor = SessionCompactor(
            soft_limit=500, target_limit=300, hard_limit=600, keep_recent=2, tool_compact_bytes=300
        )
        proxy = create_proxy_server(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream_url=f"http://127.0.0.1:{u_port}",
            compactor=compactor,
        )
        p_port = proxy.server_address[1]
        p_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        p_thread.start()
        try:
            big_msg = "\n".join(f"{i}: value_{i} = {i}" for i in range(1, 200))
            payload = {
                "model": "test",
                "stream": False,
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Fix bug"},
                    {"role": "assistant", "content": '{"action":"read","path":"a.py","line":1,"count":100}'},
                    {"role": "user", "content": big_msg},
                    {"role": "assistant", "content": '{"action":"read","path":"a.py","line":1,"count":100}'},
                    {"role": "user", "content": "1: x = 1"},
                ],
            }
            conn = http.client.HTTPConnection("127.0.0.1", p_port, timeout=10)
            try:
                conn.request("POST", "/api/chat", json.dumps(payload), {"Content-Type": "application/json"})
            except PermissionError:
                self.skipTest("Loopback socket connect disallowed in this environment")
            resp = conn.getresponse()
            body = json.loads(resp.read())
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.getheader("X-Coldpage-Compacted"), "1")
            self.assertEqual(body["message"]["content"], "ok")
            # Upstream saw compacted payload, smaller than original
            self.assertLess(len(json.dumps(received[0])), len(json.dumps(payload)))

            conn.request("GET", "/coldpage/stats")
            sresp = conn.getresponse()
            stats = json.loads(sresp.read())
            self.assertEqual(stats["requests"], 1)
            self.assertEqual(stats["compacted_requests"], 1)
            self.assertEqual(stats["total_provider_prompt_tokens"], 320)
            conn.close()
        finally:
            proxy.shutdown()
            proxy.server_close()
            upstream.shutdown()
            upstream.server_close()

    def test_proxy_streams_sse_chunks_incrementally_and_records_usage(self):
        class MockSSEUpstream(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(n)
                chunks = [
                    b'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n',
                    b'data: {"choices":[{"delta":{"content":"Hermes!"}}]}\n\n',
                    b'data: {"choices":[],"usage":{"prompt_tokens":1420,"completion_tokens":8}}\n\n',
                    b"data: [DONE]\n\n",
                ]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for c in chunks:
                    self.wfile.write(f"{len(c):x}\r\n".encode("ascii") + c + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        try:
            upstream = HTTPServer(("127.0.0.1", 0), MockSSEUpstream)
        except PermissionError:
            self.skipTest("Local socket bind disallowed in this environment")
        u_port = upstream.server_address[1]
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        proxy = create_proxy_server(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream_url=f"http://127.0.0.1:{u_port}",
            vm_router=VMRouter(epoch_trigger=28000, working_target=6000, hard_limit=38000),
        )
        p_port = proxy.server_address[1]
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", p_port, timeout=10)
            payload = {
                "model": "qwen2.5:7b",
                "stream": True,
                "messages": [{"role": "user", "content": "Hi"}],
            }
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    json.dumps(payload),
                    {"Content-Type": "application/json"},
                )
            except PermissionError:
                self.skipTest("Loopback socket connect disallowed in this environment")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.getheader("Content-Type"))
            self.assertIn("Hello ", body)
            self.assertIn("Hermes!", body)
            self.assertIn("[DONE]", body)

            conn.request("GET", "/coldpage/stats")
            stats = json.loads(conn.getresponse().read())
            self.assertEqual(stats["requests"], 1)
            self.assertEqual(stats["total_provider_prompt_tokens"], 1420)
            conn.close()
        finally:
            proxy.shutdown()
            proxy.server_close()
            upstream.shutdown()
            upstream.server_close()
