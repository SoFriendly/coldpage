import http.client
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from coldpage.proxy import VMRouter, create_proxy_server


class SlowUpstream(BaseHTTPRequestHandler):
    """Streams a chat reply in chunks over ~1.5 s."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for i in range(5):
            line = json.dumps({"message": {"role": "assistant", "content": f"part{i} "}, "done": i == 4}) + "\n"
            data = line.encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()
            time.sleep(0.3)
        self.wfile.write(b"0\r\n\r\n")


class ProxyDrainTests(unittest.TestCase):
    def test_stopping_the_proxy_lets_in_flight_streams_finish(self):
        upstream = ThreadingHTTPServer(("127.0.0.1", 0), SlowUpstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        proxy = create_proxy_server(
            listen_port=0,
            upstream_url=f"http://127.0.0.1:{upstream.server_address[1]}",
            vm_router=VMRouter(),
        )
        serve = threading.Thread(target=proxy.serve_forever, daemon=True)
        serve.start()
        result = {}

        def client():
            conn = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=10)
            body = json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
            conn.request("POST", "/api/chat", body, {"Content-Type": "application/json"})
            result["body"] = conn.getresponse().read().decode()

        c = threading.Thread(target=client)
        c.start()
        time.sleep(0.5)  # the stream is in progress
        proxy.shutdown()  # what --watch does on a source change
        proxy.server_close()  # must wait for the in-flight request
        # The process exits right after server_close() on a reload, so the stream has to be
        # complete by now, not merely still running in a background thread.
        finished_before_close_returned = not c.is_alive()
        c.join(timeout=10)
        self.assertTrue(finished_before_close_returned)
        upstream.shutdown()
        self.assertIn("part4", result.get("body", ""))
        self.assertEqual(result["body"].count("part"), 5)


if __name__ == "__main__":
    unittest.main()
