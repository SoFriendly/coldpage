import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from coldpage.slots import SlotCache


class FakeLlamaServer:
    """Records slot API calls; writes/reads files like llama-server's --slot-save-path."""

    def __init__(self, directory: Path, fail_restore: bool = False):
        self.calls: list[tuple[str, str]] = []
        self.id_task = 1  # bump to simulate other tasks or a restart
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                raw = json.dumps([{"id": 0, "id_task": outer.id_task}]).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                action = self.path.split("action=")[1]
                outer.calls.append((action, body["filename"]))
                path = directory / body["filename"]
                if action == "save":
                    path.write_bytes(b"state")
                    status, out = 200, {"n_saved": 1}
                elif action == "restore" and path.exists() and not fail_restore:
                    status, out = 200, {"n_restored": 1}
                else:
                    status, out = 400, {"error": "missing"}
                raw = json.dumps(out).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self):
        self.httpd.shutdown()


class SlotCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _turn(self, cache, key):
        cache.before_request(key)
        cache.after_request(key)

    def test_saves_on_switch_and_restores_on_return(self):
        server = FakeLlamaServer(self.dir)
        try:
            cache = SlotCache(server.url, self.dir)
            fa, fb = SlotCache.filename("A"), SlotCache.filename("B")
            self._turn(cache, "A")
            self._turn(cache, "A")  # same conversation: no slot calls
            self.assertEqual(server.calls, [])
            self._turn(cache, "B")  # A saved; B is new so nothing to restore
            self.assertEqual(server.calls, [("save", fa)])
            self._turn(cache, "A")  # B saved, A restored
            self.assertEqual(server.calls[1:], [("save", fb), ("restore", fa)])
            self._turn(cache, "B")  # A changed since restore: saved again; B restored
            self.assertEqual(server.calls[3:], [("save", fa), ("restore", fb)])
            snap = cache.snapshot()
            self.assertEqual((snap["saves"], snap["restores"], snap["errors"]), (3, 2, 0))
        finally:
            server.close()

    def test_unchanged_conversation_is_not_saved_twice(self):
        server = FakeLlamaServer(self.dir)
        try:
            cache = SlotCache(server.url, self.dir)
            self._turn(cache, "A")
            self._turn(cache, "B")
            cache.before_request("A")  # restore A, but no request runs (e.g. upstream error path)
            cache.before_request("B")  # A was not used since restore: no second save of A
            self.assertEqual([c[0] for c in server.calls], ["save", "save", "restore", "restore"])
        finally:
            server.close()

    def test_failures_never_raise_and_drop_the_bad_file(self):
        server = FakeLlamaServer(self.dir, fail_restore=True)
        try:
            cache = SlotCache(server.url, self.dir)
            self._turn(cache, "A")
            self._turn(cache, "B")
            self._turn(cache, "A")  # restore fails -> logged, forgotten
            self.assertNotIn(SlotCache.filename("A"), cache.saved)
            self.assertEqual(cache.snapshot()["errors"], 1)
        finally:
            server.close()
        empty = self.dir / "empty"
        empty.mkdir()
        dead = SlotCache("http://127.0.0.1:9", empty)  # nothing listening
        self._turn(dead, "A")
        self._turn(dead, "B")
        self.assertEqual(dead.snapshot()["errors"], 1)

    def test_restart_or_foreign_request_does_not_overwrite_saved_state(self):
        server = FakeLlamaServer(self.dir)
        try:
            cache = SlotCache(server.url, self.dir)
            self._turn(cache, "A")
            self._turn(cache, "B")  # A saved
            self._turn(cache, "A")  # B saved, A restored
            server.id_task = 99  # llama-server restarted: the slot no longer holds A
            n = len(server.calls)
            cache.before_request("B")  # must not save the empty slot over A's file
            self.assertEqual(server.calls[n:], [("restore", SlotCache.filename("B"))])
            self.assertEqual(cache.snapshot()["stale_skips"], 1)
        finally:
            server.close()

    def test_size_cap_deletes_least_recently_used(self):
        server = FakeLlamaServer(self.dir)  # each saved file is 5 bytes
        try:
            cache = SlotCache(server.url, self.dir, max_bytes=12)
            for key in ["A", "B", "C", "D"]:
                self._turn(cache, key)
            self.assertEqual(sorted(cache.saved), sorted(SlotCache.filename(k) for k in ["B", "C"]))
            self.assertLessEqual(cache.snapshot()["saved_gb"] * 1e9, 12)
        finally:
            server.close()

    def test_archive_tier_moves_old_files_and_brings_them_back(self):
        server = FakeLlamaServer(self.dir)
        archive = Path(self.tmp.name) / "vault"
        try:
            cache = SlotCache(server.url, self.dir, max_files=1, archive=archive)
            fa = SlotCache.filename("A")
            self._turn(cache, "A")
            self._turn(cache, "B")  # A saved
            self._turn(cache, "C")  # B saved -> A over the cap, moved to the archive
            cache.flush()
            self.assertTrue((archive / fa).exists())
            self.assertFalse((self.dir / fa).exists())
            self.assertIn(fa, cache.archived)
            n = len(server.calls)
            self._turn(cache, "A")  # copied back, then restored
            self.assertTrue((self.dir / fa).exists())
            self.assertFalse((archive / fa).exists())
            self.assertIn(("restore", fa), server.calls[n:])
            snap = cache.snapshot()
            self.assertEqual((snap["archived"] >= 1, snap["unarchived"]), (True, 1))
            # A restarted proxy sees the archived conversations too.
            cache.flush()
            fresh = SlotCache(server.url, self.dir, max_files=1, archive=archive)
            self.assertEqual(set(fresh.archived), set(cache.archived))
        finally:
            server.close()

    def test_keeps_at_most_max_files(self):
        server = FakeLlamaServer(self.dir)
        try:
            cache = SlotCache(server.url, self.dir, max_files=2)
            for key in ["A", "B", "C", "D"]:
                self._turn(cache, key)
            self.assertEqual(len(cache.saved), 2)
            self.assertEqual(len(list(self.dir.glob("coldpage-*.bin"))), 2)
            self.assertNotIn(SlotCache.filename("A"), cache.saved)  # least recently used went first
            # A new cache over the same directory (proxy restart) knows the saved conversations.
            fresh = SlotCache(server.url, self.dir, max_files=2)
            self.assertEqual(set(fresh.saved), set(cache.saved))
            fresh.before_request("C")  # C was saved when D took the slot
            self.assertEqual(server.calls[-1], ("restore", SlotCache.filename("C")))
        finally:
            server.close()

    def test_archive_codec_round_trip_and_fallback(self):
        try:
            import slot_codec  # type: ignore
        except ImportError:
            self.skipTest("optional slot_codec package not installed")
        blob = slot_codec.make_synthetic_slot(n_tokens=64, n_layers=2, n_embd_kv=64, recurrent_tail_bytes=1024)
        archive = Path(self.tmp.name) / "vault_codec"
        server = FakeLlamaServer(self.dir)
        try:
            cache = SlotCache(server.url, self.dir, max_files=1, archive=archive, archive_codec="near-lossless")
            fa = SlotCache.filename("A")
            self._turn(cache, "A")
            self._turn(cache, "B")  # FakeLlamaServer writes dummy 5B; replace A with a real synthetic slot
            (self.dir / fa).write_bytes(blob)
            self._turn(cache, "C")  # pushes A into archive -> compressed to .ctxvid
            cache.flush()
            ctxvid = archive / Path(fa).with_suffix(".ctxvid").name
            self.assertTrue(ctxvid.exists())
            self.assertLess(ctxvid.stat().st_size, len(blob))
            self.assertIn(fa, cache.archived)

            # Restarted proxy discovers .ctxvid archives transparently
            fresh = SlotCache(server.url, self.dir, max_files=1, archive=archive, archive_codec="near-lossless")
            self.assertIn(fa, fresh.archived)
            self._turn(fresh, "A")  # decodes .ctxvid -> .bin and restores
            self.assertTrue((self.dir / fa).exists())
            self.assertEqual((self.dir / fa).stat().st_size, len(blob))
            self.assertFalse(ctxvid.exists())
        finally:
            server.close()


if __name__ == "__main__":
    unittest.main()
