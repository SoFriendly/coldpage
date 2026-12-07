"""Per-conversation save/restore of llama-server slot state.

A single-slot llama-server keeps the processed prompt of the last request only, plus an in-memory
prompt cache (--cache-ram) that is lost on every restart. When a conversation's state is gone, its
next turn re-processes the whole prompt: about 70 s for a 30k-token conversation on an M4 Pro.

SlotCache keeps one saved state file per conversation, using llama-server's slot API
(POST /slots/{id}?action=save|restore, which needs `llama-server --slot-save-path DIR`):

- before a request for conversation K, if the slot holds another conversation J, J's state is
  saved first (only when J ran since its last save, and only if the slot's id_task shows nothing
  else used the slot since, e.g. a server restart), then K's saved state, if any, is restored;
- after the request the slot holds K.

Only switches cost anything. Saved files stay in `directory` (the fast tier, which must be
llama-server's --slot-save-path) up to `max_bytes` / `max_files`. Beyond that the least recently
used are moved to `archive` (a slower, larger disk) by a background thread, or deleted when there is
no archive; the archive is itself capped at `archive_max_bytes`. An archived conversation is copied
back to the fast tier when it returns. State files survive restarts of llama-server and the proxy.
Any failure is logged and ignored, so the cache can never break a request.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import queue
import shutil
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

GB = 1_000_000_000


def _scan(directory: Path | None, *, include_ctxvid: bool = False) -> dict[str, float]:
    if directory is None or not directory.is_dir():
        return {}
    found: dict[str, float] = {
        p.name: p.stat().st_mtime for p in directory.glob("coldpage-*.bin") if p.is_file()
    }
    if include_ctxvid:
        for p in directory.glob("coldpage-*.ctxvid"):
            if p.is_file():
                bin_name = p.with_suffix(".bin").name
                found.setdefault(bin_name, p.stat().st_mtime)
    return found


def _ctxvid_name(bin_name: str) -> str:
    return Path(bin_name).with_suffix(".ctxvid").name


def _load_slot_codec():
    """Dynamically import optional `slot_codec` package if installed (zero hard dependency)."""
    try:
        import slot_codec  # type: ignore

        return slot_codec
    except ImportError:
        return None


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


class SlotCache:
    def __init__(
        self,
        server_url: str,
        directory: str | os.PathLike,
        *,
        slot_id: int = 0,
        max_files: int = 64,
        max_bytes: int = 16 * GB,
        archive: str | os.PathLike | None = None,
        archive_max_bytes: int = 200 * GB,
        archive_codec: str | None = None,
    ):
        parsed = urlparse(server_url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 80
        self.directory = Path(directory)
        self.archive = Path(archive) if archive else None
        if self.archive is not None:
            self.archive.mkdir(parents=True, exist_ok=True)
        self.slot_id = slot_id
        self.max_files = max(1, max_files)
        self.max_bytes = max(1, max_bytes)
        self.archive_max_bytes = max(1, archive_max_bytes)
        self.archive_codec = None if (not archive_codec or archive_codec == "none") else archive_codec
        self.lock = threading.RLock()
        self.current: str | None = None  # conversation whose state is in the slot
        self.dirty = False  # slot changed since `current` was last saved
        self.current_task: int | None = None  # slot's id_task right after `current`'s last request
        # file name -> last use time, per tier; files left by an earlier run are reused.
        self.saved: dict[str, float] = _scan(self.directory)
        self.archived: dict[str, float] = _scan(self.archive, include_ctxvid=True)
        self.stats = {
            "saves": 0,
            "restores": 0,
            "save_ms": 0.0,
            "restore_ms": 0.0,
            "errors": 0,
            "stale_skips": 0,  # slot no longer held `current` (server restart or a request around us)
            "archived": 0,  # files moved to the archive tier
            "archived_compressed": 0,  # files compressed with optional slot-codec
            "archived_raw_bytes": 0,
            "archived_compressed_bytes": 0,
            "unarchived": 0,  # files copied/decompressed back from the archive tier
            "unarchive_ms": 0.0,
            "deleted": 0,
        }
        self._moves: queue.Queue[str] = queue.Queue()
        self._mover = threading.Thread(target=self._move_worker, daemon=True)
        self._mover.start()

    @staticmethod
    def filename(key: str) -> str:
        return "coldpage-" + hashlib.blake2s(key.encode("utf-8"), digest_size=8).hexdigest() + ".bin"

    # ---------------------------------------------------------------- llama-server calls

    def _call(self, action: str, key: str) -> dict | None:
        body = json.dumps({"filename": self.filename(key)})
        conn = http.client.HTTPConnection(self.host, self.port, timeout=600)
        try:
            conn.request(
                "POST", f"/slots/{self.slot_id}?action={action}", body, {"Content-Type": "application/json"}
            )
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {raw[:300]!r}")
            return json.loads(raw)
        except (OSError, RuntimeError, ValueError) as exc:
            self.stats["errors"] += 1
            print(f"coldpage slot cache: {action} {key!r} failed: {exc}", file=sys.stderr)
            return None
        finally:
            conn.close()

    def _slot_task(self) -> int | None:
        """The slot's id_task: it changes with every task and restarts with the server."""
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            conn.request("GET", "/slots")
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                return None
            for slot in json.loads(raw):
                if slot.get("id") == self.slot_id:
                    return slot.get("id_task")
        except (OSError, ValueError):
            return None
        finally:
            conn.close()
        return None

    # ---------------------------------------------------------------- tiers

    def _hot_bytes(self) -> int:
        return sum(_size(self.directory / name) for name in self.saved)

    def _evict(self) -> None:
        """Keep the fast tier within its caps; the newest file always stays."""
        while len(self.saved) > 1 and (len(self.saved) > self.max_files or self._hot_bytes() > self.max_bytes):
            name = min(self.saved, key=self.saved.get)
            del self.saved[name]
            if self.archive is not None:
                self._moves.put(name)
            else:
                self._unlink(self.directory / name)

    def _unlink(self, path: Path) -> None:
        try:
            path.unlink()
            self.stats["deleted"] += 1
        except OSError:
            pass

    def _move_worker(self) -> None:
        while True:
            name = self._moves.get()
            try:
                self._archive_one(name)
            except OSError as exc:
                self.stats["errors"] += 1
                print(f"coldpage slot cache: archiving {name} failed: {exc}", file=sys.stderr)
            finally:
                self._moves.task_done()

    def _archive_disk_path(self, name: str) -> Path:
        assert self.archive is not None
        ctxvid = self.archive / _ctxvid_name(name)
        if ctxvid.exists():
            return ctxvid
        return self.archive / name

    def _archive_one(self, name: str) -> None:
        src = self.directory / name
        if not src.exists():
            return
        assert self.archive is not None
        dst_name = name
        compressed_ok = False
        raw_len = _size(src)
        out_len = raw_len

        sc = _load_slot_codec() if self.archive_codec else None
        if sc is not None and self.archive_codec in sc.PRESETS:
            codec_name, quality, _ = sc.PRESETS[self.archive_codec]
            backend = sc.detect_hevc_backend("auto")
            if codec_name == "hevc10" and backend == "cpu":
                codec_name = "q8-zstd"
            dst_name = _ctxvid_name(name)
            tmp = self.archive / (dst_name + ".partial")
            try:
                blob = src.read_bytes()
                encoded = sc.encode_slot(codec_name, blob, hevc_quality=quality or 65, backend=backend)
                tmp.write_bytes(encoded)
                raw_len = len(blob)
                out_len = len(encoded)
                compressed_ok = True
            except Exception as exc:
                tmp.unlink(missing_ok=True)
                print(
                    f"coldpage slot cache: slot-codec ({self.archive_codec}) failed on {name} ({exc}); falling back to raw copy",
                    file=sys.stderr,
                )
                dst_name = name

        if not compressed_ok:
            tmp = self.archive / (dst_name + ".partial")
            shutil.copyfile(src, tmp)  # slow disk: done outside the lock

        with self.lock:
            if name in self.saved:
                # The conversation came back and was saved again meanwhile: keep the fresh file.
                tmp.unlink(missing_ok=True)
                return
            os.replace(tmp, self.archive / dst_name)
            # Remove any stale sibling representation (.bin vs .ctxvid)
            other = self.archive / (name if dst_name != name else _ctxvid_name(name))
            other.unlink(missing_ok=True)
            self._unlink(src)
            self.stats["deleted"] -= 1  # a move, not a deletion
            self.archived[name] = time.time()
            self.stats["archived"] += 1
            if compressed_ok:
                self.stats["archived_compressed"] += 1
                self.stats["archived_raw_bytes"] += raw_len
                self.stats["archived_compressed_bytes"] += out_len
            while (
                len(self.archived) > 1
                and sum(_size(self._archive_disk_path(n)) for n in self.archived) > self.archive_max_bytes
            ):
                old = min(self.archived, key=self.archived.get)
                del self.archived[old]
                self._unlink(self._archive_disk_path(old))

    def _unarchive(self, name: str) -> bool:
        t0 = time.perf_counter()
        assert self.archive is not None
        disk_path = self._archive_disk_path(name)
        tmp = self.directory / (name + ".partial")
        try:
            if disk_path.suffix == ".ctxvid":
                sc = _load_slot_codec()
                if sc is None:
                    raise OSError("slot_codec is not installed; cannot decode archived .ctxvid")
                rebuilt = sc.auto_decode_slot(disk_path.read_bytes(), backend="auto")
                tmp.write_bytes(rebuilt)
            else:
                shutil.copyfile(disk_path, tmp)
            os.replace(tmp, self.directory / name)
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            self.stats["errors"] += 1
            print(f"coldpage slot cache: unarchiving {name} failed: {exc}", file=sys.stderr)
            return False
        self._unlink(disk_path)
        self.stats["deleted"] -= 1
        self.archived.pop(name, None)
        self.saved[name] = time.time()
        self.stats["unarchived"] += 1
        self.stats["unarchive_ms"] += (time.perf_counter() - t0) * 1000
        self._evict()
        return True

    def flush(self) -> None:
        """Wait for pending archive moves (tests, shutdown)."""
        self._moves.join()

    # ---------------------------------------------------------------- request hooks

    def before_request(self, key: str) -> None:
        """Make the slot hold `key`'s state, saving the previous conversation if needed."""
        with self.lock:
            if self.current == key:
                return
            if self.current is not None and self.dirty and self._slot_task() != self.current_task:
                # The slot no longer holds `current`; saving now would overwrite its good file.
                self.stats["stale_skips"] += 1
                self.dirty = False
            if self.current is not None and self.dirty:
                t0 = time.perf_counter()
                if self._call("save", self.current) is not None:
                    self.stats["saves"] += 1
                    self.stats["save_ms"] += (time.perf_counter() - t0) * 1000
                    self.saved[self.filename(self.current)] = time.time()
                    self._evict()
            self.current, self.dirty = key, False
            name = self.filename(key)
            if name not in self.saved and name in self.archived:
                self._unarchive(name)
            if name in self.saved:
                t0 = time.perf_counter()
                if self._call("restore", key) is not None:
                    self.stats["restores"] += 1
                    self.stats["restore_ms"] += (time.perf_counter() - t0) * 1000
                    self.saved[name] = time.time()
                else:
                    self.saved.pop(name, None)

    def after_request(self, key: str) -> None:
        with self.lock:
            self.current, self.dirty = key, True
            self.current_task = self._slot_task()

    def snapshot(self) -> dict:
        with self.lock:
            return {
                **{k: round(v, 1) if isinstance(v, float) else v for k, v in self.stats.items()},
                "archive_codec": self.archive_codec or "none",
                "conversations_saved": len(self.saved),
                "saved_gb": round(self._hot_bytes() / GB, 2),
                "conversations_archived": len(self.archived),
                "current": self.filename(self.current) if self.current else None,
            }
