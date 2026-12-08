"""Coldpage CLI: KV-prefix-stable context paging proxy, AST code outliner, and stdio MCP server."""

import argparse
from pathlib import Path

from .project import compress, utf8_size


def run_server(root):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    server = FastMCP("coldpage")

    @server.tool(
        structured_output=False,
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
    )
    def compress_code(
        path: str = ".",
        max_bytes: int = 12000,
        changed_only: bool = False,
        focus: str | None = None,
    ) -> str:
        """Read a compact outline of Python, JS/JSX or TS/TSX in a Git working tree. Use for multi-file orientation before opening exact source lines. Supply the absolute checkout, directory or file, or a path relative to the configured server root. max_bytes limits the whole UTF-8 reply body. Set changed_only after edits for just the files changed from HEAD, including new and deleted files. Supply focus with issue text or a symbol for bounded verbatim source excerpts."""
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        return compress(
            root / path, max_bytes, allowed_root=root, changed_only=changed_only, focus=focus
        )

    server.run(transport="stdio")


def main():
    parser = argparse.ArgumentParser(prog="coldpage", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    outline = commands.add_parser("outline", help="print a bounded working-tree outline")
    outline.add_argument("--focus", help="select verbatim source excerpts for an issue or symbol")
    outline.add_argument("path", nargs="?", default=".")
    outline.add_argument(
        "--changed",
        action="store_true",
        help="only files changed from HEAD, including untracked files",
    )
    outline.add_argument(
        "--budget", type=int, default=12000, help="UTF-8 bytes, or tokens with --tokenizer"
    )
    outline.add_argument(
        "--tokenizer",
        type=Path,
        help="local Hugging Face tokenizer.json (requires the tokens extra)",
    )
    server = commands.add_parser("mcp", help="serve compress_code on stdio")
    server.add_argument(
        "--root", type=Path, default=Path.cwd(), help="directory this server may read"
    )
    proxy = commands.add_parser(
        "proxy", help="run a local Ollama/OpenAI-compatible Context Virtual Memory proxy"
    )
    proxy.add_argument("--host", default="127.0.0.1", help="bind host (default: 127.0.0.1)")
    proxy.add_argument("--port", type=int, default=11435, help="bind port (default: 11435)")
    proxy.add_argument(
        "--upstream",
        default="http://127.0.0.1:11434",
        help="upstream Ollama/OpenAI base URL (default: http://127.0.0.1:11434)",
    )
    proxy.add_argument(
        "--mode",
        choices=["vm", "compact"],
        default="vm",
        help="vm = 3-zone Context Virtual Memory (default); compact = stateless session compactor",
    )
    proxy.add_argument(
        "--preset",
        choices=["default", "agent", "hermes", "hybrid", "splash"],
        default="default",
        help="budget preset: default (chat: 8.5k/3.8k/12k, epistemic off); agent (coding-agent tool loops "
        "with large system/tool envelopes: 28k/6k/38k, epistemic on; alias: hermes); hybrid (hybrid "
        "linear-attention models with a small KV cache, e.g. Qwen3.5+/Qwen4: 48k/20k/64k, prefix-stable "
        "Zone 2 with sticky recall and dropped reasoning); splash (Splash + 1M hybrid block-sparse models "
        "with large in-RAM KV: 96k/32k/120k, prefix-stable Zone 2 with sticky recall and dropped reasoning)",
    )
    proxy.add_argument(
        "--soft-limit",
        type=int,
        default=None,
        help="epoch trigger (vm) or soft compaction limit (compact) in tokens",
    )
    proxy.add_argument(
        "--target-limit",
        type=int,
        default=None,
        help="working window target after epoch commit / compaction in tokens",
    )
    proxy.add_argument(
        "--hard-limit",
        type=int,
        default=None,
        help="hard active prompt ceiling in tokens",
    )
    proxy.add_argument(
        "--recall-budget",
        type=int,
        default=None,
        help="max transient tokens for automatic Zone 3 page-in (vm mode)",
    )
    proxy.add_argument(
        "--epoch-budget",
        type=int,
        default=None,
        help="max pinned Zone 1 epoch tokens before major snapshot compaction",
    )
    proxy.add_argument("--keep-recent", type=int, default=None, help="verbatim recent messages to keep")
    proxy.add_argument(
        "--epistemic",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="vm mode: pin append-only EpistemicState epochs (DECISION/RULED_OUT/...) in Zone 1; "
        "default on for --preset agent, off for --preset default",
    )
    proxy.add_argument(
        "--sticky-recall",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="vm mode: keep each user turn exactly as sent (recall block included) while it stays in "
        "Zone 2, so prompts only grow at the tail between epochs (off by default: on Qwen4 + llama.cpp, "
        "llama-server already reused the rewritten prompts, and sticky recall only made them longer)",
    )
    proxy.add_argument(
        "--zone2-thinking",
        choices=["last", "drop", "keep"],
        default=None,
        help="vm mode: reasoning kept in Zone 2: last = newest message only (default), drop = none "
        "(default for --preset hybrid), keep = all",
    )
    proxy.add_argument(
        "--slot-cache",
        type=Path,
        help="llama-server upstream only: save each conversation's slot state to this directory when "
        "another conversation takes the slot, and restore it when the conversation returns; start "
        "llama-server with --slot-save-path pointing at the same directory",
    )
    proxy.add_argument(
        "--slot-cache-server",
        help="llama-server base URL for --slot-cache (default: --upstream)",
    )
    proxy.add_argument(
        "--slot-cache-max-gb",
        type=float,
        default=16.0,
        help="size cap for saved conversations in --slot-cache, least recently used leave first (default: 16)",
    )
    proxy.add_argument(
        "--slot-cache-max", type=int, default=64, help="most saved conversations in --slot-cache (default: 64)"
    )
    proxy.add_argument(
        "--slot-cache-archive",
        type=Path,
        help="move conversations past the --slot-cache caps to this (slower, larger) directory instead of "
        "deleting them; they are copied back when the conversation returns",
    )
    proxy.add_argument(
        "--slot-cache-archive-max-gb", type=float, default=200.0, help="size cap for --slot-cache-archive (default: 200)"
    )
    proxy.add_argument(
        "--slot-cache-codec",
        choices=["none", "balanced", "high", "ultra", "near-lossless", "lossless"],
        default="none",
        help="optional slot-codec preset for compressing cold files in --slot-cache-archive (requires slot-codec installed; default: none)",
    )
    proxy.add_argument("--tokenizer", type=Path, help="optional Hugging Face tokenizer.json")
    proxy.add_argument("--log", type=Path, help="optional JSONL path for telemetry")
    proxy.add_argument(
        "--watch",
        action="store_true",
        help="gracefully shut down when package .py files change (for auto-reload under launchd/KeepAlive)",
    )
    args = parser.parse_args()
    try:
        if args.command == "mcp":
            root = args.root.resolve(strict=True)
            if not root.is_dir():
                parser.error("--root must be a directory")
            run_server(root)
            return
        if args.command == "proxy":
            from .proxy import VMRouter, create_proxy_server
            from .session import SessionCompactor
            from .slots import SlotCache

            slot_cache = None
            if args.slot_cache:
                args.slot_cache.mkdir(parents=True, exist_ok=True)
                slot_cache = SlotCache(
                    args.slot_cache_server or args.upstream,
                    args.slot_cache,
                    max_files=args.slot_cache_max,
                    max_bytes=int(args.slot_cache_max_gb * 1e9),
                    archive=args.slot_cache_archive,
                    archive_max_bytes=int(args.slot_cache_archive_max_gb * 1e9),
                    archive_codec=(None if args.slot_cache_codec == "none" else args.slot_cache_codec),
                )

            measure = None
            if args.tokenizer:
                try:
                    from tokenizers import Tokenizer
                except ImportError:
                    parser.error("Install coldpage[tokens] to use --tokenizer")
                tokenizer = Tokenizer.from_file(str(args.tokenizer))
                tokenizer.no_truncation()
                tokenizer.no_padding()

                def measure(text):
                    return len(tokenizer.encode(text, add_special_tokens=False).ids)

            agent_preset = dict(
                soft_limit=28000,
                target_limit=6000,
                hard_limit=38000,
                epoch_budget=3000,
                recall_budget=2400,
                keep_recent=6,
            )
            presets = {
                "default": dict(
                    soft_limit=8500,
                    target_limit=3800,
                    hard_limit=12000,
                    epoch_budget=2400,
                    recall_budget=1600,
                    keep_recent=4,
                ),
                "agent": agent_preset,
                "hermes": agent_preset,
                "hybrid": dict(
                    soft_limit=48000,
                    target_limit=20000,
                    hard_limit=64000,
                    epoch_budget=3000,
                    recall_budget=4000,
                    keep_recent=8,
                ),
                "splash": dict(
                    soft_limit=96000,
                    target_limit=32000,
                    hard_limit=120000,
                    epoch_budget=3000,
                    recall_budget=6000,
                    keep_recent=6,
                ),
            }
            cfg = presets[args.preset].copy()
            for field in cfg:
                val = getattr(args, field)
                if val is not None:
                    cfg[field] = val

            if args.mode == "vm":
                is_agent = args.preset in ("agent", "hermes")
                is_prefix_stable = args.preset in ("hybrid", "splash")
                router = VMRouter(
                    epoch_trigger=cfg["soft_limit"],
                    working_target=cfg["target_limit"],
                    hard_limit=cfg["hard_limit"],
                    epoch_budget=cfg["epoch_budget"],
                    recall_budget=cfg["recall_budget"],
                    keep_recent=cfg["keep_recent"],
                    measure=measure,
                    epistemic=is_agent if args.epistemic is None else args.epistemic,
                    sticky_recall=is_prefix_stable if args.sticky_recall is None else args.sticky_recall,
                    freeze_zone2=is_prefix_stable,
                    zone2_thinking=args.zone2_thinking or ("drop" if is_prefix_stable else "last"),
                )
                httpd = create_proxy_server(
                    listen_host=args.host,
                    listen_port=args.port,
                    upstream_url=args.upstream,
                    vm_router=router,
                    log_path=args.log,
                    slot_cache=slot_cache,
                )
            else:
                compactor = SessionCompactor(
                    soft_limit=cfg["soft_limit"],
                    target_limit=cfg["target_limit"],
                    hard_limit=cfg["hard_limit"],
                    keep_recent=cfg["keep_recent"],
                    measure=measure,
                )
                httpd = create_proxy_server(
                    listen_host=args.host,
                    listen_port=args.port,
                    upstream_url=args.upstream,
                    compactor=compactor,
                    log_path=args.log,
                    slot_cache=slot_cache,
                )
            import sys

            print(
                f"coldpage proxy ({args.mode}, preset={args.preset}) listening on http://{args.host}:{args.port} -> {args.upstream} "
                f"(trigger={cfg['soft_limit']}, target={cfg['target_limit']}, hard={cfg['hard_limit']})",
                file=sys.stderr,
                flush=True,
            )
            if args.watch:
                import threading
                import time

                pkg_dir = Path(__file__).resolve().parent

                def _snapshot_mtimes():
                    return {p.name: p.stat().st_mtime_ns for p in pkg_dir.glob("*.py") if p.exists()}

                baseline = _snapshot_mtimes()

                def _watch_loop():
                    while True:
                        time.sleep(2.0)
                        if _snapshot_mtimes() != baseline:
                            print(
                                "coldpage proxy: source change detected; finishing in-flight requests, then reloading...",
                                file=sys.stderr,
                                flush=True,
                            )
                            httpd.shutdown()
                            return

                threading.Thread(target=_watch_loop, daemon=True).start()
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                httpd.server_close()
            return
        measure = utf8_size
        if args.tokenizer:
            try:
                from tokenizers import Tokenizer
            except ImportError:
                parser.error("Install coldpage[tokens] to use --tokenizer")
            try:
                tokenizer = Tokenizer.from_file(str(args.tokenizer))
                tokenizer.no_truncation()
                tokenizer.no_padding()
            except Exception as error:
                parser.error(f"Cannot load tokenizer: {error}")

            def measure(text):
                return len(tokenizer.encode(text, add_special_tokens=False).ids)

        packet = compress(
            args.path, args.budget, measure, changed_only=args.changed, focus=args.focus
        )
        import sys

        sys.stdout.buffer.write(packet.encode("utf-8"))
    except (OSError, ValueError) as error:
        parser.exit(2, f"coldpage: {error}\n")


if __name__ == "__main__":
    main()
