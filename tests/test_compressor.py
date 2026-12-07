import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from coldpage.project import compress


class Repo:
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve() / "repo"
        self.root.mkdir()
        self.git("init", "-q")

    def git(self, *args):
        subprocess.run(["git", "-C", self.root, *args], check=True, capture_output=True)

    def write(self, name, text):
        p = self.root / name
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text(text)
        return p

    def commit(self):
        self.git("add", "-A")
        self.git(
            "-c", "user.name=Test", "-c", "user.email=test@localhost", "commit", "-qm", "fixture"
        )


class WorkingTreeTests(Repo, unittest.TestCase):
    def test_current_source_locations_and_filters(self):
        self.write(".gitignore", "local.py\n")
        self.write(".gitattributes", "vendor/** -code-compress\n")
        self.write("main.py", "def score(x):\n    return x + 41\n")
        self.commit()
        self.write("main.py", "# changed\ndef score(x):\n    return x + 42\n")
        self.write("src/Ω.tsx", "export const View = () => <p>café</p>;")
        self.write("bad.py", "def incomplete(")
        self.write("local.py", "IGNORED = 1")
        self.write("vendor/copied.js", "const OMIT = 1;")
        packet = compress(self.root, 9000)
        for fragment in [
            "L2 def score(x)",
            "L3 return x + 42",
            "View =",
            "<p>café</p>",
            "1 skipped",
            "bad.py",
        ]:
            self.assertIn(fragment, packet)
        for fragment in ["41", "local.py", "copied.js"]:
            self.assertNotIn(fragment, packet)
        self.assertNotIn("main.py", compress(self.root / "src", 2000))

    def test_changed_files(self):
        self.write("keep.py", "x = 0")
        self.write("edit.py", "x = 1")
        self.write("remove.py", "x = 1")
        self.commit()
        self.assertIn("0 parsed", compress(self.root, 1000, changed_only=True))
        self.write("edit.py", "x = 2")
        self.git("add", "edit.py")
        (self.root / "remove.py").unlink()
        self.write("new.ts", "export const retry = 3;")
        packet = compress(self.root, 3000, changed_only=True)
        for fragment in ["edit.py", "x = 2", "remove.py", "[deleted]", "new.ts", "retry = 3"]:
            self.assertIn(fragment, packet)
        self.assertNotIn("keep.py", packet)
        self.assertIn("[deleted]", compress(self.root / "remove.py", 1000, changed_only=True))
        self.assertNotIn("[deleted]", compress(self.root, 3000))

    def test_limits_and_ts_guards(self):
        self.write(
            "[abc]/app.ts", "export class Gate {\n allow(n:number) { if(n>4) return true; }\n}\n"
        )
        self.write("a/app.ts", "throw new Error('unrelated');")
        scope = self.root / "[abc]"
        large = compress(scope, 5000, changed_only=True)
        self.assertIn("L2 [(n>4)] return true;", large)
        self.assertNotIn("unrelated", large)
        for limit in [240, 255, 300, 325]:
            small = compress(scope, limit)
            self.assertLessEqual(len(small.encode()), limit)
            self.assertEqual(small, compress(scope, limit))
        with self.assertRaises(ValueError):
            compress(scope, 8)

    def test_never_follow_tracked_parent_replaced_by_symlink(self):
        self.write("src/note.py", "local = 1")
        self.commit()
        outside = Path(self.tmp.name) / "outside"
        outside.mkdir()
        (outside / "note.py").write_text("SHOULD_STAY_OUTSIDE = 999")
        (self.root / "src/note.py").unlink()
        (self.root / "src").rmdir()
        (self.root / "src").symlink_to(outside, target_is_directory=True)
        (self.root / "alias.py").symlink_to(outside / "note.py")
        packet = compress(self.root, 2500)
        self.assertNotIn("SHOULD_STAY_OUTSIDE", packet)
        with self.assertRaises(ValueError):
            compress(self.root / "src/note.py", 1000, allowed_root=self.root)

    def test_focused_packet_returns_exact_lines_inside_budget(self):
        source = "export function parseView(n: number) {\n  // preserve indentation\n  return n + 42;\n}\n"
        self.write("app.ts", source)
        self.write("other.py", "x = 5")
        packet = compress(self.root, 350, focus="parse_view")
        self.assertIn('FILE "app.ts"\nL1\n' + source, packet)
        self.assertNotIn("other.py", packet)
        self.assertLessEqual(len(packet.encode()), 350)
        self.assertIn("No matching source terms", compress(self.root, 160, focus="absentSymbol"))
        with self.assertRaises(ValueError):
            compress(self.root, 350, focus="  ")
        self.write("big.py", "def counter():\n    value = '" + "X" * 5000 + "'\n    return 73\n")
        self.assertIn("    return 73", compress(self.root, 225, focus="counter"))

    def test_exact_symbol_keeps_decorators_and_contiguous_implementation(self):
        self.write(
            "sample.py",
            '@staticmethod\ndef format_score(n):\n    """'
            + "documentation " * 200
            + '"""\n    if n:\n        return n + 41\n\n    return 0\n',
        )
        self.write("irrelevant.py", "def score():\n    return 3\n")
        packet = compress(self.root, 260, focus="format_score")
        self.assertIn(
            "L1\n@staticmethod\ndef format_score(n):\nL4\n    if n:\n        return n + 41\n\n    return 0",
            packet,
        )
        self.assertNotIn("irrelevant.py", packet)
        self.assertNotIn("documentation", packet)

    def test_python_encodings(self):
        file = self.root / "a.py"
        file.write_bytes(b"# coding: latin-1\nplace = 'caf\xe9'\n")
        self.assertIn("café", compress(file, 2000))

    def test_pyi_stub_does_not_shadow_implementation_and_def_prefix_matches(self):
        self.write(
            "pkg/more.py",
            "def chunked_even(iterable, n):\n"
            "    if n < 0:\n"
            "        raise ValueError('n must be at least 0')\n"
            "    yield from iterable\n",
        )
        self.write("pkg/more.pyi", "def chunked_even(iterable: object, n: int) -> object: ...\n")
        exact = compress(self.root, 600, focus="def chunked_even")
        self.assertIn('FILE "pkg/more.py"', exact)
        self.assertIn("yield from iterable", exact)
        self.assertNotIn("more.pyi", exact)
        issue = compress(
            self.root,
            600,
            focus="chunked_even mishandles negative sizes and should raise ValueError",
        )
        self.assertIn('FILE "pkg/more.py"', issue)
        self.assertIn("if n < 0:\n        raise ValueError('n must be at least 0')\n    yield from iterable", issue)
        self.assertNotIn("more.pyi", issue)

    def test_alphanumeric_and_contiguous_class_method_focus(self):
        self.write(
            "strutils.py",
            "def bytes2human(nbytes, ndigits=0):\n"
            "    abs_bytes = abs(nbytes)\n"
            "    if abs_bytes >= 1024:\n"
            "        return f'{nbytes / 1024:.{ndigits}f}K'\n"
            "    return f'{nbytes}B'\n\n"
            "def unrelated():\n"
            "    return 1\n",
        )
        self.write(
            "setutils.py",
            "class IndexedSet:\n"
            "    def __getitem__(self, index):\n"
            "        if isinstance(index, slice):\n"
            "            return self._slice(index)\n"
            "        return self.item_list[index]\n\n"
            "    def clear(self):\n"
            "        self.item_list.clear()\n",
        )
        byte_pkt = compress(
            self.root,
            600,
            focus="The human-readable byte size formatter renders 1024 bytes as 1024B.",
        )
        self.assertIn("def bytes2human(nbytes, ndigits=0):", byte_pkt)
        self.assertIn("return f'{nbytes}B'", byte_pkt)
        self.assertNotIn("unrelated", byte_pkt)

        set_pkt = compress(
            self.root,
            600,
            focus="Slicing an IndexedSet returns wrong items.",
        )
        self.assertIn("def __getitem__(self, index):", set_pkt)
        self.assertIn("return self._slice(index)", set_pkt)

    def test_nested_guards_ts_qualified_symbols_switch_and_error_lines(self):
        self.write(
            "nested.py",
            "def check(a, b):\n    if a:\n        if b:\n            return 1\n",
        )
        self.write(
            "gate.ts",
            "export type Mode = 'fast' | 'safe';\n"
            "export class Gate {\n"
            "  allow(n: number, mode: Mode) {\n"
            "    if (n > 0) {\n"
            "      switch (mode) {\n"
            "        case 'safe':\n"
            "          return n > 4;\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "}\n",
        )
        self.write("broken.ts", "const ok = 1;\nfunction bad( {\n")
        outline = compress(self.root, 4000)
        self.assertIn("[a & b] return 1", outline)
        self.assertIn("[(n > 0) & switch (mode) case 'safe'] return n > 4;", outline)
        self.assertIn("[skipped: SyntaxError, line 2]", outline)
        method_pkt = compress(self.root, 600, focus="Gate.allow")
        self.assertIn("allow(n: number, mode: Mode)", method_pkt)
        self.assertIn("return n > 4;", method_pkt)
        type_pkt = compress(self.root, 300, focus="Mode")
        self.assertIn("export type Mode = 'fast' | 'safe';", type_pkt)

    def test_non_git_directory_and_bounded_measure_calls(self):
        plain = Path(self.tmp.name).resolve() / "plain_project"
        plain.mkdir()
        (plain / "mod.py").write_text(
            "\n".join(f"def fn_{i}(x):\n    return x + {i}\n" for i in range(60))
        )
        out = compress(plain, 2000)
        self.assertIn("fn_0", out)
        with self.assertRaises(ValueError):
            compress(plain, 2000, changed_only=True)

        calls = 0

        def counting_measure(text):
            nonlocal calls
            calls += 1
            return len(text.encode("utf-8"))

        pkt = compress(plain, 600, counting_measure, focus="fn_17 returns value")
        self.assertIn("def fn_17(x):", pkt)
        self.assertLess(calls, 40)


class ProtocolTests(Repo, unittest.IsolatedAsyncioTestCase):
    async def test_agent_receives_same_packet_as_cli(self):
        self.write("view.js", "export function lookup() { return 19; }")
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "coldpage.cli", "mcp", "--root", str(self.root)],
        )
        async with stdio_client(params) as (rd, wr), ClientSession(rd, wr) as session:
            await session.initialize()
            tools = await session.list_tools()
            self.assertEqual([t.name for t in tools.tools], ["compress_code"])
            result = await session.call_tool("compress_code", {"path": ".", "max_bytes": 900})
            cli = subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "coldpage.cli",
                    "outline",
                    self.root,
                    "--budget",
                    "900",
                ]
            )
            self.assertFalse(result.isError)
            self.assertEqual(result.content[0].text.encode(), cli)
            self.assertIn(b"return 19;", cli)
            focused = await session.call_tool(
                "compress_code", {"focus": "lookup", "max_bytes": 300}
            )
            self.assertFalse(focused.isError)
            self.assertIn("export function lookup()", focused.content[0].text)
            denied = await session.call_tool("compress_code", {"path": ".."})
            self.assertTrue(denied.isError)
            self.assertIn("outside", denied.content[0].text)
