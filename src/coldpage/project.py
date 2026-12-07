"""Collect working-tree sources from Git without executing project code."""

import io
import os
import stat
import subprocess
import tokenize
from pathlib import Path

from .focus import focused_packet
from .javascript import javascript_scopes
from .outline import Scope, python_scopes, render

KINDS = {
    ".py": "py",
    ".pyi": "py",
    ".js": "js",
    ".jsx": "js",
    ".mjs": "js",
    ".cjs": "js",
    ".ts": "ts",
    ".tsx": "tsx",
    ".mts": "ts",
    ".cts": "ts",
}
MAX_FILE = 2 * 1024 * 1024
SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        "dist",
        "build",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".next",
    }
)


def _walk_plain(root, target):
    if target.is_file():
        return [target.relative_to(root)]
    selected = []
    for current, dirs, files in os.walk(target, followlinks=False):
        cur = Path(current)
        dirs[:] = sorted(
            d for d in dirs if d not in SKIP_DIRS and not d.startswith(".") and not (cur / d).is_symlink()
        )
        for name in sorted(files):
            p = cur / name
            if not p.is_symlink():
                selected.append(p.relative_to(root))
    return selected


def git(directory, *args):
    cmd = ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "-C", str(directory), *args]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode:
        raise ValueError(f"Cannot list Git working tree at {directory}")
    return proc.stdout


def read_regular(root_fd, path):
    """Anchor every open to the repository, including intermediate directories."""
    parent = os.dup(root_fd)
    try:
        for component in path.parts[:-1]:
            child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            os.close(parent)
            parent = child
        fd = os.open(path.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("not a regular file")
            data = f.read(MAX_FILE + 1)
            if len(data) > MAX_FILE:
                raise ValueError("file exceeds 2 MiB")
            return data
    finally:
        os.close(parent)


def utf8_size(text):
    return len(text.encode("utf-8"))


def compress(path, budget, measure=utf8_size, *, allowed_root=None, changed_only=False, focus=None):
    path = Path(path).expanduser()
    if path.is_symlink():
        raise ValueError("Choose a regular source file or directory")
    path = path.resolve(strict=not changed_only)
    if allowed_root is not None and not path.is_relative_to(allowed_root):
        raise ValueError("Path is outside the configured server root")
    directory = path if path.is_dir() else path.parent
    while changed_only and not directory.exists():
        directory = directory.parent
    try:
        root = Path(
            os.fsdecode(git(directory, "rev-parse", "--show-toplevel").removesuffix(b"\n"))
        ).resolve()
        in_git = True
    except ValueError:
        if changed_only:
            raise ValueError(f"changed_only requires a Git working tree at {directory}") from None
        root = directory.resolve()
        in_git = False
    scope = path.relative_to(root)
    if in_git:
        specs = [f":(top,literal){scope.as_posix()}"] if scope.parts else []
        specs.append(":(exclude,attr:-coldpage)")
        specs.append(":(exclude,attr:-code-compress)")
        args = ["--others", "--exclude-standard", "-z", "--", *specs]
        # An unborn branch has no baseline. Its index and untracked files are all new.
        has_head = (
            changed_only
            and subprocess.run(
                ["git", "-C", str(root), "rev-parse", "--verify", "--quiet", "HEAD"],
                stdout=subprocess.DEVNULL,
                check=False,
            ).returncode
            == 0
        )
        if has_head:
            names = git(
                root,
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--no-renames",
                "--name-only",
                "-z",
                "HEAD",
                "--",
                *specs,
            ) + git(root, "ls-files", *args)
        else:
            names = git(root, "ls-files", "--cached", *args)
        selected = sorted({Path(os.fsdecode(n)) for n in names.split(b"\0") if n})
        # If the caller explicitly targeted a gitignored subdirectory (e.g. a package
        # inside .venv), fall back to a plain non-symlink walk of that target.
        if (
            not selected
            and not changed_only
            and scope.parts
            and subprocess.run(
                ["git", "-C", str(root), "check-ignore", "-q", "--", scope.as_posix()],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode
            == 0
        ):
            root = directory.resolve()
            scope = path.relative_to(root)
            selected = sorted(_walk_plain(root, path))
    else:
        selected = sorted(_walk_plain(root, path))
    py_impls = {p.with_suffix("") for p in selected if p.suffix.lower() == ".py"}
    scopes, parsed, skipped, deleted, source_bytes = [], 0, 0, 0, 0
    sources = {}
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for name in selected:
            kind = KINDS.get(name.suffix.lower())
            if not kind:
                continue
            if name.is_absolute() or ".." in name.parts or not name.is_relative_to(scope):
                raise ValueError("Invalid Git source path")
            # Support POSIX names that aren't valid UTF-8 without emitting invalid MCP JSON.
            display = os.fsencode(name).decode("utf-8", "backslashreplace")
            is_stub = name.suffix.lower() == ".pyi" and name.with_suffix("") in py_impls
            try:
                data = read_regular(root_fd, name)
                if kind == "py":
                    encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
                    source = data.decode(encoding)
                    current = python_scopes(display, source)
                else:
                    source = data.decode("utf-8")
                    current = javascript_scopes(display, data, kind)
                if is_stub:
                    for item in current:
                        item.is_stub = True
            except FileNotFoundError:
                if changed_only:
                    deleted += 1
                    scopes.append(Scope(display, "[deleted]"))
                continue
            except (
                OSError,
                UnicodeError,
                SyntaxError,
                LookupError,
                ValueError,
                RecursionError,
            ) as error:
                skipped += 1
                reason = error.strerror if isinstance(error, OSError) else type(error).__name__
                if type(error) is ValueError:
                    reason = str(error)
                line = getattr(error, "lineno", None)
                scopes.append(
                    Scope(display, f"[skipped: {reason}" + (f", line {line}]" if line else "]"))
                )
                continue
            if focus is not None:
                sources[display] = source.split("\n")
            parsed += 1
            source_bytes += len(data)
            scopes.extend(current)
    finally:
        os.close(root_fd)
    if not scopes and not changed_only:
        raise ValueError(
            "No Python, JavaScript or TypeScript sources in the selected Git working tree"
        )
    label = f"CHANGED FILE OUTLINE | {deleted} deleted" if changed_only else "CODE OUTLINE"
    header = (
        f"{label} | {parsed} parsed files | {skipped} skipped | {source_bytes} source bytes\n"
        "Paths are repo-relative. L = source line. Brackets show an immediate guard. Details may be omitted."
    )
    if focus is not None:
        return focused_packet(scopes, sources, focus, measure, budget, header.split("\n", 1)[0])
    return render(scopes, measure, budget, header)
