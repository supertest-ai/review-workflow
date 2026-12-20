"""Read-only search tools over the reviewed tree, served to :code:`agy` as an MCP stdio server.

A reviewer reads untrusted pull-request content, so it gets no shell. These tools
answer "who else uses this" instead: search file contents, find files by glob, and
list a directory, each on a path that must resolve inside the tree.

The server answers every call in a short-lived worker process, so it can stop a
call that runs too long or prints too much.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path, PurePosixPath
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

SERVER_NAME = "review-tree"

MAX_OUTPUT_BYTES = 24_000
"""Bytes of one tool answer a reviewer sees before the truncation notice."""

TIMEOUT_SECONDS = 30
"""Seconds one tool call may run before the server stops it."""

_MAX_LINE_CHARS = 400

_REFUSED_EXIT_CODE = 3

_PATH = {
    "type": "string",
    "description": "Repository path to look under; defaults to the repository root.",
}

TOOLS: list[dict[str, object]] = [
    {
        "name": "search",
        "description": (
            "Search file contents in the reviewed repository with a Python regular "
            "expression. Returns `path:line:text` matches."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Python regular expression."},
                "path": _PATH,
                "glob": {
                    "type": "string",
                    "description": "Only search files matching this glob, such as `*.ts`.",
                },
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "find_files",
        "description": "List the files in the reviewed repository whose path matches a glob.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "glob": {
                    "type": "string",
                    "description": "Glob such as `*.steps.ts` or `apps/**/tests/*.ts`.",
                },
                "path": _PATH,
            },
            "required": ["glob"],
        },
    },
    {
        "name": "list_directory",
        "description": "List one directory of the reviewed repository; directories end in `/`.",
        "inputSchema": {"type": "object", "properties": {"path": _PATH}},
    },
]


class TreeToolError(Exception):
    """A tool call the server refuses or cannot answer."""


def call_tool(
    root: Path,
    name: str,
    arguments: Mapping[str, object],
    *,
    max_bytes: int = MAX_OUTPUT_BYTES,
    timeout: float = TIMEOUT_SECONDS,
) -> str:
    """Answer one tool call against *root* in a worker process, bounded in time and size."""

    # Constraint: agy chooses the server's working directory, which the worker inherits, and -I stops Python importing modules from it.
    # Constraint: the server runs this module as ``__main__``, so ``__name__`` would not name it.
    module = "review_workflow.tree_tools"
    command = [sys.executable, "-I", "-m", module, str(root), name, json.dumps(arguments)]
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    timed_out = threading.Event()

    def stop() -> None:
        timed_out.set()
        process.kill()

    killer = threading.Timer(timeout, stop)
    killer.start()
    try:
        assert process.stdout is not None
        data = process.stdout.read(max_bytes + 1)
    except BaseException:
        process.kill()
        raise
    finally:
        killer.cancel()
        # Constraint: Timer.cancel does not stop a callback already running, so join waits for `stop` to set the flag.
        killer.join()
    truncated = len(data) > max_bytes
    if truncated:
        process.kill()
    exit_code = process.wait()
    output = data[:max_bytes].decode("utf-8", errors="replace")
    if timed_out.is_set():
        raise TreeToolError(f"Stopped after {timeout:g}s; narrow the pattern, path or glob.")
    if truncated:
        kept = output.rsplit("\n", 1)[0]
        return (
            f"{kept}\n[Output cut at {max_bytes} bytes and more results exist. "
            "Narrow the pattern, path or glob.]"
        )
    if exit_code == _REFUSED_EXIT_CODE:
        raise TreeToolError(output.strip())
    if exit_code != 0:
        raise RuntimeError(f"Tree tool worker failed (exit {exit_code}): {output.strip()}")
    return output or "No results."


def run_tool(root: Path, name: str, arguments: Mapping[str, object]) -> Iterator[str]:
    """Yield the answer lines of one tool call, or raise :class:`TreeToolError`."""

    root = root.resolve()
    target = _confined(root, _text(arguments, "path", default="."))
    if name == "search":
        try:
            pattern = re.compile(_text(arguments, "pattern"))
        except re.error as exc:
            raise TreeToolError(f"Invalid regular expression: {exc}") from exc
        for path in _files(root, target, arguments.get("glob")):
            try:
                content = (root / path).read_bytes()
            except OSError:
                continue
            if b"\0" in content[:8192]:
                continue
            for number, line in enumerate(content.decode("utf-8", "replace").splitlines(), 1):
                if pattern.search(line):
                    yield f"{path}:{number}:{line[:_MAX_LINE_CHARS]}"
    elif name == "find_files":
        yield from _files(root, target, _text(arguments, "glob"))
    elif name == "list_directory":
        if not target.is_dir():
            raise TreeToolError(f"`{target.relative_to(root)}` is not a directory.")
        for entry in sorted(os.scandir(target), key=lambda entry: entry.name):
            yield f"{entry.name}/" if entry.is_dir(follow_symlinks=False) else entry.name
    else:
        raise TreeToolError(f"Unknown tool `{name}`.")


def _text(arguments: Mapping[str, object], key: str, *, default: str | None = None) -> str:
    value = arguments.get(key, default)
    if not isinstance(value, str) or not value:
        raise TreeToolError(f"`{key}` must be a non-empty string.")
    return value


def _confined(root: Path, path: str) -> Path:
    """Resolve *path* under *root*, refusing anything that lands outside it."""

    target = (root / path).resolve()
    if not target.is_relative_to(root):
        raise TreeToolError(f"`{path}` is outside the reviewed repository.")
    if not target.exists():
        raise TreeToolError(f"`{path}` does not exist.")
    return target


def _files(root: Path, target: Path, glob: object) -> Iterator[str]:
    """Yield repository paths of the regular files under *target* that match *glob*.

    Symbolic links are never followed or yielded: one can point out of the tree.
    """

    if glob is not None and (not isinstance(glob, str) or not glob):
        raise TreeToolError("`glob` must be a non-empty string.")
    if target.is_file():
        candidates: Iterator[Path] = iter([target])
    else:
        candidates = _sorted_walk(target)
    for candidate in candidates:
        if candidate.is_symlink():
            continue
        path = candidate.relative_to(root).as_posix()
        if glob is None or _matches(path, glob):
            yield path


def _sorted_walk(target: Path) -> Iterator[Path]:
    for directory, subdirectories, names in os.walk(target, followlinks=False):
        subdirectories.sort()
        for name in sorted(names):
            yield Path(directory, name)


def _matches(path: str, glob: str) -> bool:
    # Constraint: reviewer models write globs as for ripgrep and gitignore, where a glob without a slash matches a file name at any depth.
    if "/" not in glob:
        return fnmatch.fnmatchcase(PurePosixPath(path).name, glob)
    return PurePosixPath(path).full_match(glob)


def serve(root: Path, *, stdin: IO[str], stdout: IO[str]) -> None:
    """Answer MCP JSON-RPC requests, one per line, until *stdin* closes."""

    for line in stdin:
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(request, dict) or "id" not in request:
            continue
        method = request.get("method")
        params = _json_object(request.get("params"))
        reply: dict[str, object] = {"jsonrpc": "2.0", "id": request["id"]}
        if method == "initialize":
            reply["result"] = {
                "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": "1"},
            }
        elif method == "ping":
            reply["result"] = {}
        elif method == "tools/list":
            reply["result"] = {"tools": TOOLS}
        elif method == "tools/call":
            arguments = _json_object(params.get("arguments"))
            try:
                text, is_error = call_tool(root, str(params.get("name")), arguments), False
            except TreeToolError as exc:
                text, is_error = str(exc), True
            reply["result"] = {"content": [{"type": "text", "text": text}], "isError": is_error}
        else:
            reply["error"] = {"code": -32601, "message": f"Method not found: {method}"}
        stdout.write(json.dumps(reply) + "\n")
        stdout.flush()


def _json_object(value: object) -> dict[str, object]:
    return {str(key): item for key, item in value.items()} if isinstance(value, dict) else {}


def main(argv: list[str]) -> int:
    """Serve *argv[0]* over stdio, or answer the one tool call the remaining arguments name."""

    root = Path(argv[0])
    if len(argv) == 1:
        serve(root, stdin=sys.stdin, stdout=sys.stdout)
        return 0
    try:
        for line in run_tool(root, argv[1], json.loads(argv[2])):
            print(line)
    except TreeToolError as exc:
        print(exc)
        return _REFUSED_EXIT_CODE
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
