from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner
from pytest_git_guard import GitSandbox
from review_workflow import cli, comment_ban

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("path", "source", "flagged_lines"),
    [
        ("app.py", "x = 1  # Increment the counter.\n", [1]),
        ("app.py", "# Constraint: the vendor API rejects a fourth retry.\nx = 1\n", []),
        ("app.py", "# Constraint: the vendor API rejects\n# a fourth retry.\n", []),
        ("app.py", "# Increment\n# the counter.\n", [1, 2]),
        ("app.py", '"""Count the visits."""\nx = "# not a comment"\n', []),
        ("app.py", "#!/usr/bin/env python3\n# -*- coding: utf-8 -*-\n", []),
        ("app.py", "import os  # noqa: F401\nx = y  # type: ignore[name-defined]\n", []),
        ("app.py", "import os  # noqa: F401  # Needed for its side effect.\n", []),
        ("app.py", "import os  # noqa: TC001 — pydantic resolves it at runtime\n", []),
        ("app.py", "x = 1  # pragma: no cover\n# fmt: off\n# pyright: ignore\n", []),
        ("app.ts", "const a = 1; // Increment the counter.\n", [1]),
        ("app.ts", "/* Increment\n   the counter. */\nconst a = 1;\n", [1]),
        ("app.ts", "/** The visit count. */\nconst a = 1;\n", []),
        ("app.ts", 'const url = "https://example.com";\n', []),
        ("app.tsx", "// @ts-expect-error the wire type is wider\nconst a = <b />;\n", []),
        ("app.tsx", "// biome-ignore lint/a11y/useSemanticElements: shadcn\n", []),
        ("app.mjs", '/// <reference types="vite/client" />\n', []),
        ("app.js", "const ok = () => /\\/projects\\//.test(url);\n", []),
        ("app.tsx", "const ok = () => /\\/projects\\//.test(url);\n", []),
        (
            "app.tsx",
            "const a = (\n  <b\n    // Constraint: a browser forwards a click inside a <label>\n"
            "    // to the label's control.\n    onClick={go}\n    // Wraps.\n  />\n);\n",
            [6],
        ),
        ("run.sh", '#!/usr/bin/env bash\necho "# no" $#  # Print it.\n', [2]),
        ("run.sh", "# shellcheck source=lib.sh\ncat <<EOF\n# heredoc text\nEOF\n", []),
        ("run.sh", "# shellcheck disable=SC2034 # callers read\n# these arrays.\nx=1\n", []),
        ("run.sh", "# shellcheck disable=SC2034\n\n# Print it.\n", [3]),
        ("run.sh", "# Print it.\n# shellcheck disable=SC2034\n", [1]),
        ("app.py", "import os  # noqa: F401\n# Load it first.\n", [2]),
        ("app.js", "/*! gsap | MIT */\nvar a;\n//# sourceMappingURL=app.js.map\n", []),
        ("hooks/pre-push", "#!/usr/bin/env bash\n# Entire CLI hooks\n", []),
        ("bin/run", "#!/bin/sh\n# Print it.\n", [2]),
        ("moon.yml", 'a: "#no" # Cache it.\nb: |\n  # block text\n', [1]),
        ("pyproject.toml", 'a = """\n# inside\n"""\nb = 1 # Pin it.\n', [4]),
        (
            "Dockerfile",
            "# syntax=docker/dockerfile:1\nFROM x\nRUN a \\\n  # Skip b.\n  && c\n",
            [4],
        ),
        (
            "lib.rs",
            "//! Counts visits.\n#![allow(dead_code)]\n/// One visit.\nstruct Visit; // Kept.\n",
            [1, 3, 4],
        ),
        ("lib.rs", 'const URL: &str = "http://a"; const RAW: &str = r#"// no"#;\n', []),
        ("lib.rs", "// Constraint: the kernel truncates names\n// at 15 bytes.\nfn f() {}\n", []),
        ("main.go", "//go:embed web\nvar web embed.FS\n\n// Serve starts it.\n", [4]),
        ("a.fish", 'echo "# no" # Print it.\n', [1]),
        ("bin/run-fish", "#!/usr/bin/env fish\n# Print it.\n", [2]),
        ("bin/run-python", "#!/usr/bin/env python3\n# Print it.\nx = 1\n", [2]),
        ("bin/task", '#!/usr/bin/env bash\n#MISE description="Print it"\n# Print it.\n', []),
        ("a.lua", 'local a = "-- no" -- Print it.\n--[[ Print\nit. ]]\n---@type string\n', [1, 2]),
        ("a.lua", "-- Constraint: macOS drops the event after 1 s.\n", []),
        (
            "a.sh.tmpl",
            "#!/bin/bash\n{{- /* Only on macOS. */ -}}\n{{ if .mac }}\n# Print it.\n{{ end }}\n",
            [2, 4],
        ),
        ("app.py", "# @param x the visit count\n", [1]),
        ("app.ts", "// USAGE: run this first\n// go: no\n", [1, 2]),
        ("a.py.tmpl", "{{/* don't run on Linux */}}\nx = 1 # Print it.\n", [1, 2]),
        ("a.plist.tmpl", "{{/* Constraint: launchd ignores\nrelative paths. */}}\n<plist/>\n", []),
        ("notes.md", "# A heading\n", []),
    ],
)
def test_comments_in_files(
    tmp_path: Path, path: str, source: str, flagged_lines: list[int]
) -> None:
    (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / path).write_text(source)

    found = comment_ban.find(tmp_path, [path])

    assert [finding.line for finding in found] == flagged_lines


def test_command_lists_comments_and_docstrings_outside_excluded_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox = GitSandbox.create(tmp_path / "sbx")
    source = '"""Print it."""\n# Print it.\n'
    for path in ("app.py", "vendor/lib/app.py"):
        sandbox.write(path, source)
        sandbox.run("add", path)
    monkeypatch.chdir(sandbox.path)

    runner = CliRunner()
    flagged = runner.invoke(cli.main, ["comment-ban", "--exclude", "vendor/**"])
    clean = runner.invoke(
        cli.main, ["comment-ban", "--exclude", "vendor/**", "--exclude", "app.py"]
    )

    assert [line for line in flagged.stdout.splitlines() if ".py:" in line] == [
        "app.py:1: docstring: Print it.",
        "app.py:2: # Print it.",
    ]
    assert flagged.exit_code != 0
    assert (clean.exit_code, clean.output) == (0, "")


def test_command_fails_when_git_cannot_list_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox = GitSandbox.create(tmp_path / "sbx")
    (sandbox.path / ".git" / "index").write_text("corrupt")
    monkeypatch.chdir(sandbox.path)

    result = CliRunner().invoke(cli.main, ["comment-ban"])

    assert result.exit_code != 0
