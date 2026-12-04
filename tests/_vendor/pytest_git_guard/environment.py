"""Canonical Git environment isolation for tests."""

from __future__ import annotations

import os
import shutil
import subprocess
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

# Variables that can redirect repository discovery, object storage, refs, the
# index, or configuration away from a subprocess's cwd. Their presence at
# pytest startup is always a caller bug.
REDIRECTING_GIT_ENV_KEYS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_PREFIX",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
    "GIT_CEILING_DIRECTORIES",
    "GIT_DISCOVERY_ACROSS_FILESYSTEM",
    "GIT_CONFIG",
    "GIT_CONFIG_GLOBAL",
    "GIT_CONFIG_SYSTEM",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
)

# Additional process controls that a hermetic fixture must neutralize. These
# are not startup errors because developers legitimately set some of them in a
# normal shell, but tests must not inherit them.
SANDBOXED_GIT_ENV_KEYS = (
    *REDIRECTING_GIT_ENV_KEYS,
    "GIT_CONFIG_NOSYSTEM",
    "GIT_TEMPLATE_DIR",
    "GIT_EXEC_PATH",
    "GIT_AUTHOR_NAME",
    "GIT_AUTHOR_EMAIL",
    "GIT_AUTHOR_DATE",
    "GIT_COMMITTER_NAME",
    "GIT_COMMITTER_EMAIL",
    "GIT_COMMITTER_DATE",
    "GIT_EDITOR",
    "GIT_SEQUENCE_EDITOR",
    "GIT_PAGER",
    "GIT_TERMINAL_PROMPT",
    "GIT_ASKPASS",
    "GIT_SSH",
    "GIT_SSH_COMMAND",
    "GIT_SSH_VARIANT",
    "GIT_PROXY_COMMAND",
    "GIT_ATTR_NOSYSTEM",
)

_GIT_TOOL_ENV_KEYS = (
    "PATH",
    "TMPDIR",
    "HOME",
    "XDG_CONFIG_HOME",
    "LANG",
    "LANGUAGE",
    "LC_ALL",
    "LC_COLLATE",
    "LC_CTYPE",
    "LC_MESSAGES",
    "LC_MONETARY",
    "LC_NUMERIC",
    "LC_TIME",
)


@cache
def git_binary() -> str:
    """The real git, resolved once per process rather than by every call.

    On macOS :code:`/usr/bin/git` is Xcode's stub: it asks :code:`xcrun` for
    the active toolchain, and :code:`xcrun` caches that answer under
    :code:`HOME`. A sandbox hands every test a fresh :code:`HOME`, so the cache
    is always cold and the stub re-resolves the toolchain on the first git call
    in each one — measured at 143ms, against 8.5ms for the binary it resolves
    to. That was most of what a sandbox cost.

    Resolving it here caches the same answer the stub would have reached, for
    the life of the process instead of the life of one :code:`HOME`.

    Always an absolute path, never the bare name. Callers want this value in
    order to shadow :code:`git` on :code:`PATH` with a shim that re-execs the
    real one, so a bare name resolves back through :code:`PATH` to the shim and
    execs it again — forever, spinning, never closing the pipe its caller is
    reading. That is invisible on macOS, where :code:`xcrun` hands back a path
    and breaks the recursion.
    """
    try:
        resolved = subprocess.run(
            ["xcrun", "-f", "git"], capture_output=True, text=True, check=True, timeout=60
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        resolved = ""
    return resolved or shutil.which("git") or "git"


def strip_git_env(
    env: Mapping[str, str],
    *,
    keys: tuple[str, ...] = SANDBOXED_GIT_ENV_KEYS,
) -> dict[str, str]:
    """Remove Git controls from a fixture's explicit environment."""
    clean = dict(env)
    for key in keys:
        clean.pop(key, None)
    for key in tuple(clean):
        if key.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")):
            clean.pop(key, None)
    return clean


def git_tool_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Keep executable lookup, Git config discovery, temporary directory and locale settings."""
    source = os.environ if environ is None else environ
    return {key: source[key] for key in _GIT_TOOL_ENV_KEYS if key in source}


def redirecting_git_env(env: Mapping[str, str] | None = None) -> list[str]:
    """Return repository/config redirectors present in *env*."""
    source = os.environ if env is None else env
    return sorted(
        key
        for key in source
        if key in REDIRECTING_GIT_ENV_KEYS
        or key.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))
    )


def sandbox_git_env(root: Path, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build a deterministic, non-interactive Git environment below *root*.

    *environ* supplies the shell settings eligible for inheritance.
    """
    root = root.resolve()
    config_dir = root / "config"
    hooks_dir = root / "hooks"
    template_dir = root / "template"
    bin_dir = root / "bin"
    home_dir = root / "home"
    xdg_config_dir = root / "xdg" / "config"
    xdg_cache_dir = root / "xdg" / "cache"
    xdg_data_dir = root / "xdg" / "data"
    for directory in (
        config_dir,
        hooks_dir,
        template_dir,
        bin_dir,
        home_dir,
        xdg_config_dir,
        xdg_cache_dir,
        xdg_data_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    global_config = config_dir / "global.gitconfig"
    askpass = bin_dir / "deny-prompt.sh"
    askpass.write_text("#!/usr/bin/env sh\nexit 1\n", encoding="utf-8")
    askpass.chmod(0o700)
    deny_ssh = bin_dir / "deny-ssh.sh"
    deny_ssh.write_text("#!/usr/bin/env sh\nexit 1\n", encoding="utf-8")
    deny_ssh.chmod(0o700)
    env = git_tool_env(environ)
    env.update(
        {
            "HOME": str(home_dir),
            "XDG_CONFIG_HOME": str(xdg_config_dir),
            "XDG_CACHE_HOME": str(xdg_cache_dir),
            "XDG_DATA_HOME": str(xdg_data_dir),
            "CURL_HOME": str(home_dir),
            "GIT_CONFIG_GLOBAL": str(global_config),
            "GIT_CONFIG_SYSTEM": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_TEMPLATE_DIR": str(template_dir),
            "GIT_AUTHOR_NAME": "Review Workflow Tests",
            "GIT_AUTHOR_EMAIL": "tests@review-workflow.local",
            "GIT_COMMITTER_NAME": "Review Workflow Tests",
            "GIT_COMMITTER_EMAIL": "tests@review-workflow.local",
            "GIT_EDITOR": "true",
            "GIT_SEQUENCE_EDITOR": "true",
            "GIT_PAGER": "cat",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ASKPASS": str(askpass),
            "GIT_SSH": str(deny_ssh),
            "GIT_ATTR_NOSYSTEM": "1",
            "GCM_INTERACTIVE": "never",
            "PAGER": "cat",
            "SSH_ASKPASS": str(askpass),
        }
    )

    write_global_config(global_config, hooks_dir)
    return env


def _quoted(value: str) -> str:
    """Render a config value git reads back verbatim.

    Always quoted, never bare: an unquoted value ends at a :code:`#` or
    :code:`;` and loses its surrounding whitespace, and the only value here
    that varies is a caller-supplied path.
    """
    return '"{}"'.format(value.replace("\\", "\\\\").replace('"', '\\"'))


def write_global_config(path: Path, hooks_dir: Path) -> None:
    """Write the sandbox's whole global gitconfig in one call.

    The file is created fresh per sandbox, so there is nothing to merge and no
    reason to spawn a :code:`git config` process per key. Those seven spawns
    were ~120ms of the ~186ms a sandbox cost to build, which every one of the
    suite's sandbox-using tests paid to produce seven lines of text.
    """
    settings = {
        "user": (("name", "Review Workflow Tests"), ("email", "tests@review-workflow.local")),
        "init": (("defaultBranch", "main"),),
        "core": (("hooksPath", str(hooks_dir)),),
        "commit": (("gpgSign", "false"),),
        "tag": (("gpgSign", "false"),),
        "credential": (("helper", ""),),
    }
    path.write_text(
        "".join(
            f"[{section}]\n" + "".join(f"\t{key} = {_quoted(value)}\n" for key, value in entries)
            for section, entries in settings.items()
        ),
        encoding="utf-8",
    )
