from __future__ import annotations

import os
import shutil
import subprocess
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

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
    # Constraint: macOS's /usr/bin/git stub caches its toolchain under HOME, which every sandbox replaces.
    # Constraint: callers shadow git on PATH with a shim that execs this, so a bare name recurses forever.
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
    clean = dict(env)
    for key in keys:
        clean.pop(key, None)
    for key in tuple(clean):
        if key.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")):
            clean.pop(key, None)
    return clean


def git_tool_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    source = os.environ if environ is None else environ
    return {key: source[key] for key in _GIT_TOOL_ENV_KEYS if key in source}


def redirecting_git_env(env: Mapping[str, str] | None = None) -> list[str]:
    source = os.environ if env is None else env
    return sorted(
        key
        for key in source
        if key in REDIRECTING_GIT_ENV_KEYS
        or key.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))
    )


def sandbox_git_env(root: Path, environ: Mapping[str, str] | None = None) -> dict[str, str]:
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
    # Constraint: git config ends an unquoted value at # or ; and trims its whitespace.
    return '"{}"'.format(value.replace("\\", "\\\\").replace('"', '\\"'))


def write_global_config(path: Path, hooks_dir: Path) -> None:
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
