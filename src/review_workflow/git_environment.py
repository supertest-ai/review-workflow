"""Runtime-neutral Git subprocess environment sanitization."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping


_GIT_ENV_ALLOWLIST = frozenset(
    {
        # Constraint: the repository's HTTPS credential helper keeps its token file in AGENT_IDENTITY_KEY_DIR.
        "AGENT_IDENTITY_KEY_DIR",
        "ALL_PROXY",
        "DBUS_SESSION_BUS_ADDRESS",
        "DISPLAY",
        "EMAIL",
        "GIT_ASKPASS",
        "GIT_AUTHOR_DATE",
        "GIT_AUTHOR_EMAIL",
        "GIT_AUTHOR_NAME",
        "GIT_COMMITTER_DATE",
        "GIT_COMMITTER_EMAIL",
        "GIT_COMMITTER_NAME",
        "GIT_PAGER",
        "GIT_SSH",
        "GIT_SSH_COMMAND",
        "GIT_SSH_VARIANT",
        "GIT_SSL_CAINFO",
        "GIT_SSL_CAPATH",
        "GIT_TERMINAL_PROMPT",
        "GNUPGHOME",
        "GPG_TTY",
        "HOME",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "LANG",
        "LANGUAGE",
        "LC_ALL",
        "LC_COLLATE",
        "LC_CTYPE",
        "LC_MESSAGES",
        "LC_MONETARY",
        "LC_NUMERIC",
        "LC_TIME",
        "NO_PROXY",
        "PATH",
        "SSH_ASKPASS",
        "SSH_ASKPASS_REQUIRE",
        "SSH_AUTH_SOCK",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
        "TERM",
        "TMPDIR",
        "WAYLAND_DISPLAY",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_RUNTIME_DIR",
        "XDG_STATE_HOME",
        "all_proxy",
        "http_proxy",
        "https_proxy",
        "no_proxy",
    }
)


def is_authenticated_proxy(key: str, value: str) -> bool:
    return key.lower().endswith("_proxy") and ("@" in value or "%40" in value)


def clean_git_env(
    env: Mapping[str, str] | None = None,
    *,
    remove_all_git: bool = False,
) -> dict[str, str]:
    """Keep Git and helper settings without passing application secrets or repository redirects."""
    source = os.environ if env is None else env
    clean = {}
    for key, value in source.items():
        if key not in _GIT_ENV_ALLOWLIST or (remove_all_git and key.startswith("GIT_")):
            continue
        if is_authenticated_proxy(key, value):
            continue
        clean[key] = value
    return clean
