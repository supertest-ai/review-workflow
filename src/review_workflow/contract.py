"""Shared GitHub review contract helpers for Claude review scripts."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from review_workflow.git_environment import clean_git_env, is_authenticated_proxy

BOT_LOGINS = {"github-actions", "github-actions[bot]"}
CLAUDE_REVIEW_PREFIX = "Claude review verdict:"
APPROVED_STATUS_CONTEXT = "Review / verdict"
LOCAL_APPROVAL_STATUS_CONTEXT = "review-workflow/local-verdict"
FINDING_BLOCKING_MARKER = "review-workflow-finding-blocking"
FINDING_BLOCKING_RE = re.compile(
    rf"<!--\s*{re.escape(FINDING_BLOCKING_MARKER)}:\s*(true|false)\s*-->",
    re.IGNORECASE,
)
CHANGES_REQUESTED_REVIEW_BODY = (
    "Claude review verdict: changes requested. See the latest Claude "
    "review summary comment for blocking findings."
)
APPROVED_REVIEW_BODY = (
    "Claude review verdict: approved. Prior github-actions requested-changes "
    "reviews from this bot were dismissed because GitHub Actions is not "
    "permitted to submit APPROVE reviews."
)


def finding_comment_blocking(body: str) -> bool | None:
    """Return the explicit blocking decision embedded in a finding comment."""

    marker = FINDING_BLOCKING_RE.search(body)
    return marker.group(1).lower() == "true" if marker else None


def mark_finding_comment(body: str, *, blocking: bool) -> str:
    """Replace any stale marker with the final finding blocking decision."""

    content = FINDING_BLOCKING_RE.sub("", body).lstrip()
    marker = f"<!-- {FINDING_BLOCKING_MARKER}: {str(blocking).lower()} -->"
    return f"{marker}\n{content}" if content else marker


class GhCommandError(subprocess.CalledProcessError):
    """A GitHub CLI failure with sanitized diagnostics."""

    def __str__(self) -> str:
        message = f"{self.cmd} exited with status {self.returncode}"
        detail = (self.stderr or self.stdout or "").strip()
        return f"{message}: {detail}" if detail else message


_GH_ENV_ALLOWLIST = frozenset(
    {
        # Constraint: scripts/gh.sh reads these to select and enforce the agent's App identity.
        "AGENT_IDENTITY_KEY_DIR",
        "AI_AGENT",
        "ANTIGRAVITY_AGENT",
        "CLAUDECODE",
        "CODEX_THREAD_ID",
        "GITHUB_ACTIONS",
        "GITHUB_TOKEN",
        "ALL_PROXY",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "all_proxy",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "HOME",
        "LANG",
        "LANGUAGE",
        "PATH",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
        "TMPDIR",
    }
)


def clean_gh_env() -> dict[str, str]:
    """Keep CLI and wrapper settings while excluding application secrets."""
    env = {
        key: value
        for key, value in os.environ.items()
        if (key in _GH_ENV_ALLOWLIST or key.startswith(("GH_", "LC_", "XDG_")))
        and not is_authenticated_proxy(key, value)
    }
    # Constraint: gh colours output under a forced TTY, and a repository without scripts/gh.sh has no gh-env.sh to stop it.
    env["NO_COLOR"] = "1"
    return env


def _redact_gh_tokens(output: bytes) -> bytes:
    """Remove credentials that a CLI failure might echo in a diagnostic."""
    for key in ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN"):
        if token := os.environ.get(key):
            output = output.replace(token.encode(), b"[redacted]")
    return output


def gh_bytes(
    args: list[str],
    *,
    check: bool = True,
    timeout_seconds: float | None = None,
    cwd: Path | None = None,
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Run the GitHub CLI for raw output, optionally returning a non-zero result to the caller."""
    # Constraint: subprocess traceback frames carry the environment, which includes the gh token.
    try:
        if input_bytes is None:
            result = subprocess.run(
                [*_gh_command(cwd, timeout_seconds), *args],
                check=False,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                cwd=cwd,
                timeout=timeout_seconds,
                env=clean_gh_env(),
            )
        else:
            result = subprocess.run(
                [*_gh_command(cwd, timeout_seconds), *args],
                check=False,
                capture_output=True,
                input=input_bytes,
                cwd=cwd,
                timeout=timeout_seconds,
                env=clean_gh_env(),
            )
    except subprocess.TimeoutExpired as exc:
        error = subprocess.TimeoutExpired("gh", exc.timeout)
    except (OSError, ValueError) as exc:
        error = exc.with_traceback(None)
    else:
        if result.returncode:
            result.stdout = _redact_gh_tokens(result.stdout)
            result.stderr = _redact_gh_tokens(result.stderr)
            if check:
                raise GhCommandError(
                    result.returncode,
                    "gh",
                    output=result.stdout.decode(errors="replace"),
                    stderr=result.stderr.decode(errors="replace"),
                )
        return result
    raise error


def gh(
    args: list[str],
    *,
    check: bool = True,
    timeout_seconds: float | None = None,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run the GitHub CLI, optionally returning a non-zero result to the caller."""
    result = gh_bytes(
        args,
        check=check,
        timeout_seconds=timeout_seconds,
        input_bytes=input_text.encode() if input_text is not None else None,
    )
    return subprocess.CompletedProcess(
        result.args,
        result.returncode,
        result.stdout.decode(errors="replace"),
        result.stderr.decode(errors="replace"),
    )


def _requires_gh_wrapper(repo_root: Path) -> bool:
    # Constraint: scripts/ci-review-cache-recovery.sh imports this module through classify with a bare python3 that lacks the pydantic routing.py needs.
    config_path = repo_root / ".review-workflow.toml"
    if not config_path.is_file():
        return False
    raw = tomllib.loads(config_path.read_text())
    gh_table = raw.get("gh")
    return isinstance(gh_table, dict) and bool(gh_table.get("require_wrapper", False))


def _gh_command(cwd: Path | None, timeout_seconds: float | None) -> list[str]:
    """The :code:`gh` command line for the repository the review runs in.

    A repository that ships :code:`scripts/gh.sh` is always called through it.
    A repository with :code:`[gh] require_wrapper = true` in
    :code:`.review-workflow.toml` refuses to fall back to bare :code:`gh`.
    """

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            check=True,
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=timeout_seconds,
            env=clean_git_env(),
        ).stdout

    repo_root = Path(git("rev-parse", "--show-toplevel").strip())
    wrapper = repo_root / "scripts/gh.sh"
    if wrapper.is_file():
        return ["bash", str(wrapper)]
    if _requires_gh_wrapper(repo_root):
        raise RuntimeError(
            f"{wrapper} is missing; this repository requires gh calls to go through it."
        )
    return ["gh"]


def run_gh(
    args: list[str],
    *,
    timeout_seconds: float | None = None,
    input_text: str | None = None,
) -> str:
    """:func:`gh` stdout, raising on a non-zero exit."""
    return gh(args, timeout_seconds=timeout_seconds, input_text=input_text).stdout


_SCP_REMOTE_RE = re.compile(r"^[^@/\s]+@[A-Za-z0-9._-]+:(?P<path>[^\s]+)$")
_REPO_PART_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def parse_git_remote_repo(url: str) -> str | None:
    """Extract :code:`owner/name` from a remote git URL, or :data:`None` for local paths."""
    raw = url.strip()
    if not raw:
        return None
    if "://" in raw:
        parsed = urlsplit(raw)
        if parsed.scheme not in {"http", "https", "ssh", "git"} or not parsed.hostname:
            return None
        path = parsed.path.lstrip("/")
    else:
        match = _SCP_REMOTE_RE.fullmatch(raw)
        if match is None:
            return None
        path = match.group("path").lstrip("/")
    normalized = path.rstrip("/").removesuffix(".git")
    parts = [part for part in normalized.split("/") if part]
    if len(parts) != 2:
        return None
    if any(part in {".", ".."} or not _REPO_PART_RE.fullmatch(part) for part in parts):
        return None
    return f"{parts[0]}/{parts[1]}"


def repo_from_git_origin(cwd: Path | None = None) -> str | None:
    """Resolve :code:`owner/name` from git remote :code:`origin`, or :data:`None`."""
    completed = subprocess.run(
        ["git", "remote", "get-url", "origin"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        env=clean_git_env(),
    )
    if completed.returncode != 0:
        return None
    return parse_git_remote_repo(completed.stdout)


def _normalize_gh_repo(value: str) -> str | None:
    parsed = parse_git_remote_repo(value)
    if parsed is not None:
        return parsed
    parts = [part for part in value.strip().strip("/").removesuffix(".git").split("/") if part]
    if len(parts) == 3:
        parts = parts[1:]
    if len(parts) != 2:
        return None
    if any(part in {".", ".."} or not _REPO_PART_RE.fullmatch(part) for part in parts):
        return None
    return f"{parts[0]}/{parts[1]}"


def resolve_repository(repo: str | None = None, *, cwd: Path | None = None) -> str | None:
    """Resolve :code:`owner/name` from an explicit override, :code:`GH_REPO`, or git :code:`origin`."""
    if repo:
        return repo
    gh_repo = os.environ.get("GH_REPO", "").strip()
    if gh_repo:
        return _normalize_gh_repo(gh_repo)
    return repo_from_git_origin(cwd=cwd)


def current_repository() -> str:
    """The checkout's repository as owner/name.

    Read over REST, as everything on the submit route is: the GitHub proxy of a
    Claude Code cloud session refuses GraphQL, which :code:`gh repo view` uses.
    """
    return run_gh(["api", "repos/{owner}/{repo}", "--jq", ".full_name"]).strip()


def gh_paginated_list(
    endpoint: str,
    *,
    timeout_seconds: float | None = None,
) -> list[dict[str, Any]]:
    pages = json.loads(
        run_gh(["api", "--paginate", "--slurp", endpoint], timeout_seconds=timeout_seconds)
    )
    return [item for page in pages for item in page]


def list_reviews(
    repository: str,
    pr_number: str,
    *,
    timeout_seconds: float | None = None,
) -> list[dict[str, Any]]:
    return gh_paginated_list(
        f"repos/{repository}/pulls/{pr_number}/reviews?per_page=100",
        timeout_seconds=timeout_seconds,
    )


def list_commit_statuses(
    repository: str,
    head_sha: str,
    *,
    timeout_seconds: float | None = None,
) -> list[dict[str, Any]]:
    return gh_paginated_list(
        f"repos/{repository}/commits/{head_sha}/statuses?per_page=100",
        timeout_seconds=timeout_seconds,
    )
