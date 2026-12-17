"""Read-only lookup of local Git remote-tracking refs."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

from review_workflow.git_environment import clean_git_env

if TYPE_CHECKING:
    from pathlib import Path


def _git_command(repo_root: Path | None, *args: str) -> list[str]:
    if repo_root is None:
        return ["git", *args]
    return ["git", "-C", str(repo_root), *args]


def origin_head_branch(repo_root: Path | None = None) -> str | None:
    """Branch name :code:`refs/remotes/origin/HEAD` points to, or :data:`None`."""
    completed = subprocess.run(
        _git_command(repo_root, "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD"),
        capture_output=True,
        text=True,
        check=False,
        env=clean_git_env(),
    )
    full_ref = completed.stdout.strip()
    if completed.returncode != 0 or not full_ref.startswith("refs/remotes/origin/"):
        return None
    branch = full_ref.removeprefix("refs/remotes/origin/")
    if not branch or branch == "HEAD":
        return None
    return branch


def local_default_branch_ref(repo_root: Path | None = None) -> str | None:
    """Local remote-tracking ref for the default branch, without fetching."""
    candidates: list[str] = ["refs/remotes/origin/main"]
    origin_head = origin_head_branch(repo_root)
    if origin_head is not None:
        head_ref = f"refs/remotes/origin/{origin_head}"
        if head_ref not in candidates:
            candidates.append(head_ref)
    if "refs/remotes/origin/master" not in candidates:
        candidates.append("refs/remotes/origin/master")
    completed = subprocess.run(
        _git_command(repo_root, "for-each-ref", "--format=%(refname)", *candidates),
        capture_output=True,
        text=True,
        check=True,
        env=clean_git_env(),
    )
    present = set(completed.stdout.splitlines())
    for full_ref in candidates:
        if full_ref in present:
            return full_ref.removeprefix("refs/remotes/")
    return None
