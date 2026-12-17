"""PR target lookup and normalization of the inputs to a local review."""

from __future__ import annotations

import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from review_workflow.contract import run_gh
from review_workflow.git_environment import clean_git_env

DriverChoice = Literal["claude", "codex", "antigravity"]
_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")


@dataclass(frozen=True)
class PrRefs:
    """Head commit and base branch metadata for a GitHub pull request."""

    head_sha: str
    base_ref: str
    base_sha: str = ""


class ResolvedLocalRun(BaseModel):
    """Normalized parameters for one local review invocation."""

    driver: DriverChoice | None = None
    follow_up: bool = False
    no_triage: bool = False
    pr_number: int | None = None
    head_sha: str | None = None
    base_sha: str | None = None
    tree_sha: str | None = None


def git_repo_root(cwd: Path | None = None) -> Path:
    """Top-level directory of the current git worktree."""

    completed = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
        env=clean_git_env(),
    )
    return Path(completed.stdout.strip())


def fetch_pr_refs(pr_number: int, *, repo: str | None = None) -> PrRefs:
    """Fetch a pull request's head SHA, base branch name, and base SHA via REST."""

    repo_slug = repo or "{owner}/{repo}"
    output = run_gh(
        [
            "api",
            f"repos/{repo_slug}/pulls/{pr_number}",
            "--jq",
            '.head.sha + " " + .base.ref + " " + .base.sha',
        ]
    ).strip()
    parts = output.split()
    if len(parts) < 2:
        raise ValueError(f"Could not resolve head SHA and base branch for PR #{pr_number}")
    base_sha = parts[2] if len(parts) >= 3 else ""
    return PrRefs(head_sha=parts[0], base_ref=parts[1], base_sha=base_sha)


def ensure_remote_branch(
    repo_root: Path,
    branch: str,
    *,
    expected_ancestor: str = "",
) -> str:
    """Ensure :code:`origin/<branch>` is present locally (and contains *expected_ancestor*)."""

    remote_ref = f"origin/{branch}"
    full_ref = f"refs/remotes/{remote_ref}"
    needs_fetch = not _git_ref_exists(repo_root, full_ref)
    if not needs_fetch and expected_ancestor:
        needs_fetch = not _is_ancestor(repo_root, expected_ancestor, full_ref)

    fetch_detail = ""
    if needs_fetch and _has_origin_remote(repo_root):
        fetched = subprocess.run(
            [
                "git",
                "-C",
                str(repo_root),
                "fetch",
                "--quiet",
                "--no-tags",
                "origin",
                f"+refs/heads/{branch}:{full_ref}",
            ],
            capture_output=True,
            text=True,
            check=False,
            env=clean_git_env(),
        )
        if fetched.returncode != 0:
            fetch_detail = fetched.stderr.strip() or fetched.stdout.strip()

    if not _git_ref_exists(repo_root, full_ref):
        suffix = f" ({fetch_detail})" if fetch_detail else ""
        raise ValueError(
            f"Could not resolve {remote_ref}{suffix}. Fetch origin/{branch} or pass --base <sha>."
        )
    if expected_ancestor and not _is_ancestor(repo_root, expected_ancestor, full_ref):
        suffix = f" ({fetch_detail})" if fetch_detail else ""
        raise ValueError(
            f"{remote_ref} is stale and does not contain expected base commit "
            f"{expected_ancestor[:12]}{suffix}. Fetch origin/{branch} and retry."
        )
    return remote_ref


def ensure_pr_head_commit(repo_root: Path, pr_number: int, head_sha: str) -> None:
    """Ensure *head_sha* exists locally, fetching :code:`pull/<pr>/head` when needed."""

    if _git_commit_exists(repo_root, head_sha):
        return
    if _has_origin_remote(repo_root):
        subprocess.run(
            [
                "git",
                "-C",
                str(repo_root),
                "fetch",
                "--quiet",
                "--no-tags",
                "origin",
                f"pull/{pr_number}/head",
            ],
            capture_output=True,
            text=True,
            check=False,
            env=clean_git_env(),
        )
    if not _git_commit_exists(repo_root, head_sha):
        raise ValueError(
            f"Commit {head_sha[:12]} for PR #{pr_number} is not available locally; "
            f"fetch origin pull/{pr_number}/head."
        )


def default_base_ref(repo_root: Path) -> str:
    """Default remote base ref (:code:`origin/main` when present, else :code:`origin/HEAD`)."""

    if _git_ref_exists(repo_root, "refs/remotes/origin/main"):
        return "origin/main"
    sym = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "symbolic-ref",
            "--quiet",
            "--short",
            "refs/remotes/origin/HEAD",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=clean_git_env(),
    )
    if sym.returncode == 0 and sym.stdout.strip():
        ref = sym.stdout.strip()
        if ref.startswith("origin/"):
            return ensure_remote_branch(repo_root, ref.removeprefix("origin/"))
        return ref
    return ensure_remote_branch(repo_root, "main")


def resolve_commit_sha(repo_root: Path, rev: str) -> str:
    """Resolve a git ref or SHA to a full 40-character commit SHA."""

    completed = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", f"{rev}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
        env=clean_git_env(),
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        raise ValueError(f"Could not resolve commit {rev!r}.")
    return completed.stdout.strip()


def resolve_tree_sha(repo_root: Path, commit_sha: str) -> str:
    """Resolve the tree SHA recorded by *commit_sha*."""

    completed = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", f"{commit_sha}^{{tree}}"],
        capture_output=True,
        text=True,
        check=False,
        env=clean_git_env(),
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        raise ValueError(f"Could not resolve tree for commit {commit_sha!r}.")
    return completed.stdout.strip()


def resolve_merge_base(repo_root: Path, base_ref: str, head_sha: str) -> str:
    """Resolve *base_ref* to a 40-char SHA, or compute merge-base with *head_sha*."""

    base = base_ref.strip()
    if not base:
        raise ValueError("--base must be a ref or SHA, got empty string")
    if _HEX_SHA_RE.fullmatch(base):
        return base
    completed = subprocess.run(
        ["git", "-C", str(repo_root), "merge-base", base, head_sha],
        capture_output=True,
        text=True,
        check=False,
        env=clean_git_env(),
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        raise ValueError(f"Could not resolve merge-base for {base} and {head_sha[:12]}.")
    return completed.stdout.strip()


def resolve_local_run(
    repo_root: Path,
    *,
    driver: DriverChoice | None = None,
    repo: str | None = None,
    pr_number: int | None = None,
    head_arg: str | None = None,
    base_arg: str | None = None,
    tree_arg: str | None = None,
    follow_up: bool = False,
    no_triage: bool = False,
) -> ResolvedLocalRun:
    """Resolve and validate every input for a local review run before execution."""

    if follow_up:
        if pr_number is None:
            raise ValueError("--follow-up requires --pr <N>")
        return ResolvedLocalRun(
            driver=driver,
            follow_up=True,
            no_triage=no_triage,
            pr_number=pr_number,
        )

    unstaged = _unstaged_tracked_paths(repo_root)
    if unstaged:
        preview = ", ".join(unstaged[:5])
        suffix = "" if len(unstaged) <= 5 else f", and {len(unstaged) - 5} more"
        raise ValueError(
            "A review covers the index, which is the tree a commit records. Stage the "
            f"changes you want reviewed. Unstaged tracked paths: {preview}{suffix}"
        )

    tree_sha = _index_tree(repo_root)
    if tree_arg is not None and tree_arg != tree_sha:
        raise ValueError(
            "The index does not describe --tree; refusing to review a tree nothing here "
            f"carries. index={tree_sha[:12]} --tree={tree_arg[:12]}."
        )

    local_head = resolve_commit_sha(repo_root, "HEAD")
    head_sha = resolve_commit_sha(repo_root, head_arg) if head_arg else local_head
    if head_arg and head_sha != local_head:
        raise ValueError(
            "Local HEAD does not match --head; refusing to review stale code. "
            f"local={local_head[:12]} --head={head_sha[:12]}."
        )

    if pr_number is not None:
        refs = fetch_pr_refs(pr_number, repo=repo)
        if head_sha != refs.head_sha:
            raise ValueError(
                f"PR #{pr_number} head is {refs.head_sha} but local HEAD is {head_sha}. "
                "Check out the PR's head before reviewing it locally."
            )
        head_tree = resolve_tree_sha(repo_root, head_sha)
        if tree_sha != head_tree:
            raise ValueError(
                f"The index does not match the tree of PR #{pr_number}'s head {head_sha[:12]}. "
                "Commit and push staged work, or review the branch without --pr."
            )
        if base_arg is None:
            remote_base = ensure_remote_branch(
                repo_root, refs.base_ref, expected_ancestor=refs.base_sha
            )
            base_sha = resolve_merge_base(repo_root, remote_base, head_sha)
        else:
            base_sha = resolve_merge_base(repo_root, base_arg, head_sha)
    else:
        if base_arg is None:
            base_sha = resolve_merge_base(repo_root, default_base_ref(repo_root), head_sha)
        else:
            base_sha = resolve_merge_base(repo_root, base_arg, head_sha)

    return ResolvedLocalRun(
        driver=driver,
        follow_up=False,
        no_triage=no_triage,
        pr_number=pr_number,
        head_sha=head_sha,
        base_sha=base_sha,
        tree_sha=tree_sha,
    )


def render_shell_assignments(resolved: ResolvedLocalRun) -> str:
    """Render shell-escaped assignments for thin wrapper scripts."""

    pairs = [
        ("RESOLVED_DRIVER", resolved.driver or ""),
        ("RESOLVED_FOLLOW_UP", "1" if resolved.follow_up else ""),
        ("RESOLVED_NO_TRIAGE", "1" if resolved.no_triage else ""),
        ("RESOLVED_PR", "" if resolved.pr_number is None else str(resolved.pr_number)),
        ("RESOLVED_HEAD", resolved.head_sha or ""),
        ("RESOLVED_BASE", resolved.base_sha or ""),
        ("RESOLVED_TREE", resolved.tree_sha or ""),
    ]
    return "\n".join(f"{name}={shlex.quote(value)}" for name, value in pairs)


def _unstaged_tracked_paths(repo_root: Path) -> list[str]:
    completed = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--name-only"],
        capture_output=True,
        text=True,
        check=True,
        env=clean_git_env(),
    )
    return [line for line in completed.stdout.splitlines() if line]


def _index_tree(repo_root: Path) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo_root), "write-tree"],
        capture_output=True,
        text=True,
        check=False,
        env=clean_git_env(),
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        detail = completed.stderr.strip() or completed.stdout.strip() or "git write-tree failed"
        raise ValueError(
            f"Could not write the index as a tree, so there is nothing to review: {detail}"
        )
    return completed.stdout.strip()


def _git_ref_exists(repo_root: Path, full_ref: str) -> bool:
    completed = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", "--quiet", full_ref],
        capture_output=True,
        text=True,
        check=False,
        env=clean_git_env(),
    )
    return completed.returncode == 0


def _git_commit_exists(repo_root: Path, sha: str) -> bool:
    completed = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", "--quiet", f"{sha}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
        env=clean_git_env(),
    )
    return completed.returncode == 0


def _is_ancestor(repo_root: Path, ancestor: str, descendant: str) -> bool:
    completed = subprocess.run(
        ["git", "-C", str(repo_root), "merge-base", "--is-ancestor", ancestor, descendant],
        capture_output=True,
        text=True,
        check=False,
        env=clean_git_env(),
    )
    return completed.returncode == 0


def _has_origin_remote(repo_root: Path) -> bool:
    completed = subprocess.run(
        ["git", "-C", str(repo_root), "remote", "get-url", "origin"],
        capture_output=True,
        text=True,
        check=False,
        env=clean_git_env(),
    )
    return completed.returncode == 0
