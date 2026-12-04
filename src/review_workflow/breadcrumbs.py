from __future__ import annotations

from dataclasses import dataclass

from review_workflow.local_markers import (
    REMOTE_SKIP_HEAD_MARKER,
    REMOTE_SKIP_MARKER,
    REMOTE_SKIP_REASON_MARKER,
    REPORT_SCHEMA_MARKER,
    REPORT_SOURCE_MARKER,
)
from review_workflow.renderers import github_pr

LOCAL_APPROVAL_SKIP_REASON = "local review approved current head"


@dataclass(frozen=True)
class RemoteSkipOutcome:
    """Whether a remote-skip breadcrumb was posted, with its body or why not."""

    posted: bool
    reason: str | None = None
    body: str | None = None


def should_post_remote_skip(reason: str) -> bool:
    """Return whether a no-review decision should leave a PR breadcrumb."""

    return reason.startswith(LOCAL_APPROVAL_SKIP_REASON)


def render_remote_skip_record(
    *,
    repo: str,
    pr_number: int,
    head_sha: str,
    reason: str,
) -> str:
    return (
        "\n".join(
            [
                REMOTE_SKIP_MARKER,
                f"<!-- {REPORT_SCHEMA_MARKER}: 1 -->",
                f"<!-- {REPORT_SOURCE_MARKER}: remote -->",
                f"<!-- {REMOTE_SKIP_HEAD_MARKER}: {head_sha} -->",
                f"<!-- {REMOTE_SKIP_REASON_MARKER}: {reason} -->",
                "",
                "## Remote Review Skipped",
                "",
                "A trusted local review approval already covers this PR head, "
                "so the remote specialist review did not run.",
                "",
                f"PR: {repo}#{pr_number}",
                f"Head: `{head_sha}`",
                f"Reason: `{reason}`",
            ]
        ).rstrip()
        + "\n"
    )


def post_remote_skip_record(
    *,
    repo: str,
    pr_number: int,
    head_sha: str,
    reason: str,
) -> RemoteSkipOutcome:
    if not should_post_remote_skip(reason):
        return RemoteSkipOutcome(posted=False, reason="skip reason does not require a breadcrumb")
    if _remote_skip_exists_for_head(repo=repo, pr_number=pr_number, head_sha=head_sha):
        return RemoteSkipOutcome(
            posted=False, reason="remote skip breadcrumb already exists for head"
        )
    body = render_remote_skip_record(
        repo=repo,
        pr_number=pr_number,
        head_sha=head_sha,
        reason=reason,
    )
    github_pr.contract.run_gh(
        [
            "api",
            "--method",
            "POST",
            f"repos/{repo}/issues/{pr_number}/comments",
            "-f",
            f"body={body}",
        ]
    )
    return RemoteSkipOutcome(posted=True, body=body)


def _remote_skip_exists_for_head(*, repo: str, pr_number: int, head_sha: str) -> bool:
    comments = github_pr.contract.gh_paginated_list(
        f"repos/{repo}/issues/{pr_number}/comments?per_page=100"
    )
    head_marker = f"<!-- {REMOTE_SKIP_HEAD_MARKER}: {head_sha} -->"
    return any(
        REMOTE_SKIP_MARKER in str(comment.get("body") or "")
        and head_marker in str(comment.get("body") or "")
        for comment in comments
        if isinstance(comment, dict)
    )
