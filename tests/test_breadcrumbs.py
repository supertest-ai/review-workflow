from __future__ import annotations

from review_workflow import breadcrumbs


def test_remote_skip_publishes_only_local_approvals_once_per_head(monkeypatch) -> None:
    comments = [{"body": "An unrelated comment"}]

    def post(args: list[str], **_: object) -> str:
        body = next(arg.removeprefix("body=") for arg in args if arg.startswith("body="))
        comments.append({"body": body})
        return "{}"

    monkeypatch.setattr(
        breadcrumbs.github_pr.contract, "gh_paginated_list", lambda *args, **kwargs: comments
    )
    monkeypatch.setattr(breadcrumbs.github_pr.contract, "run_gh", post)
    target = {"repo": "example/project", "pr_number": 42, "head_sha": "reviewed-head"}

    skipped = breadcrumbs.post_remote_skip_record(**target, reason="Draft pull request")
    assert skipped.posted is False
    assert len(comments) == 1

    reason = breadcrumbs.LOCAL_APPROVAL_SKIP_REASON + "; evidence retained"
    posted = breadcrumbs.post_remote_skip_record(**target, reason=reason)
    assert posted.posted is True
    assert len(comments) == 2
    for supplied in ("example/project#42", "reviewed-head", reason):
        assert supplied in comments[-1]["body"]
    assert posted.body == comments[-1]["body"]

    repeated = breadcrumbs.post_remote_skip_record(**target, reason=reason)
    assert repeated.posted is False
    assert len(comments) == 2

    target["head_sha"] = "next-head"
    next_head = breadcrumbs.post_remote_skip_record(**target, reason=reason)
    assert next_head.posted is True
    assert len(comments) == 3
    assert "next-head" in comments[-1]["body"]
