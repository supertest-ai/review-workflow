from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Literal

from review_workflow.classify import verify_declared_pr_native_authority
from review_workflow.contract import (
    APPROVED_REVIEW_BODY,
    APPROVED_STATUS_CONTEXT,
    BOT_LOGINS,
    CHANGES_REQUESTED_REVIEW_BODY,
    CLAUDE_REVIEW_PREFIX,
    list_commit_statuses,
    list_reviews,
)
from review_workflow.local_packet import ReviewDecisionRecord

SUBPROCESS_TIMEOUT_SECONDS = 60
Verdict = Literal["approve", "changes-requested"]

_CLASSIFY_REVIEW_CODE = """
import sys

from review_workflow.classify import classify_review_from_github
from review_workflow.local_packet import ReviewDecisionRecord

repo, pr_number, head_sha = sys.argv[1:4]
decision = classify_review_from_github(repo, int(pr_number), head_sha)
print(ReviewDecisionRecord.from_decision(decision).model_dump_json(exclude_unset=True))
"""


@dataclass(frozen=True)
class Evaluation:
    status: Literal["pass", "fail", "wait"]
    reason: str


def run(args: list[str], *, timeout_seconds: float = SUBPROCESS_TIMEOUT_SECONDS) -> str:
    result = subprocess.run(
        args,
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    return result.stdout


def classify_review(
    repository: str,
    pr_number: str,
    head_sha: str,
    *,
    timeout_seconds: float = SUBPROCESS_TIMEOUT_SECONDS,
) -> ReviewDecisionRecord:
    output = run(
        [
            sys.executable,
            "-c",
            _CLASSIFY_REVIEW_CODE,
            repository,
            pr_number,
            head_sha,
        ],
        timeout_seconds=timeout_seconds,
    )
    return ReviewDecisionRecord.model_validate_json(output)


def review_verdict_for_head(reviews: list[dict[str, Any]], head_sha: str) -> Verdict | None:
    matching = [
        review
        for review in reviews
        if _is_bot_review(review)
        and review.get("commit_id") == head_sha
        and str(review.get("body") or "").startswith(CLAUDE_REVIEW_PREFIX)
    ]
    for review in reversed(matching):
        body = str(review.get("body") or "")
        state = str(review.get("state") or "")
        if state == "CHANGES_REQUESTED" and body == CHANGES_REQUESTED_REVIEW_BODY:
            return "changes-requested"
        if state == "COMMENTED" and body == APPROVED_REVIEW_BODY:
            return "approve"
    return None


def approval_status_exists(statuses: list[dict[str, Any]]) -> bool:
    matching = [status for status in statuses if status.get("context") == APPROVED_STATUS_CONTEXT]
    if not matching:
        return False
    latest = max(matching, key=lambda status: str(status.get("created_at") or ""))
    return latest.get("state") == "success"


def evaluate(repository: str, pr_number: str, head_sha: str) -> Evaluation:
    reviews = list_reviews(
        repository,
        pr_number,
        timeout_seconds=SUBPROCESS_TIMEOUT_SECONDS,
    )
    verdict = review_verdict_for_head(reviews, head_sha)
    if verdict == "approve":
        return Evaluation("pass", f"Claude approved current head {head_sha}.")
    if verdict == "changes-requested":
        return Evaluation("fail", f"Claude requested changes on current head {head_sha}.")
    if approval_status_exists(
        list_commit_statuses(
            repository,
            head_sha,
            timeout_seconds=SUBPROCESS_TIMEOUT_SECONDS,
        )
    ):
        return Evaluation("pass", f"Claude approved current head {head_sha}.")

    authority = verify_declared_pr_native_authority(
        repository,
        int(pr_number),
        head_sha,
        timeout_seconds=SUBPROCESS_TIMEOUT_SECONDS,
    )
    if authority.status == "valid":
        return Evaluation("pass", authority.reason)
    if authority.status == "invalid":
        return Evaluation("fail", authority.reason)

    decision = classify_review(repository, pr_number, head_sha)
    mode = decision.mode
    reason = decision.reason
    if mode == "no_review":
        return Evaluation("pass", f"Claude review not required for current head: {reason}")
    if mode == "ignored_event":
        return Evaluation("wait", f"Ignored event is not a merge verdict: {reason}")
    if mode in ("first", "follow_up", "escalated"):
        return Evaluation(
            "wait", f"Waiting for Claude verdict; classifier mode is {mode}: {reason}"
        )
    raise ValueError(f"Unexpected classifier mode {mode!r} for current head {head_sha}")


def _is_bot_review(review: dict[str, Any]) -> bool:
    user = review.get("user")
    login = user.get("login") if isinstance(user, dict) else None
    return login in BOT_LOGINS
