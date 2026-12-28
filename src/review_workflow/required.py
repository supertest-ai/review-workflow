#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ValidationError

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


def gate(
    *,
    repository: str,
    pr_number: str,
    head_sha: str,
    timeout_seconds: int,
    poll_seconds: int,
    max_consecutive_errors: int = 3,
) -> int:
    deadline = time.monotonic() + timeout_seconds
    consecutive_error_reason: str | None = None
    consecutive_errors = 0
    while True:
        try:
            evaluation = evaluate(repository, pr_number, head_sha)
            consecutive_error_reason = None
            consecutive_errors = 0
        except (
            RuntimeError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            json.JSONDecodeError,
            ValidationError,
        ) as exc:
            reason = f"Unable to evaluate Claude review yet: {exc}"
            if reason == consecutive_error_reason:
                consecutive_errors += 1
            else:
                consecutive_error_reason = reason
                consecutive_errors = 1
            if consecutive_errors >= max_consecutive_errors:
                print(reason, file=sys.stderr)
                print(
                    f"Failed after {consecutive_errors} consecutive evaluation errors.",
                    file=sys.stderr,
                )
                return 1
            evaluation = Evaluation("wait", reason)

        print(evaluation.reason)
        if evaluation.status == "pass":
            return 0
        if evaluation.status == "fail":
            return 1

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(
                f"Timed out waiting for a Claude review verdict on PR #{pr_number} at {head_sha}.",
                file=sys.stderr,
            )
            return 1
        time.sleep(min(poll_seconds, max(1, int(remaining))))


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m review_workflow.required",
        description=(
            "Wait for a pull request head's review verdict. Passes on an approval, or when "
            "the head needs no review. Fails on changes requested, a timeout, or three "
            "identical errors in a row."
        ),
        epilog="Exits 0 when it passes and 1 when it fails.",
    )
    parser.add_argument("--repo", required=True, metavar="OWNER/NAME", help="Repository of the PR.")
    parser.add_argument("--pr", required=True, metavar="NUMBER", help="Pull request number.")
    parser.add_argument("--head", required=True, metavar="SHA", help="Head commit to check.")
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=1200,
        metavar="SECONDS",
        help="Seconds to wait for a verdict. Default: %(default)s.",
    )
    parser.add_argument(
        "--poll-seconds",
        type=int,
        default=30,
        metavar="SECONDS",
        help="Seconds between checks. Default: %(default)s.",
    )
    args = parser.parse_args()
    return gate(
        repository=args.repo,
        pr_number=args.pr,
        head_sha=args.head,
        timeout_seconds=args.timeout_seconds,
        poll_seconds=args.poll_seconds,
        max_consecutive_errors=3,
    )


if __name__ == "__main__":
    raise SystemExit(main())
