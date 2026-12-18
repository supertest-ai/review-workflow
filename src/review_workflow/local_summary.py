from __future__ import annotations

import contextlib
import subprocess
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, ValidationError

if TYPE_CHECKING:
    from pathlib import Path

    from review_workflow.extract_result import NormalizedFinding

from review_workflow import contract, local_validate, run_artifact
from review_workflow.contract import (
    APPROVED_STATUS_CONTEXT,
    BOT_LOGINS,
    CHANGES_REQUESTED_REVIEW_BODY,
    CLAUDE_REVIEW_PREFIX,
    list_reviews,
)
from review_workflow.local_markers import (
    LOCAL_HEAD_MARKER,
    LOCAL_SUMMARY_MARKER,
    LOCAL_VERDICT_MARKER,
    REPORT_SCHEMA_MARKER,
    REPORT_SOURCE_MARKER,
)
from review_workflow.local_packet import DEFAULT_PACKET_DIR
from review_workflow.renderers import github_pr
from review_workflow.report import Finding, SpecialistResult

# The label a packet with no verdict carries in human-facing output. The verdict
# markers only ever parse ``approve``/``changes-requested``, so this label is
# inert to every consumer that reads a review outcome back off a comment. A
# broken packet counts as neither an approval nor a review.
INCOMPLETE_VERDICT_LABEL = "review-incomplete"


class LocalSummary(local_validate.ValidationReport):
    """The contents of local-summary.json: a validation report and its rendered markdown."""

    marker: str
    # local-summary.md holds the markdown, so local-summary.json leaves it out.
    markdown: str = Field(default="", exclude=True)


def summarize_packet(
    packet_dir: Path = DEFAULT_PACKET_DIR,
    *,
    dismissals: tuple[local_validate.Dismissal, ...] = (),
) -> LocalSummary:
    report = local_validate.validate_packet(packet_dir, dismissals=dismissals)
    return LocalSummary(
        **report.model_dump(exclude_unset=True),
        marker=LOCAL_SUMMARY_MARKER,
        markdown=render_markdown(report),
    )


def write_summary(
    *,
    packet_dir: Path = DEFAULT_PACKET_DIR,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
    dismissals: tuple[local_validate.Dismissal, ...] = (),
    ledger_root: Path,
) -> LocalSummary:
    summary = summarize_packet(packet_dir, dismissals=dismissals)
    saved_summary = None
    with contextlib.suppress(FileNotFoundError, ValidationError):
        saved_summary = LocalSummary.model_validate_json(
            (json_output or packet_dir / "local-summary.json").read_bytes()
        )
    summary.review_run = run_artifact.write_review_run(
        packet_dir=packet_dir,
        summary=summary,
        publication_level="level_0_local",
        ledger_root=ledger_root,
        saved_summary=saved_summary,
    )
    if json_output is not None:
        # local-summary.json travels in Moon's cache and enters the packet
        # digest; omit spend telemetry so cache hits record no spend and
        # re-finalizing a restored packet keeps its digest unchanged.
        json_output.write_text(
            summary.model_dump_json(
                indent=2,
                exclude_unset=True,
                exclude={"review_run": {"usage"}},
            )
        )
    if markdown_output is not None:
        markdown_output.write_text(summary.markdown)
    return summary


def post_summary(
    packet_dir: Path = DEFAULT_PACKET_DIR,
    *,
    ledger_root: Path,
    dismissals: tuple[local_validate.Dismissal, ...] | None = None,
    pr_number: int | None = None,
    repo: str | None = None,
    head_sha: str | None = None,
    from_cache: bool = False,
    cache_hash: str | None = None,
) -> LocalSummary:
    summary = summarize_packet(
        packet_dir,
        dismissals=dismissals if dismissals is not None else packet_dismissals(packet_dir),
    )
    if pr_number is not None:
        # PR-agnostic packet: caller (the workflow) knows the PR. Override
        # the manifest's None with the explicit value so posting can proceed.
        summary.pr_number = pr_number
    if repo is not None:
        summary.repo = repo
    if head_sha is not None:
        # A packet attests to a tree, and the commit carrying that tree is
        # settled after the review: staged work is reviewed on the commit it
        # will sit on top of. The verdict has to reach the commit the pull
        # request actually carries, so the caller names it.
        summary.head_sha = head_sha
    return _post_summary(
        summary,
        packet_dir=packet_dir,
        ledger_root=ledger_root,
        from_cache=from_cache,
        cache_hash=cache_hash,
    )


def _post_summary(
    summary: LocalSummary,
    *,
    packet_dir: Path,
    ledger_root: Path,
    from_cache: bool = False,
    cache_hash: str | None = None,
) -> LocalSummary:
    _require_pr_backed_summary(summary)
    rendered = github_pr.publish(
        repository=str(summary.repo),
        pr_number=str(summary.pr_number),
        head_sha=str(summary.head_sha),
        context=_github_context(summary),
        results=_specialist_results(summary),
        findings=_findings(summary),
        dismissed_findings=tuple(summary.dismissed_findings),
        missing=summary.missing_results,
        unparseable=summary.malformed_results,
        synthesis=_local_synthesis(summary),
        source="local",
        from_cache=from_cache,
        cache_hash=cache_hash,
        verdict=str(summary.verdict or INCOMPLETE_VERDICT_LABEL),
        follow_up_unresolved=tuple(summary.follow_up_unresolved),
        follow_up_needs_full_review=tuple(summary.follow_up_needs_full_review),
    )
    body_path = packet_dir / "local-summary.md"
    body_path.write_text(rendered)
    # Persist the audit trail BEFORE attempting the verdict-finalization side
    # effects. If the verdict PR Review or commit status API call fails (rate
    # limit, transient 502, etc.), the ledger still records that the comment
    # got posted — we don't silently lose evidence of the run.
    summary.review_run = run_artifact.write_review_run(
        packet_dir=packet_dir,
        summary=summary,
        publication_level="level_2_github_pr",
        published_to_github=True,
        ledger_root=ledger_root,
    )
    # Atomic verdict finalization: PR Review + Review/verdict commit status.
    # Folded in from the legacy ``verdict submit`` workflow step so posting
    # is one Python call instead of two.
    _finalize_verdict(summary)
    return summary


def _verdict_submit_review(
    repository: str, pr_number: str, head_sha: str, event: str, body: str
) -> None:
    contract.run_gh(
        [
            "api",
            "--method",
            "POST",
            f"repos/{repository}/pulls/{pr_number}/reviews",
            "-f",
            f"event={event}",
            "-f",
            f"body={body}",
            "-f",
            f"commit_id={head_sha}",
        ]
    )


def _verdict_dismiss_review(repository: str, pr_number: str, review_id: int) -> None:
    contract.run_gh(
        [
            "api",
            "--method",
            "PUT",
            f"repos/{repository}/pulls/{pr_number}/reviews/{review_id}/dismissals",
            "-f",
            "message=Claude review approved the latest head; dismissing stale bot-requested changes.",
        ]
    )


def _verdict_submit_approval_status(repository: str, head_sha: str) -> None:
    contract.run_gh(
        [
            "api",
            "--method",
            "POST",
            f"repos/{repository}/statuses/{head_sha}",
            "-f",
            "state=success",
            "-f",
            f"context={APPROVED_STATUS_CONTEXT}",
            "-f",
            "description=Claude review approved the latest head.",
        ]
    )


def _verdict_matching_review_exists(
    reviews: list[dict[str, Any]],
    head_sha: str,
    state: str,
    body: str,
) -> bool:
    return any(
        review["user"]["login"] in BOT_LOGINS
        and review.get("commit_id") == head_sha
        and review.get("state") == state
        and review.get("body") == body
        for review in reviews
    )


def _verdict_is_claude_review(review: dict[str, Any]) -> bool:
    return str(review.get("body") or "").startswith(CLAUDE_REVIEW_PREFIX)


def _finalize_verdict(summary: LocalSummary) -> None:
    """Atomically write PR Review + verdict commit status from a summary.

    The PR comment has already been written by :func:`_post_summary`; this
    function only adds the formal PR Review (REQUEST_CHANGES on
    changes-requested, dismiss-stale on approve) and the success commit status.
    """
    repository = str(summary.repo)
    pr_number = str(summary.pr_number)
    head_sha = str(summary.head_sha)
    verdict_value = summary.verdict

    reviews = list_reviews(repository, pr_number)

    if verdict_value == "changes-requested":
        body = CHANGES_REQUESTED_REVIEW_BODY
        if _verdict_matching_review_exists(reviews, head_sha, "CHANGES_REQUESTED", body):
            return
        _verdict_submit_review(repository, pr_number, head_sha, "REQUEST_CHANGES", body)
        return

    if verdict_value != "approve":
        # Unexpected verdict; don't touch GitHub state.
        return

    # Approve path: dismiss any stale CHANGES_REQUESTED reviews from our bot,
    # then set the approval status on the head.
    for review in reviews:
        if (
            review["user"]["login"] in BOT_LOGINS
            and review.get("state") == "CHANGES_REQUESTED"
            and _verdict_is_claude_review(review)
        ):
            with contextlib.suppress(subprocess.CalledProcessError):
                # Tolerated: re-check below.
                _verdict_dismiss_review(repository, pr_number, review["id"])
    refreshed = list_reviews(repository, pr_number)
    stale = [
        review
        for review in refreshed
        if review["user"]["login"] in BOT_LOGINS
        and review.get("state") == "CHANGES_REQUESTED"
        and _verdict_is_claude_review(review)
    ]
    if stale:
        stale_ids = ", ".join(str(review["id"]) for review in stale)
        # Match the legacy ``verdict.main`` behavior — print the failure and
        # bail without writing the approval status. Raising would prevent the
        # PR from ever surfacing approve once the stale reviews are sorted.
        print(
            f"Warning: failed to clear stale requested-changes reviews: {stale_ids}; "
            "approval status NOT written"
        )
        return
    _verdict_submit_approval_status(repository, head_sha)


def _require_pr_backed_summary(summary: LocalSummary) -> None:
    if summary.pr_number is None:
        raise ValueError(
            "Cannot publish a branch-only local review to GitHub without --pr <number>."
        )
    if not summary.repo or "/" not in summary.repo:
        raise ValueError(
            "Cannot publish a local review to GitHub without a valid owner/name repository."
        )


def _github_context(summary: LocalSummary) -> github_pr.RenderContext:
    return github_pr.RenderContext(
        repo=summary.repo,
        pr_number=summary.pr_number,
        head_sha=summary.head_sha,
        mode=summary.mode,
        review_intent=summary.review_intent,
        review_driver=summary.review_driver,
        review_origin=summary.review_origin,
        specialists=summary.specialists,
        skipped_specialists=summary.skipped_specialists,
    )


def _specialist_results(
    summary: local_validate.ValidationReport,
) -> dict[str, SpecialistResult]:
    return {
        data.specialist: SpecialistResult(
            specialist=data.specialist,
            status=data.status,
            findings=tuple(Finding.from_json(finding) for finding in data.findings),
            result=data.result,
            reason=data.reason,
        )
        for data in (summary.specialist_results or {}).values()
    }


def _findings(summary: LocalSummary) -> tuple[Finding, ...]:
    return tuple(Finding.from_json(item) for item in summary.findings)


class _SavedDismissals(BaseModel):
    dismissed_findings: list[run_artifact.DismissedFinding]


def packet_dismissals(packet_dir: Path) -> tuple[local_validate.Dismissal, ...]:
    """Read finalized dismissals from the summary that travels with the cached packet."""
    try:
        saved = (packet_dir / "local-summary.json").read_bytes()
    except FileNotFoundError:
        # A standalone summarize can write only the run artifact.
        try:
            saved = (packet_dir / run_artifact.PACKET_ARTIFACT_NAME).read_bytes()
        except FileNotFoundError:
            return ()
    return tuple(
        local_validate.ResolvedDismissal(id=item.id, rationale=item.rationale)
        for item in _SavedDismissals.model_validate_json(saved).dismissed_findings
    )


def _follow_up_assessment(summary: local_validate.ValidationReport) -> str:
    follow_up_result = summary.follow_up_result
    return follow_up_result.overall_assessment if follow_up_result is not None else ""


def _local_synthesis(summary: LocalSummary) -> dict[str, Any] | None:
    assessment = _follow_up_assessment(summary)
    return {"overall_assessment": assessment} if assessment else None


def render_markdown(summary: local_validate.ValidationReport) -> str:
    verdict = summary.verdict or INCOMPLETE_VERDICT_LABEL
    status = summary.status
    head_sha = summary.head_sha or "unknown"
    lines = [
        LOCAL_SUMMARY_MARKER,
        f"<!-- {REPORT_SCHEMA_MARKER}: 1 -->",
        f"<!-- {REPORT_SOURCE_MARKER}: local -->",
        f"<!-- {LOCAL_HEAD_MARKER}: {head_sha} -->",
        f"<!-- {LOCAL_VERDICT_MARKER}: {verdict} -->",
        "",
        f"## Review - {verdict}",
        "",
        f"`{head_sha}` on {_target_label(summary)}",
        "",
        "<details><summary>Classification</summary>",
        "",
        f"- Mode: `{summary.mode or 'unknown'}`",
        f"- Packet: `{summary.packet_kind or 'unknown'}`",
        f"- Status: `{status}`",
        "",
        "</details>",
        "",
    ]

    outcomes = github_pr.specialist_outcome_rows(
        summary.specialists, _specialist_results(summary), summary.skipped_specialists
    )
    if outcomes:
        lines.extend(["### Specialists", "", *outcomes, ""])

    missing = summary.missing_results
    malformed = summary.malformed_results
    if missing or malformed:
        lines.extend(["### Incomplete Results", ""])
        if missing:
            lines.append("Missing result files: " + ", ".join(f"`{item}`" for item in missing))
        if malformed:
            lines.append("Malformed result files: " + ", ".join(f"`{item}`" for item in malformed))
        lines.append("")

    findings = summary.findings
    dismissed_findings = summary.dismissed_findings
    if findings:
        blocking = [finding for finding in findings if finding.blocking]
        nonblocking = [finding for finding in findings if not finding.blocking]
        if blocking:
            lines.extend(["### Blocking Findings", "", *_finding_rows(blocking), ""])
        if nonblocking:
            lines.extend(["### Non-Blocking Findings", "", *_finding_rows(nonblocking), ""])
    if dismissed_findings:
        lines.extend(
            [
                "### Dismissed Findings",
                "",
                *github_pr.dismissed_finding_rows(dismissed_findings),
                "",
            ]
        )
    if not findings and not dismissed_findings:
        lines.extend(["No findings were reported.", ""])

    assessment = _follow_up_assessment(summary)
    if assessment:
        lines.extend(["### Assessment", "", assessment, ""])
    validation_errors = summary.follow_up_validation_errors
    if validation_errors:
        lines.extend(["### Follow-Up Validation Issues", ""])
        lines.extend(f"- {item}" for item in validation_errors)
        lines.append("")

    unresolved = summary.follow_up_unresolved
    needs_full_review = summary.follow_up_needs_full_review
    if unresolved or needs_full_review:
        lines.extend(["### Follow-Up Thread Status", ""])
        for item in unresolved:
            lines.append(
                "- `{item_id}` unresolved: {reason}".format(
                    item_id=_escape_table_cell(item.item_id),
                    reason=_escape_table_cell(item.reason or "Still unresolved."),
                )
            )
        for item in needs_full_review:
            lines.append(
                "- `{item_id}` needs full review: {reason}".format(
                    item_id=_escape_table_cell(item.item_id),
                    reason=_escape_table_cell(
                        item.reason or "Bounded follow-up evidence was insufficient."
                    ),
                )
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _target_label(summary: local_validate.ValidationReport) -> str:
    repo = summary.repo or "unknown"
    pr_number = summary.pr_number
    if pr_number is not None:
        return f"{repo}#{pr_number}"
    branch = summary.branch
    if branch:
        return f"{repo} branch `{branch}`"
    return str(repo)


def _finding_rows(findings: list[NormalizedFinding]) -> list[str]:
    rows = ["| Priority | Specialist | File | Finding |", "|---|---|---|---|"]
    for finding in findings:
        file_ref = f"`{_escape_table_cell(finding.file)}:{finding.line}`"
        rows.append(
            f"| {_escape_table_cell(finding.priority)} | {_escape_table_cell(finding.specialist)} | {file_ref} | {_escape_table_cell(finding.title or finding.issue)} |"
        )
    return rows


def _escape_table_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")
