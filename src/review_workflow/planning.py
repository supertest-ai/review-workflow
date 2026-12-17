from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from review_workflow.classify import (
    ReviewAnchor,
    ReviewChangedFile,
    ReviewCommit,
    ReviewVerdict,
    classify_local_convergence,
)
from review_workflow.local_packet import PriorFinding, PriorReviewContext, ReviewDecisionRecord
from review_workflow.routing import LocalConvergenceRouting

if TYPE_CHECKING:
    from collections.abc import Iterable

    from review_workflow.extract_result import NormalizedFinding
    from review_workflow.run_artifact import DismissedFinding, LedgerEntry

DiffLoader = Callable[[str, str], tuple[tuple[ReviewChangedFile, ...], tuple[ReviewCommit, ...]]]
RoutingLoader = Callable[[], LocalConvergenceRouting]
NoBaselineReporter = Callable[[str], None]
"""Told why a recorded prior cannot bound this pass."""


@dataclass(frozen=True)
class RebasedReview:
    """The current branch patches that differ from the prior's patches."""

    base_sha: str
    files: tuple[ReviewChangedFile, ...]
    diff: str
    unchanged: frozenset[str]


AnchorResolver = Callable[[str], ReviewAnchor | RebasedReview | None]
"""Resolve the reviewed object to a usable anchor or a bounded rebase diff."""


@dataclass(frozen=True)
class LocalReviewPlan:
    decision: ReviewDecisionRecord
    review_base_sha: str
    rebased_diff: str | None = None


def plan_local_review_from_artifact(
    *,
    artifact: LedgerEntry | None,
    reviewed_oid: str,
    diff_loader: DiffLoader,
    routing_loader: RoutingLoader,
    prior_bot_inline_comments: int,
    prior_bot_pr_comments: int,
    latest_bot_activity: str | None,
    compare_capped: bool = False,
    anchor_resolver: AnchorResolver | None = None,
    on_no_baseline: NoBaselineReporter | None = None,
) -> LocalReviewPlan | None:
    """Build a local review continuation plan from a prior local artifact.

    :param reviewed_oid: the object this pass reviews. A local branch pass reads
        a tree because a commit records the index. A pull-request pass reads
        the pushed head. The prior artifact names its own counterpart so the
        two are compared directly.

    Approved artifacts are trusted approval baselines. Failed artifacts are only
    context: they may bound the next convergence review and carry prior
    findings, but they must never allow a no-review approval.
    """

    if artifact is None:
        return _no_baseline(on_no_baseline, "no_prior_review")
    head_sha = reviewed_oid
    base_sha = artifact.reviewed_oid
    if not base_sha:
        return _no_baseline(on_no_baseline, "prior_names_no_head")
    if base_sha == head_sha:
        return _no_baseline(on_no_baseline, "prior_reviewed_this_head")
    if not artifact.baseline_candidate:
        return _no_baseline(on_no_baseline, "prior_reached_no_verdict")

    anchor_in_history = True
    rebased_diff = None
    resolved = None
    if anchor_resolver is not None:
        resolved = anchor_resolver(base_sha)
        if resolved is None:
            return _no_baseline(on_no_baseline, "anchor_orphaned")

    if isinstance(resolved, RebasedReview):
        if not artifact.approved:
            return _no_baseline(on_no_baseline, "anchor_orphaned")
        base_sha = resolved.base_sha
        files, commits = resolved.files, ()
        rebased_diff = resolved.diff
        anchor_in_history = False
    else:
        if resolved is not None:
            base_sha = resolved.sha
            anchor_in_history = resolved.in_history
            if base_sha == head_sha:
                return _no_baseline(on_no_baseline, "anchor_is_head_unproven")
        files, commits = diff_loader(base_sha, head_sha)

    routing = routing_loader()
    prior_anchor = artifact.reviewed_oid if rebased_diff is not None else base_sha
    if artifact.failed:
        latest_bot_activity = artifact.completed_at or latest_bot_activity or ""
    decision = ReviewDecisionRecord.from_decision(
        classify_local_convergence(
            prior_bot_inline_comments=prior_bot_inline_comments,
            prior_bot_pr_comments=prior_bot_pr_comments,
            latest_bot_verdict=_review_verdict(artifact.verdict),
            latest_bot_activity=latest_bot_activity,
            base_sha=prior_anchor,
            head_sha=head_sha,
            files=files,
            commits_since_review=commits,
            compare_capped=compare_capped,
            routing=routing,
            anchor_in_history=anchor_in_history,
        )
    )
    decision.base_sha = base_sha
    prior_context = _prior_review_context(artifact)
    decision.prior_review_context = prior_context
    if isinstance(resolved, RebasedReview):
        prior_context.findings = [
            item
            for item in prior_context.findings
            if item.file in resolved.unchanged
            and (not item.blocking or item.disposition == "declined")
        ]
    if artifact.failed:
        owners = prior_context.blocking_finding_owners()
        if decision.escalation_trigger is not None:
            for owner in owners:
                if owner not in decision.specialists:
                    decision.specialists.append(owner)
        else:
            selected = routing.convergence_specialists(owners)
            decision.mode = "escalated"
            decision.review_intent = "implementation-convergence"
            decision.reason = (
                f"local review loop continuing from failed local review at {prior_anchor[:12]}; "
                f"running targeted specialists: {', '.join(selected)}"
            )
            decision.specialists = list(selected)

    return LocalReviewPlan(
        decision=decision,
        review_base_sha=base_sha,
        rebased_diff=rebased_diff,
    )


def _review_verdict(value: object) -> ReviewVerdict | None:
    if value in {"approve", "changes-requested"}:
        return cast("ReviewVerdict", value)
    return None


def _prior_review_context(artifact: LedgerEntry) -> PriorReviewContext:
    return PriorReviewContext(
        run_id=artifact.run_id,
        head_sha=artifact.head_sha,
        review_tree_sha=artifact.review_tree_sha,
        verdict=artifact.verdict,
        completed_at=artifact.completed_at,
        findings=_prior_findings(artifact),
    )


def _no_baseline(reporter: NoBaselineReporter | None, reason: str) -> None:
    if reporter is not None:
        reporter(reason)
    return None


def _prior_findings(artifact: LedgerEntry) -> list[PriorFinding]:
    by_id = {item.id: item for item in artifact.findings}
    dispositions = []
    for item in (*artifact.dismissed_findings, *artifact.dispositions):
        current = by_id.get(item.id)
        if current is None or (
            current.title == item.finding.title
            and current.issue == item.finding.issue
            and current.priority == item.finding.priority
        ):
            dispositions.append(item)
    declined = declined_prior_findings(dispositions)
    answered = {item.id for item in declined}
    opened = [_prior_finding(item, "open") for item in artifact.findings]
    return [*(item for item in opened if item.id not in answered), *declined]


def declined_prior_findings(dispositions: Iterable[DismissedFinding]) -> list[PriorFinding]:
    """Carry recorded author responses into a review packet."""

    findings: list[PriorFinding] = []
    seen: set[str] = set()
    for item in dispositions:
        if item.id in seen or item.id != item.finding.id or not item.rationale.strip():
            continue
        seen.add(item.id)
        finding = _prior_finding(item.finding, "declined")
        finding.rationale = item.rationale
        findings.append(finding)
    return findings


def _prior_finding(
    item: NormalizedFinding, disposition: Literal["open", "declined"]
) -> PriorFinding:
    return PriorFinding(
        id=item.id,
        specialist=item.specialist,
        priority=item.priority,
        file=item.file,
        line=item.line,
        title=item.title,
        issue=item.issue,
        blocking=item.blocking,
        disposition=disposition,
    )
