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
    from collections.abc import Iterable, Sequence

    from review_workflow.extract_result import NormalizedFinding
    from review_workflow.run_artifact import DeclinedFinding, LedgerEntry

DiffLoader = Callable[[str, str], tuple[tuple[ReviewChangedFile, ...], tuple[ReviewCommit, ...]]]
RoutingLoader = Callable[[], LocalConvergenceRouting]
NoBaselineReporter = Callable[[str], None]


@dataclass(frozen=True)
class RebasedReview:
    branch_base_sha: str
    files: tuple[ReviewChangedFile, ...]
    diff: str
    unchanged: frozenset[str]


AnchorResolver = Callable[[str], ReviewAnchor | RebasedReview | None]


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
    rounds: Sequence[LedgerEntry] = (),
) -> LocalReviewPlan | None:
    if artifact is None:
        return _no_baseline(on_no_baseline, "no_prior_review")
    head_sha = reviewed_oid
    prior_review_sha = artifact.reviewed_oid
    if not prior_review_sha:
        return _no_baseline(on_no_baseline, "prior_names_no_head")
    if prior_review_sha == head_sha:
        return _no_baseline(on_no_baseline, "prior_reviewed_this_head")
    if not artifact.baseline_candidate:
        return _no_baseline(on_no_baseline, "prior_reached_no_verdict")

    anchor_in_history = True
    rebased_diff = None
    resolved = None
    if anchor_resolver is not None:
        resolved = anchor_resolver(prior_review_sha)
        if resolved is None:
            return _no_baseline(on_no_baseline, "anchor_orphaned")

    if isinstance(resolved, RebasedReview):
        if not artifact.approved:
            return _no_baseline(on_no_baseline, "anchor_orphaned")
        diff_base_sha = resolved.branch_base_sha
        files, commits = resolved.files, ()
        rebased_diff = resolved.diff
        anchor_in_history = False
    else:
        if resolved is not None:
            prior_review_sha = resolved.sha
            anchor_in_history = resolved.in_history
            if prior_review_sha == head_sha:
                return _no_baseline(on_no_baseline, "anchor_is_head_unproven")
        diff_base_sha = prior_review_sha
        files, commits = diff_loader(diff_base_sha, head_sha)

    routing = routing_loader()
    if artifact.failed:
        latest_bot_activity = artifact.completed_at or latest_bot_activity or ""
    decision = ReviewDecisionRecord.from_decision(
        classify_local_convergence(
            prior_bot_inline_comments=prior_bot_inline_comments,
            prior_bot_pr_comments=prior_bot_pr_comments,
            latest_bot_verdict=_review_verdict(artifact.verdict),
            latest_bot_activity=latest_bot_activity,
            base_sha=prior_review_sha,
            head_sha=head_sha,
            files=files,
            commits_since_review=commits,
            compare_capped=compare_capped,
            routing=routing,
            anchor_in_history=anchor_in_history,
        )
    )
    decision.base_sha = diff_base_sha
    prior_context = _prior_review_context(artifact)
    _add_round_history(prior_context, artifact, rounds)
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
                f"local review loop continuing from failed local review at {prior_review_sha[:12]}; "
                f"running targeted specialists: {', '.join(selected)}"
            )
            decision.specialists = list(selected)

    return LocalReviewPlan(
        decision=decision,
        review_base_sha=diff_base_sha,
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


# Constraint: a longer list crowds the delta out of the prompt.
MAX_SETTLED_DECISIONS = 20


def _add_round_history(
    context: PriorReviewContext, artifact: LedgerEntry, rounds: Sequence[LedgerEntry]
) -> None:
    run_ids = [entry.run_id for entry in rounds]
    if artifact.run_id not in run_ids:
        return
    earlier = rounds[: run_ids.index(artifact.run_id)]
    for item in context.findings:
        item.raised_in_round = len(earlier) + 1
    context.settled = _settled_decisions(artifact, earlier)


def _settled_decisions(artifact: LedgerEntry, earlier: Sequence[LedgerEntry]) -> list[PriorFinding]:
    raised_later = {item.id for item in artifact.findings}
    settled: list[PriorFinding] = []
    for round_number, entry in reversed(list(enumerate(earlier, start=1))):
        for item in _prior_findings(entry):
            if item.id in raised_later or (item.disposition == "open" and not item.blocking):
                continue
            if item.disposition == "open":
                item.disposition = "requested"
            item.raised_in_round = round_number
            settled.append(item)
        raised_later.update(item.id for item in entry.findings)
    return settled[:MAX_SETTLED_DECISIONS]


def _no_baseline(reporter: NoBaselineReporter | None, reason: str) -> None:
    if reporter is not None:
        reporter(reason)
    return None


def _prior_findings(artifact: LedgerEntry) -> list[PriorFinding]:
    raised_by_id = {item.id: item for item in artifact.findings}
    declined = declined_prior_findings(
        item
        for item in artifact.declines
        if not _id_now_names_another_finding(item, raised_by_id.get(item.id))
    )
    answered = {item.id for item in declined}
    opened = [_prior_finding(item, "open") for item in artifact.findings]
    return [*(item for item in opened if item.id not in answered), *declined]


def _id_now_names_another_finding(
    decline: DeclinedFinding, raised_under_its_id: NormalizedFinding | None
) -> bool:
    declined = decline.finding
    return raised_under_its_id is not None and (
        raised_under_its_id.title != declined.title
        or raised_under_its_id.issue != declined.issue
        or raised_under_its_id.priority != declined.priority
    )


def declined_prior_findings(declines: Iterable[DeclinedFinding]) -> list[PriorFinding]:
    findings: list[PriorFinding] = []
    seen: set[str] = set()
    for item in declines:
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
