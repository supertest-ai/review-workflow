from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Literal, assert_never

from pydantic import BaseModel, ConfigDict

from review_workflow.contract import mark_finding_comment
from review_workflow.routing import CLARITY, specialist_of

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from review_workflow.classify import ReviewIntent
    from review_workflow.local_packet import PriorFinding

REFINEMENT_LINE_TOLERANCE = 3
DOCUMENT_SUFFIXES = (".md", ".mdx", ".rst")

SEVERITY_TO_PRIORITY = {
    "high": "P1",
    "medium": "P2",
    "low": "P3",
}

PRIORITY_TO_COLOR = {
    "P1": "orange",
    "P2": "yellow",
    "P3": "blue",
}


class ReportedFinding(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={"description": "One finding as a specialist reports it."},
    )

    file: str
    line: int
    severity: Literal["high", "medium", "low"]
    tier: Literal["violation", "opinion"] | None
    rule: str | None
    title: str
    issue: str


class ConvergenceFinding(ReportedFinding):
    model_config = ConfigDict(json_schema_extra=None)

    convergence: Literal["new", "unresolved-prior", "regression", "same-check-refinement"]
    prior_finding_id: str | None
    rebuttal: str | None


class NormalizedFinding(BaseModel):
    id: str
    file: str
    line: int
    severity: Literal["high", "medium", "low"]
    priority: str
    specialist: str
    tier: Literal["violation", "opinion"] | None
    rule: str | None
    title: str
    issue: str
    blocking: bool
    comment_body: str


class _SpecialistAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    cannot_review: str | None


class SpecialistAnswer(_SpecialistAnswer):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "A discovery specialist's whole answer. No findings and no refusal is a pass."
        }
    )

    findings: list[ReportedFinding]


class ConvergenceAnswer(_SpecialistAnswer):
    findings: list[ConvergenceFinding]


type ReviewAnswer = SpecialistAnswer | ConvergenceAnswer


def specialist_answer_model(review_intent: ReviewIntent) -> type[ReviewAnswer]:
    if review_intent == "implementation-convergence":
        return ConvergenceAnswer
    return SpecialistAnswer


def _badge(priority: str) -> str:
    color = PRIORITY_TO_COLOR.get(priority, "blue")
    return f"![{priority} Badge](https://img.shields.io/badge/{priority}-{color}?style=flat)"


def _comment_body(
    *,
    priority: str,
    title: str,
    issue: str,
    tier: str | None,
    rule: str | None,
    blocking: bool,
) -> str:
    label = f"Architectural opinion: {title}" if tier == "opinion" else title
    body = f"**<sub><sub>{_badge(priority)}</sub></sub>  {label}**\n\n{issue}"
    if rule:
        body += f"\n\nBreaks the repository rule: {rule}"
    return mark_finding_comment(body, blocking=blocking)


def is_unneeded_code(specialist: str, file: str) -> bool:
    return specialist == "economy" and not file.endswith(DOCUMENT_SUFFIXES)


def findings_from_answer(
    answer: ReviewAnswer,
    specialist: str,
    *,
    test_files: Collection[str] = (),
    prior_findings: Sequence[PriorFinding] = (),
    same_tree_declines: Sequence[PriorFinding] = (),
    carried_declines: Sequence[PriorFinding] = (),
    decline_blocking_anchors: Collection[tuple[str, int]] = (),
) -> list[NormalizedFinding]:
    specialist = specialist_of(specialist)
    findings: list[NormalizedFinding] = []
    per_file_counts: Counter[str] = Counter()
    for reported in answer.findings:
        severity = reported.severity
        tier = reported.tier
        rule = (reported.rule or "").strip() or None
        file = reported.file.strip()
        title = reported.title.strip()
        issue = reported.issue.strip()
        if specialist == CLARITY:
            per_file_counts[file] += 1
            ordinal = per_file_counts[file]
        else:
            ordinal = len(findings) + 1
        finding_id = f"{specialist}:{file}:{reported.line}:{ordinal}"
        blocks_at_any_severity = rule is not None or specialist == "economy"
        blocking = blocks_at_any_severity or (severity in {"high", "medium"} and tier != "opinion")
        same_anchor_blocker = False
        declinable = not blocks_at_any_severity or (
            isinstance(reported, ConvergenceFinding)
            and specialist in {CLARITY, "economy"}
            and not is_unneeded_code(specialist, file)
        )
        if isinstance(reported, ConvergenceFinding):
            supported_refinement = (
                reported.convergence == "same-check-refinement"
                and severity == "low"
                and any(
                    prior.id == reported.prior_finding_id
                    and prior.specialist == specialist
                    and prior.file == file
                    and abs(prior.line - reported.line) <= REFINEMENT_LINE_TOLERANCE
                    for prior in prior_findings
                )
            )
            same_anchor_blocker = any(
                prior.blocking
                and prior.disposition == "open"
                and prior.file == file
                and prior.line == reported.line
                and (not supported_refinement or prior.id != reported.prior_finding_id)
                for prior in prior_findings
            )
            match reported.convergence:
                case "unresolved-prior" | "regression":
                    blocking = True
                case "same-check-refinement" if supported_refinement:
                    blocking = same_anchor_blocker
                case "new" | "same-check-refinement":
                    if rule is not None and severity == "low" and file in test_files:
                        blocking = same_anchor_blocker
                case _:
                    assert_never(reported.convergence)

        if specialist == CLARITY and rule is None:
            blocking = False
        priority = SEVERITY_TO_PRIORITY[severity]
        if blocking and priority == "P3":
            priority = "P2"
        if (
            blocking
            and declinable
            and not same_anchor_blocker
            and (file, reported.line) not in decline_blocking_anchors
            and priority in {"P2", "P3"}
            and _has_unrebutted_decline(
                reported, finding_id, priority, specialist, same_tree_declines, carried_declines
            )
        ):
            blocking = False
        findings.append(
            NormalizedFinding(
                id=finding_id,
                file=file,
                line=reported.line,
                severity=severity,
                priority=priority,
                specialist=specialist,
                tier=tier,
                rule=rule,
                title=title,
                issue=issue,
                blocking=blocking,
                comment_body=_comment_body(
                    priority=priority,
                    title=title,
                    issue=issue,
                    tier=tier,
                    rule=rule,
                    blocking=blocking,
                ),
            )
        )
    return findings


def _has_unrebutted_decline(
    reported: ReportedFinding,
    finding_id: str,
    priority: str,
    specialist: str,
    same_tree_declines: Sequence[PriorFinding],
    carried_declines: Sequence[PriorFinding],
) -> bool:
    prior_id = None
    if isinstance(reported, ConvergenceFinding):
        if reported.convergence != "new" or (reported.rebuttal and reported.rebuttal.strip()):
            return False
        prior_id = reported.prior_finding_id

    def matches_anchor(item: PriorFinding, line_tolerance: int) -> bool:
        return (
            item.disposition == "declined"
            and item.priority in {"P2", "P3"}
            and bool((item.rationale or "").strip())
            and item.specialist == specialist
            and item.file == reported.file.strip()
            and abs(item.line - reported.line) <= line_tolerance
        )

    return any(
        item.id == finding_id
        and item.priority == priority
        and item.title == reported.title.strip()
        and item.issue == reported.issue.strip()
        and matches_anchor(item, 0)
        for item in same_tree_declines
    ) or any(
        item.id == prior_id
        and item.priority == priority
        and matches_anchor(item, REFINEMENT_LINE_TOLERANCE)
        for item in carried_declines
    )
