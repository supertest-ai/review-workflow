from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, assert_never

from pydantic import BaseModel, ValidationError

from review_workflow import extract_result, follow_up, run_artifact
from review_workflow.classify import (
    ReviewVerdict,  # noqa: TC001 — pydantic resolves field annotations at class creation
)
from review_workflow.local_packet import DEFAULT_PACKET_DIR, PacketManifest, ReviewDecisionRecord
from review_workflow.planning import declined_prior_findings
from review_workflow.routing import CLARITY, specialist_of
from review_workflow.run_artifact import DismissedFinding, ReviewRun, ValidationIssue


class ParsedSpecialistResult(BaseModel):
    """One specialist's result file, parsed."""

    specialist: str
    findings: list[extract_result.NormalizedFinding]
    result: str
    source_result_file: str
    status: Literal["unparseable", "cannot_review", "findings", "no_issues"]
    reason: str | None = None


@dataclass(frozen=True)
class RawDismissal:
    """A dismissal as typed on the command line, :code:`finding-id:rationale`."""

    raw: str


@dataclass(frozen=True)
class ResolvedDismissal:
    """A dismissal already split into the finding it names and why."""

    id: str
    rationale: str


Dismissal = RawDismissal | ResolvedDismissal


class _PacketIdentity(BaseModel):
    schema_version: int
    source: str
    packet_version: int | None
    packet_kind: str | None
    mode: str | None
    review_intent: str | None
    review_driver: str | None
    review_model: str | None = None
    review_effort: str | None = None
    review_origin: str | None
    reason: str | None
    repo: str | None
    pr_number: int | None
    target_id: str | None
    target_type: str | None
    branch: str | None
    base_sha: str | None
    branch_base_sha: str | None
    review_tree_sha: str | None
    head_sha: str | None
    output_dir: str | None


class _Outcome(BaseModel):
    status: Literal["complete", "incomplete", "no_review"]
    verdict: ReviewVerdict | None
    errors: list[ValidationIssue]
    warnings: list[ValidationIssue]
    # A packet with no reviewers to run records no results or findings at all.
    missing_results: list[str] = []
    malformed_results: list[str] = []
    findings: list[extract_result.NormalizedFinding] = []
    finding_count: int = 0
    blocking_count: int = 0
    specialists: list[str] = []
    specialist_results: dict[str, ParsedSpecialistResult] | None = None
    follow_up_result: follow_up.FollowUpAnswer | None = None
    follow_up_validation_errors: list[str] = []
    follow_up_unresolved: list[follow_up.DecidedThread] = []
    follow_up_needs_full_review: list[follow_up.DecidedThread] = []


class ValidationReport(_PacketIdentity, _Outcome):
    """The contents of local-validation.json: what a packet's results add up to."""

    dismissed_findings: list[DismissedFinding]
    dismissal_count: int
    valid: bool
    review_run: ReviewRun | None = None
    # Specialists this pass did not run, each with the reason.
    skipped_specialists: dict[str, str] = {}


def snapshot_declines(packet_dir: Path, *, ledger_root: Path) -> ValidationReport | None:
    """Capture decline evidence so a restored packet can reproduce the verdict."""
    manifest_path = packet_dir / "manifest.json"
    try:
        original = manifest_path.read_bytes()
        manifest = PacketManifest.model_validate_json(original)
    except (OSError, ValidationError):
        return None
    if manifest.kind != "specialist":
        return None
    decision = _convergence_decision(packet_dir, manifest)
    prior = decision.prior_review_context if decision else None
    prior_findings = prior.findings if prior else []
    same_tree = manifest.same_tree_declines
    snapshot_invalid = manifest.decline_snapshot_invalid
    target = manifest.target_id or manifest.pr_number
    if target is not None and manifest.review_tree_sha:
        reviewed_dir = run_artifact.reviewed_oid_dir(target, manifest.review_tree_sha, ledger_root)
        try:
            if (reviewed_dir / run_artifact.DISPOSITIONS_NAME).exists():
                same_tree = declined_prior_findings(run_artifact.load_dispositions(reviewed_dir))
                snapshot_invalid = False
        except (OSError, ValidationError, UnicodeError) as exc:
            manifest.same_tree_declines = []
            manifest.carried_declines = []
            manifest.decline_blocking_anchors = []
            manifest.decline_snapshot_invalid = True
            manifest_path.write_text(manifest.model_dump_json(indent=2, exclude_unset=True))
            return _invalid_report(
                packet_dir=packet_dir,
                code="dispositions.invalid",
                message=f"Could not read recorded declines: {exc}",
                path=reviewed_dir / run_artifact.DISPOSITIONS_NAME,
            )
    carried = manifest.carried_declines
    anchors = manifest.decline_blocking_anchors
    if decision is not None:
        carried = [item for item in prior_findings if item.disposition == "declined"]
        anchors = sorted(
            {
                (item.file, item.line)
                for item in prior_findings
                if item.blocking and item.disposition == "open"
            }
        )
    if (
        carried
        or same_tree
        or manifest.carried_declines
        or manifest.same_tree_declines
        or manifest.decline_snapshot_invalid
    ):
        manifest.carried_declines = carried
        manifest.same_tree_declines = same_tree
        manifest.decline_snapshot_invalid = snapshot_invalid
        manifest.decline_blocking_anchors = anchors
        snapshot = manifest.model_dump_json(indent=2, exclude_unset=True).encode()
        if snapshot != original:
            manifest_path.write_bytes(snapshot)
    return None


def validate_packet(
    packet_dir: Path = DEFAULT_PACKET_DIR,
    *,
    dismissals: tuple[Dismissal, ...] = (),
) -> ValidationReport:
    manifest_path = packet_dir / "manifest.json"
    if not manifest_path.exists():
        return _invalid_report(
            packet_dir=packet_dir,
            code="manifest.missing",
            message="Missing local review packet manifest.",
            path=manifest_path,
        )
    try:
        manifest = PacketManifest.model_validate_json(manifest_path.read_text())
    except ValidationError as exc:
        return _invalid_report(
            packet_dir=packet_dir,
            code="manifest.invalid",
            message=f"manifest.json does not match its schema: {_schema_errors(exc)}",
            path=manifest_path,
        )
    if manifest.decline_snapshot_invalid:
        return _invalid_report(
            packet_dir=packet_dir,
            code="dispositions.invalid",
            message="Fix the disposition ledger and finalize the packet again.",
            path=manifest_path,
        )
    match manifest.kind:
        case "specialist":
            outcome = _validate_specialist_packet(packet_dir, manifest)
        case "follow_up":
            outcome = _with_command_results(
                _validate_follow_up_packet(packet_dir, manifest), packet_dir, manifest
            )
        case "none":
            outcome = _with_command_results(
                _validate_none_packet(packet_dir, manifest), packet_dir, manifest
            )
        case _:
            assert_never(manifest.kind)
    outcome.findings = [*outcome.findings, *manifest.diff_rule_findings]
    outcome.finding_count = len(outcome.findings)
    report = ValidationReport(
        **_base_report(manifest).model_dump(exclude_unset=True),
        **outcome.model_dump(exclude_unset=True),
        dismissed_findings=[],
        dismissal_count=0,
        valid=False,
    )

    skipped = _skipped_specialists(packet_dir, manifest)
    if skipped:
        report.skipped_specialists = skipped
    report = _apply_dismissals(report, dismissals=dismissals, packet_dir=packet_dir)
    if evidence_incomplete(report):
        # Broken machinery is not a review outcome. A packet that lost its
        # reviewer output has nothing to say about the diff, so it says
        # nothing: callers branching on ``verdict`` must fall through to the
        # errors instead of hunting for findings that were never produced.
        report.verdict = None
    report.valid = report.verdict == "approve"
    return report


def evidence_incomplete(report: ValidationReport) -> bool:
    """True when the packet failed to produce trustworthy reviewer evidence."""

    return (
        report.status == "incomplete"
        or bool(report.missing_results)
        or bool(report.malformed_results)
        or bool(report.errors)
    )


@dataclass
class _Results:
    specialist_results: dict[str, ParsedSpecialistResult]
    missing: list[str]
    malformed: list[str]
    findings: list[extract_result.NormalizedFinding]
    errors: list[ValidationIssue]
    warnings: list[ValidationIssue]


def _read_results(
    packet_dir: Path,
    manifest: PacketManifest,
    decision: ReviewDecisionRecord | None,
    specialists: list[str],
) -> _Results:
    results_dir = _manifest_dir(packet_dir, manifest.results_dir)
    read = _Results({}, [], [], [], [], [])
    command_specialists = set(manifest.command_specialists)
    for specialist in specialists:
        result_path = results_dir / f"{specialist}.json"
        is_command = specialist in command_specialists
        # A clarity result is best-effort: its absence or refusal is reported
        # but leaves the packet complete.
        advisory = not is_command and specialist_of(specialist) == CLARITY
        issues = read.warnings if advisory else read.errors
        if not result_path.exists():
            if not advisory:
                read.missing.append(str(result_path))
            issues.append(
                _error(
                    "specialist.result.missing",
                    f"Missing specialist result for `{specialist}`."
                    + _reviewer_log_suffix(packet_dir, specialist),
                    result_path,
                )
            )
            continue
        result = _parse_specialist_result(
            result_path, specialist, manifest, decision, is_command=is_command
        )
        read.specialist_results[specialist] = result
        match result.status:
            case "cannot_review":
                if not advisory:
                    read.malformed.append(str(result_path))
                issues.append(
                    _error(
                        "specialist.result.cannot_review",
                        f"`{specialist}` could not carry out its review instructions: "
                        f"{result.reason}",
                        result_path,
                    )
                )
            case "unparseable":
                if not advisory:
                    read.malformed.append(str(result_path))
                issues.append(
                    _error(
                        "specialist.result.unparseable",
                        f"Specialist result for `{specialist}` does not match its schema: "
                        f"{result.reason}",
                        result_path,
                    )
                )
            case "findings" | "no_issues":
                pass
            case _:
                assert_never(result.status)
        read.findings.extend(result.findings)
    return read


def _validate_specialist_packet(packet_dir: Path, manifest: PacketManifest) -> _Outcome:
    results_dir = _manifest_dir(packet_dir, manifest.results_dir)
    specialists = _specialists_from_manifest(manifest)
    decision = _convergence_decision(packet_dir, manifest)
    read = _read_results(packet_dir, manifest, decision, specialists)
    missing, malformed, findings, errors = read.missing, read.malformed, read.findings, read.errors
    specialist_results = read.specialist_results

    if not specialists:
        errors.append(
            _error(
                "specialist.prompts.empty",
                "Specialist packets must include at least one expected reviewer.",
                packet_dir / "manifest.json",
            )
        )

    prior = decision.prior_review_context if decision is not None else None
    for owner in prior.blocking_finding_owners() if prior is not None else ():
        owner_result = specialist_results.get(owner)
        if owner_result is not None and owner_result.status in {"findings", "no_issues"}:
            continue
        if owner not in specialists:
            result_path = results_dir / f"{owner}.json"
            missing.append(str(result_path))
            errors.append(
                _error(
                    "specialist.owner.missing",
                    f"Prior blocking-finding owner `{owner}` has no valid result in this "
                    "convergence packet.",
                    result_path,
                )
            )

    blocking_count = sum(1 for finding in findings if finding.blocking)
    verdict = "changes-requested" if blocking_count else "approve"
    status = "incomplete" if missing or malformed or not specialists else "complete"
    return _Outcome(
        status=status,
        verdict=verdict,
        errors=errors,
        warnings=read.warnings,
        specialists=specialists,
        specialist_results=specialist_results,
        missing_results=missing,
        malformed_results=malformed,
        findings=findings,
        finding_count=len(findings),
        blocking_count=blocking_count,
    )


def _with_command_results(
    outcome: _Outcome, packet_dir: Path, manifest: PacketManifest
) -> _Outcome:
    """Fold a follow-up or no-review packet's command specialist results into its outcome."""

    if not manifest.command_specialists:
        return outcome
    read = _read_results(
        packet_dir,
        manifest,
        _convergence_decision(packet_dir, manifest),
        manifest.command_specialists,
    )
    missing = [*outcome.missing_results, *read.missing]
    malformed = [*outcome.malformed_results, *read.malformed]
    blocking_count = sum(1 for finding in read.findings if finding.blocking)
    return outcome.model_copy(
        update={
            "status": "incomplete" if missing or malformed else "complete",
            "verdict": "changes-requested" if blocking_count else outcome.verdict,
            "errors": [*outcome.errors, *read.errors],
            "warnings": [*outcome.warnings, *read.warnings],
            "specialists": list(manifest.command_specialists),
            "specialist_results": read.specialist_results,
            "missing_results": missing,
            "malformed_results": malformed,
            "findings": read.findings,
            "finding_count": len(read.findings),
            "blocking_count": blocking_count,
        }
    )


def _validate_none_packet(packet_dir: Path, manifest: PacketManifest) -> _Outcome:
    decision = _convergence_decision(packet_dir, manifest)
    prior = decision.prior_review_context if decision is not None else None
    owners = prior.blocking_finding_owners() if prior is not None else ()
    if not owners:
        return _Outcome(status="no_review", verdict="approve", errors=[], warnings=[])
    results_dir = _manifest_dir(packet_dir, manifest.results_dir)
    missing = [str(results_dir / f"{owner}.json") for owner in owners]
    errors = [
        _error(
            "specialist.owner.missing",
            f"Prior blocking-finding owner `{owner}` has no valid result in this "
            "convergence packet.",
            results_dir / f"{owner}.json",
        )
        for owner in owners
    ]
    return _Outcome(
        status="incomplete",
        verdict=None,
        errors=errors,
        warnings=[],
        missing_results=missing,
    )


def _validate_follow_up_packet(packet_dir: Path, manifest: PacketManifest) -> _Outcome:
    result_path = _manifest_dir(packet_dir, manifest.results_dir) / "follow-up.json"
    context_path = packet_dir / "follow-up-context.json"
    missing: list[str] = []
    malformed: list[str] = []
    errors: list[ValidationIssue] = []
    follow_up_result: follow_up.FollowUpAnswer | None = None
    follow_up_context: follow_up.FollowUpContext | None = None

    if not result_path.exists():
        missing.append(str(result_path))
        errors.append(
            _error("follow_up.result.missing", "Missing follow-up result file.", result_path)
        )
    else:
        try:
            follow_up_result = follow_up.FollowUpAnswer.model_validate_json(result_path.read_text())
        except ValidationError as exc:
            malformed.append(str(result_path))
            errors.append(
                _error(
                    "follow_up.result.invalid",
                    f"follow-up.json does not match its schema: {_schema_errors(exc)}",
                    result_path,
                )
            )

    if not context_path.exists():
        missing.append(str(context_path))
        errors.append(
            _error(
                "follow_up.context.missing",
                "Missing follow-up context file.",
                context_path,
            )
        )
    else:
        try:
            follow_up_context = follow_up.FollowUpContext.model_validate_json(
                context_path.read_text()
            )
        except ValidationError as exc:
            malformed.append(str(context_path))
            errors.append(
                _error(
                    "follow_up.context.invalid",
                    f"follow-up-context.json does not match its schema: {_schema_errors(exc)}",
                    context_path,
                )
            )

    validation_errors: list[str] = []
    unresolved: list[follow_up.DecidedThread] = []
    needs_full_review: list[follow_up.DecidedThread] = []
    if follow_up_result is not None and follow_up_context is not None:
        decision_validation = follow_up.validate_follow_up_result_decisions(
            follow_up_context,
            follow_up_result,
        )
        validation_errors = decision_validation.validation_errors
        unresolved = decision_validation.unresolved_items
        needs_full_review = decision_validation.needs_full_review_items
    errors.extend(
        _error("follow_up.decision.invalid", message, result_path) for message in validation_errors
    )
    verdict = _follow_up_verdict(
        follow_up_result,
        unresolved=unresolved,
        needs_full_review=needs_full_review,
        validation_errors=validation_errors,
    )
    status = "incomplete" if missing or malformed else "complete"
    return _Outcome(
        status=status,
        verdict=verdict,
        errors=errors,
        warnings=[],
        follow_up_result=follow_up_result,
        follow_up_validation_errors=validation_errors,
        follow_up_unresolved=unresolved,
        follow_up_needs_full_review=needs_full_review,
        missing_results=missing,
        malformed_results=malformed,
        findings=[],
        finding_count=0,
        blocking_count=0,
    )


def _apply_dismissals(
    report: ValidationReport,
    *,
    dismissals: tuple[Dismissal, ...],
    packet_dir: Path,
) -> ValidationReport:
    if not dismissals:
        return report

    findings = report.findings
    by_id = {finding.id: finding for finding in findings}
    dismissed_ids: set[str] = set()
    dismissed_findings: list[DismissedFinding] = []
    errors = report.errors

    for dismissal in dismissals:
        resolved = _resolve_dismissal(dismissal, finding_ids=tuple(by_id))
        if resolved is None:
            raw = dismissal.raw if isinstance(dismissal, RawDismissal) else dismissal.id
            errors.append(
                _error(
                    "dismissal.finding_id.unknown",
                    f"Dismissed finding id `{raw}` was not found in this packet.",
                    packet_dir / "manifest.json",
                )
            )
            continue
        finding_id, rationale = resolved
        if not rationale:
            errors.append(
                _error(
                    "dismissal.rationale.empty",
                    f"Dismissed finding id `{finding_id}` must include a non-empty rationale.",
                    packet_dir / "manifest.json",
                )
            )
            continue
        finding = by_id.get(finding_id)
        if finding is None:
            errors.append(
                _error(
                    "dismissal.finding_id.unknown",
                    f"Dismissed finding id `{finding_id}` was not found in this packet.",
                    packet_dir / "manifest.json",
                )
            )
            continue
        if finding_id in dismissed_ids:
            errors.append(
                _error(
                    "dismissal.finding_id.duplicate",
                    f"Dismissed finding id `{finding_id}` was provided more than once.",
                    packet_dir / "manifest.json",
                )
            )
            continue
        dismissed_ids.add(finding_id)
        dismissed_findings.append(
            DismissedFinding(id=finding_id, rationale=rationale, finding=finding)
        )

    if dismissed_ids:
        active_findings = [finding for finding in findings if finding.id not in dismissed_ids]
        report.findings = active_findings
        report.finding_count = len(active_findings)
        report.blocking_count = sum(1 for finding in active_findings if finding.blocking)
        _remove_dismissed_from_specialist_results(report, dismissed_ids=dismissed_ids)

    report.dismissed_findings = dismissed_findings
    report.dismissal_count = len(dismissed_findings)
    # Dismissing every blocking finding turns a changes-requested packet back
    # into an approval. Broken-evidence packets are not re-decided here — the
    # caller drops their verdict outright. A follow-up's findings come only
    # from command specialists, and its threads still decide its verdict.
    if (
        report.status == "complete"
        and not report.blocking_count
        and not report.missing_results
        and not report.malformed_results
    ):
        report.verdict = (
            _follow_up_verdict(
                report.follow_up_result,
                unresolved=report.follow_up_unresolved,
                needs_full_review=report.follow_up_needs_full_review,
                validation_errors=report.follow_up_validation_errors,
            )
            if report.packet_kind == "follow_up"
            else "approve"
        )
    return report


def _resolve_dismissal(
    dismissal: Dismissal,
    *,
    finding_ids: tuple[str, ...],
) -> tuple[str, str] | None:
    if isinstance(dismissal, ResolvedDismissal):
        finding_id = dismissal.id.strip()
        if not finding_id:
            return None
        return finding_id, dismissal.rationale.strip()
    raw = dismissal.raw
    finding_id = _longest_matching_finding_id(raw, finding_ids=finding_ids)
    if finding_id is None:
        return None
    if raw == finding_id:
        return finding_id, ""
    return finding_id, raw[len(finding_id) + 1 :].strip()


def _longest_matching_finding_id(
    raw: str,
    *,
    finding_ids: tuple[str, ...],
) -> str | None:
    match: str | None = None
    for finding_id in finding_ids:
        if raw != finding_id and not raw.startswith(f"{finding_id}:"):
            continue
        if match is None or len(finding_id) > len(match):
            match = finding_id
    return match


def _remove_dismissed_from_specialist_results(
    report: ValidationReport,
    *,
    dismissed_ids: set[str],
) -> None:
    for data in (report.specialist_results or {}).values():
        data.findings = [finding for finding in data.findings if finding.id not in dismissed_ids]


def _follow_up_verdict(
    result: follow_up.FollowUpAnswer | None,
    *,
    unresolved: list[follow_up.DecidedThread],
    needs_full_review: list[follow_up.DecidedThread],
    validation_errors: list[str],
) -> ReviewVerdict:
    if validation_errors or unresolved or needs_full_review or result is None:
        return "changes-requested"
    return result.verdict


def _skipped_specialists(packet_dir: Path, manifest: PacketManifest) -> dict[str, str]:
    skipped = dict(manifest.skipped_specialists)
    try:
        decision = (packet_dir / "review-decision.json").read_text()
    except FileNotFoundError:
        return skipped
    triage = ReviewDecisionRecord.model_validate_json(decision).triage
    if triage is not None:
        skipped.update(
            (name, f"triage: {triage.reasons.get(name) or 'not engaged'}")
            for name in triage.skipped
        )
    return skipped


def _convergence_decision(
    packet_dir: Path, manifest: PacketManifest
) -> ReviewDecisionRecord | None:
    if manifest.review_intent != "implementation-convergence":
        return None
    try:
        decision = (packet_dir / "review-decision.json").read_text()
    except FileNotFoundError:
        return None
    return ReviewDecisionRecord.model_validate_json(decision)


def _parse_specialist_result(
    path: Path,
    specialist: str,
    manifest: PacketManifest,
    decision: ReviewDecisionRecord | None,
    *,
    is_command: bool = False,
) -> ParsedSpecialistResult:
    result = path.read_text()

    def parsed(
        status: Literal["unparseable", "cannot_review", "findings", "no_issues"],
        *,
        reason: str | None = None,
        findings: list[extract_result.NormalizedFinding] | None = None,
    ) -> ParsedSpecialistResult:
        parsed = ParsedSpecialistResult(
            specialist=specialist,
            findings=findings or [],
            result=result,
            source_result_file=str(path),
            status=status,
        )
        if reason is not None:
            parsed.reason = reason
        return parsed

    answer_model = (
        extract_result.SpecialistAnswer
        if is_command
        else extract_result.specialist_answer_model(manifest.review_intent)
    )
    try:
        answer = answer_model.model_validate_json(result)
    except ValidationError as exc:
        return parsed("unparseable", reason=_schema_errors(exc))
    # A refusal wins over findings: an unverified pass is worse than no verdict.
    if answer.cannot_review is not None:
        return parsed("cannot_review", reason=answer.cannot_review)
    prior = decision.prior_review_context if decision is not None else None
    findings = extract_result.findings_from_answer(
        answer,
        specialist,
        test_files={file.filename for file in decision.files if file.is_test} if decision else (),
        prior_findings=prior.findings if prior else (),
        same_tree_declines=manifest.same_tree_declines,
        carried_declines=manifest.carried_declines,
        decline_blocking_anchors=manifest.decline_blocking_anchors,
    )
    return parsed("findings" if findings else "no_issues", findings=findings)


def _schema_errors(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in error['loc']) or '<root>'}: {error['msg']}"
        for error in exc.errors()
    )


def _base_report(manifest: PacketManifest) -> _PacketIdentity:
    identity = _PacketIdentity(
        schema_version=2,
        source="local",
        packet_version=manifest.packet_version,
        packet_kind=manifest.kind,
        mode=manifest.mode,
        review_intent=manifest.review_intent,
        review_driver=manifest.review_driver,
        review_origin=manifest.review_origin,
        reason=manifest.reason,
        repo=manifest.repo,
        pr_number=manifest.pr_number,
        target_id=manifest.target_id,
        target_type=manifest.target_type,
        branch=manifest.branch,
        base_sha=manifest.base_sha,
        branch_base_sha=manifest.branch_base_sha,
        review_tree_sha=manifest.review_tree_sha,
        head_sha=manifest.head_sha,
        output_dir=manifest.output_dir,
    )
    if manifest.review_model is not None:
        identity.review_model = manifest.review_model
    if manifest.review_effort is not None:
        identity.review_effort = manifest.review_effort
    return identity


def _invalid_report(
    *,
    packet_dir: Path,
    code: str,
    message: str,
    path: Path,
) -> ValidationReport:
    # No manifest could be read, so every identity field is unknown.
    return ValidationReport(
        schema_version=2,
        source="local",
        packet_version=None,
        packet_kind=None,
        mode=None,
        review_intent=None,
        review_driver=None,
        review_origin=None,
        reason=None,
        repo=None,
        pr_number=None,
        target_id=None,
        target_type=None,
        branch=None,
        base_sha=None,
        branch_base_sha=None,
        review_tree_sha=None,
        head_sha=None,
        output_dir=str(packet_dir),
        status="incomplete",
        verdict=None,
        valid=False,
        errors=[_error(code, message, path)],
        warnings=[],
        missing_results=[str(path)] if code == "manifest.missing" else [],
        malformed_results=[] if code == "manifest.missing" else [str(path)],
        findings=[],
        finding_count=0,
        blocking_count=0,
        dismissed_findings=[],
        dismissal_count=0,
    )


def _specialists_from_manifest(manifest: PacketManifest) -> list[str]:
    specialists = []
    for raw_path in manifest.prompt_paths:
        path = Path(raw_path)
        if path.stem:
            specialists.append(path.stem)
    for name in manifest.command_specialists:
        if name and name not in specialists:
            specialists.append(name)
    return specialists


# Log paths that record each reviewer's refusal diagnostics, most specific
# first. Codex writes its closing message via ``--output-last-message`` and its
# launch failures to stderr. A reviewer that never started leaves only stderr.
# Claude writes its diagnostics to stderr because its stdout is the result
# file. Antigravity writes non-structured responses to last-message.md and
# launch errors to stderr. Command specialists write launch and runtime errors
# to command-logs. The dispatcher clears these logs per run so no diagnostic
# quotes an earlier pass.
_REVIEWER_LOG_FILES = (
    "codex-logs/{specialist}.last-message.md",
    "codex-logs/{specialist}.stderr.log",
    "claude-logs/{specialist}.stderr.log",
    "antigravity-logs/{specialist}.last-message.md",
    "antigravity-logs/{specialist}.stderr.log",
    "command-logs/{specialist}.stderr.log",
)
_REVIEWER_LOG_EXCERPT_CHARS = 500
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def reviewer_log_excerpt(path: Path) -> str:
    """One-line excerpt of the end of a reviewer log, or empty when there is nothing to read."""

    if not path.exists():
        return ""
    # The cause is at the end: Codex opens stderr with its banner and the echoed prompt.
    text = " ".join(_ANSI_ESCAPE.sub("", path.read_text()).split())
    return text[-_REVIEWER_LOG_EXCERPT_CHARS:].strip()


def _reviewer_log_suffix(packet_dir: Path, specialist: str) -> str:
    """Quote the reviewer's own account of why it produced nothing.

    A missing result is almost always tooling, not silence — the driver
    usually says so (a missing binary, a sandbox denial). Carrying that text
    into the error is the difference between "rerun it" and "read nine log
    files to find out what broke".
    """

    for template in _REVIEWER_LOG_FILES:
        excerpt = reviewer_log_excerpt(packet_dir / template.format(specialist=specialist))
        if excerpt:
            return f" Reviewer reported: {excerpt}"
    return ""


def _error(code: str, message: str, path: Path) -> ValidationIssue:
    return ValidationIssue(code=code, message=message, path=str(path))


def _manifest_dir(packet_dir: Path, value: str) -> Path:
    """Resolve a manifest directory entry, which :mod:`~review_workflow.local_packet` writes relative.

    Named for the directory it returns, not :code:`manifest_path`: this module and
    :mod:`~review_workflow.cli` both bind that name locally to the manifest
    FILE, and inside :func:`validate_packet` the local would shadow this.
    """

    path = Path(value)
    return path if path.is_absolute() else packet_dir / path
