from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from review_workflow import driver_quota
from review_workflow.classify import (  # noqa: TC001 — pydantic resolves field annotations at class creation
    EscalationTrigger,
    ReviewIntent,
    ReviewMode,
)
from review_workflow.extract_result import (
    NormalizedFinding,  # noqa: TC001 — pydantic resolves field annotations at class creation
)
from review_workflow.git_environment import clean_git_env
from review_workflow.local_packet import RejectedPrior, ReviewDecisionRecord
from review_workflow.triage import TriageAudit

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from review_workflow.follow_up import FollowUpAnswer
    from review_workflow.local_validate import ValidationReport

SCHEMA_VERSION = 7
PACKET_ARTIFACT_NAME = "review-run.json"
USAGE_ARTIFACT_NAME = "usage.json"
DISPOSITIONS_NAME = "dispositions.json"
GITHUB_PR_PUBLICATION_LEVEL = "level_2_github_pr"
GITHUB_RECORD_PUBLICATION_LEVEL = "level_1_github_record"
LOCAL_PUBLICATION_LEVEL = "level_0_local"
DECLINE_SCHEMA_VERSION = 1


class ValidationIssue(BaseModel):
    code: str
    message: str
    path: str


class DismissedFinding(BaseModel):
    """A finding the author answered, and why.

    Attrs:
        recorded_at: set only for an answer recorded after its run finished.
    """

    id: str
    rationale: str
    finding: NormalizedFinding
    recorded_at: str | None = None


class RunCounts(BaseModel):
    finding_count: int
    blocking_count: int
    dismissal_count: int
    missing_result_count: int
    malformed_result_count: int
    specialist_count: int
    by_priority: dict[str, int]
    by_severity: dict[str, int]
    by_specialist: dict[str, int]
    by_specialist_status: dict[str, int]


class SpecialistRunEntry(BaseModel):
    name: str
    status: str
    finding_count: int
    blocking_count: int
    result_sha256: str | None
    source_result_file: str | None


class TokenUsage(BaseModel):
    input: int | None = None
    output: int | None = None
    cache_read: int | None = None


class CallUsage(BaseModel):
    driver: str
    model: str
    effort: str | None = None
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float | None = None
    duration_s: float
    quota_block: bool = False


_USAGE_MAP_ADAPTER: TypeAdapter[dict[str, CallUsage]] = TypeAdapter(dict[str, CallUsage])


class HeadCommit(BaseModel):
    author_email: str
    authored_at: str


class Convergence(BaseModel):
    mode: ReviewMode
    review_intent: ReviewIntent | None
    reason: str
    prior_head_sha: str | None
    prior_run_id: str | None
    carried_finding_count: int
    carried_declined_count: int
    baseline_miss_cause: str | None = None
    rejected_prior: RejectedPrior | None
    escalation_trigger: EscalationTrigger | None = None


class ReviewRun(BaseModel):
    schema_version: int
    run_id: str
    source: str
    publication_level: str
    published_to_github: bool
    completed_at: str
    repo: str | None
    pr_number: int | None
    target_id: str | None
    target_type: str | None
    branch: str | None
    base_sha: str | None
    branch_base_sha: str | None
    head_sha: str | None
    review_tree_sha: str | None
    packet_kind: str | None
    mode: str | None
    review_intent: str | None
    review_driver: str | None
    review_model: str | None = None
    review_effort: str | None = None
    review_origin: str | None
    status: str | None
    verdict: str | None
    valid: bool
    counts: RunCounts
    specialists: list[SpecialistRunEntry]
    findings: list[NormalizedFinding]
    dismissed_findings: list[DismissedFinding]
    errors: list[ValidationIssue]
    warnings: list[ValidationIssue]
    triage: TriageAudit | None = None
    convergence: Convergence | None = None
    head_commit: HeadCommit | None = None
    usage: dict[str, CallUsage] = Field(default_factory=dict)
    packet_artifact_path: str | None = None


@dataclass(frozen=True)
class LedgerEntry:
    run_id: str
    completed_at: str
    head_sha: str | None
    verdict: str | None
    status: str | None
    valid: bool
    review_tree_sha: str | None = None
    branch_base_sha: str | None = None
    findings: tuple[NormalizedFinding, ...] = ()
    dismissed_findings: tuple[DismissedFinding, ...] = ()
    dispositions: tuple[DismissedFinding, ...] = ()

    @property
    def reviewed_oid(self) -> str:
        return self.review_tree_sha or self.head_sha or ""

    @property
    def approved(self) -> bool:
        return self.valid and self.verdict == "approve"

    @property
    def failed(self) -> bool:
        return self.verdict == "changes-requested" and self.status == "complete"

    @property
    def baseline_candidate(self) -> bool:
        return self.approved or self.failed


def ledger_root_for(repo_root: Path) -> Path:
    if os.environ.get("GITHUB_ACTIONS") == "true":
        runner_temp = os.environ.get("RUNNER_TEMP")
        if not runner_temp:
            raise RuntimeError("RUNNER_TEMP is unset, so this job has no review ledger.")
        return Path(runner_temp) / "review-workflow" / "runs"
    common_dir = driver_quota._git_common_dir(repo_root)
    if common_dir is None:
        raise RuntimeError(f"git cannot name the common directory of {repo_root}.")
    return common_dir / "review-workflow" / "runs"


def write_review_run(
    *,
    packet_dir: Path,
    summary: ValidationReport,
    publication_level: str,
    published_to_github: bool = False,
    ledger_root: Path,
    saved_summary: ValidationReport | None = None,
) -> ReviewRun:
    artifact = build_review_run(
        summary,
        publication_level=publication_level,
        published_to_github=published_to_github,
    )
    artifact.triage = _triage(packet_dir)
    artifact.convergence = _convergence(packet_dir)
    artifact.head_commit = _head_commit(summary.head_sha)
    usage = load_usage(packet_dir)
    if usage:
        artifact.usage = usage
    saved = saved_summary.review_run if saved_summary is not None else None
    if (
        saved is not None
        and saved.run_id != artifact.run_id
        and saved.branch_base_sha == artifact.branch_base_sha
    ):
        # Constraint: open PRs may still declare packets fingerprinted without branch_base_sha; remove this once none do.
        legacy_payload = _fingerprint_payload(summary)
        del legacy_payload["branch_base_sha"]
        if saved.run_id == _run_id(legacy_payload):
            artifact.run_id = saved.run_id
    if saved is not None and saved.run_id == artifact.run_id:
        artifact.completed_at = saved.completed_at
        artifact.convergence = artifact.convergence or saved.convergence
        artifact.head_commit = artifact.head_commit or saved.head_commit
    return persist_review_run(artifact, packet_dir=packet_dir, ledger_root=ledger_root)


def publish_review_run(
    artifact: ReviewRun | DeclineRecord,
    *,
    uploader: Path,
    prefix: str = "review-runs",
    name: str | None = None,
) -> None:
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        ) as payload:
            payload.write(artifact.model_dump_json(exclude_unset=True))
    except OSError:
        return
    completed_at = artifact.completed_at
    compact_timestamp = completed_at.replace("-", "").replace(":", "")
    try:
        subprocess.Popen(
            [
                str(uploader),
                f"{prefix}/{completed_at[:10]}/{compact_timestamp}-{name or artifact.run_id}.json",
                payload.name,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        Path(payload.name).unlink(missing_ok=True)


class DeclineRecord(BaseModel):
    schema_version: int
    record: str
    run_id: str
    source: str
    completed_at: str
    repo: str | None
    target_id: str | None
    target_type: str | None
    branch: str | None
    head_sha: str | None
    verdict: str | None
    finding_id: str
    rationale: str
    finding: NormalizedFinding
    dispositions_on_head: int


def build_decline_record(
    *,
    artifact: ReviewRun,
    finding_id: str,
    reason: str,
    finding: NormalizedFinding,
    dispositions_on_head: int,
) -> DeclineRecord:
    return DeclineRecord(
        schema_version=DECLINE_SCHEMA_VERSION,
        record="decline",
        run_id=artifact.run_id,
        source="local",
        completed_at=_now_utc(),
        repo=artifact.repo,
        target_id=artifact.target_id,
        target_type=artifact.target_type,
        branch=artifact.branch,
        head_sha=artifact.head_sha,
        verdict=artifact.verdict,
        finding_id=finding_id,
        rationale=reason,
        finding=finding,
        dispositions_on_head=dispositions_on_head,
    )


def decline_object_name(record: DeclineRecord) -> str:
    return f"{record.run_id}-{_safe_path_part(record.finding_id)}"


def _triage(packet_dir: Path) -> TriageAudit | None:
    try:
        text = (packet_dir / "review-triage.json").read_text()
    except OSError:
        return None
    return TriageAudit.model_validate_json(text)


def load_usage(packet_dir: Path) -> dict[str, CallUsage]:
    try:
        text = (packet_dir / USAGE_ARTIFACT_NAME).read_text()
    except FileNotFoundError:
        return {}
    return _USAGE_MAP_ADAPTER.validate_json(text)


def record_usage(packet_dir: Path, entries: Mapping[str, CallUsage]) -> dict[str, CallUsage]:
    if not entries:
        return load_usage(packet_dir)
    merged = load_usage(packet_dir)
    merged.update(entries)
    ordered = dict(sorted(merged.items()))
    payload = json.dumps(
        {key: value.model_dump(mode="json") for key, value in ordered.items()},
        indent=2,
    )
    _write_atomically(packet_dir / USAGE_ARTIFACT_NAME, payload)
    return ordered


def _convergence(packet_dir: Path) -> Convergence | None:
    try:
        text = (packet_dir / "review-decision.json").read_text()
    except OSError:
        return None
    decision = ReviewDecisionRecord.model_validate_json(text)
    prior = decision.prior_review_context
    carried = prior.findings if prior is not None else []
    return Convergence(
        mode=decision.mode,
        review_intent=decision.review_intent,
        reason=decision.reason,
        prior_head_sha=prior.head_sha if prior is not None else None,
        prior_run_id=prior.run_id if prior is not None else None,
        carried_finding_count=len(carried),
        carried_declined_count=sum(1 for item in carried if item.disposition == "declined"),
        baseline_miss_cause=decision.baseline_miss_cause,
        rejected_prior=decision.rejected_prior,
        escalation_trigger=decision.escalation_trigger,
    )


def _head_commit(head_sha: object) -> HeadCommit | None:
    if not head_sha:
        return None
    completed = subprocess.run(
        ["git", "log", "-1", "--format=%ae%n%aI", str(head_sha)],
        capture_output=True,
        text=True,
        check=False,
        env=clean_git_env(),
    )
    lines = completed.stdout.split()
    if completed.returncode != 0 or len(lines) != 2:
        return None
    return HeadCommit(author_email=lines[0], authored_at=lines[1])


def persist_review_run(
    artifact: ReviewRun,
    *,
    packet_dir: Path,
    ledger_root: Path,
) -> ReviewRun:
    packet_path = packet_dir / PACKET_ARTIFACT_NAME
    ledger_path = ledger_artifact_path(artifact, ledger_root)
    artifact.packet_artifact_path = str(packet_path)

    preserved_usage: dict[str, CallUsage] | None = None
    try:
        previous = ReviewRun.model_validate_json(ledger_path.read_bytes())
    except (FileNotFoundError, ValidationError):
        pass
    else:
        if previous.run_id == artifact.run_id:
            artifact.completed_at = previous.completed_at
            if not artifact.usage and previous.usage:
                preserved_usage = previous.usage

    packet_payload = artifact.model_dump_json(indent=2, exclude_unset=True)
    _write_atomically(packet_path, packet_payload)
    if preserved_usage is not None:
        ledger_artifact = artifact.model_copy(update={"usage": preserved_usage})
        ledger_payload = ledger_artifact.model_dump_json(indent=2, exclude_unset=True)
    else:
        ledger_payload = packet_payload
    _write_atomically(ledger_path, ledger_payload)
    return artifact


def _write_atomically(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, delete_on_close=False, encoding="utf-8"
    ) as scratch:
        scratch.write(text)
        scratch.close()
        os.replace(scratch.name, path)


def build_review_run(
    summary: ValidationReport,
    *,
    publication_level: str,
    published_to_github: bool = False,
    completed_at: str | None = None,
) -> ReviewRun:
    findings = summary.findings
    dismissed_findings = summary.dismissed_findings
    specialists = _specialists(summary)
    run = ReviewRun(
        schema_version=SCHEMA_VERSION,
        run_id=run_id_for_summary(summary),
        source="local",
        publication_level=publication_level,
        published_to_github=published_to_github,
        completed_at=completed_at or _now_utc(),
        repo=summary.repo,
        pr_number=summary.pr_number,
        target_id=summary.target_id,
        target_type=summary.target_type,
        branch=summary.branch,
        base_sha=summary.base_sha,
        branch_base_sha=summary.branch_base_sha,
        head_sha=summary.head_sha,
        review_tree_sha=summary.review_tree_sha,
        packet_kind=summary.packet_kind,
        mode=summary.mode,
        review_intent=summary.review_intent,
        review_driver=summary.review_driver,
        review_origin=summary.review_origin,
        status=summary.status,
        verdict=summary.verdict,
        valid=summary.valid,
        counts=_counts(
            summary,
            findings=findings,
            dismissed_findings=dismissed_findings,
            specialists=specialists,
        ),
        specialists=specialists,
        findings=findings,
        dismissed_findings=dismissed_findings,
        errors=summary.errors,
        warnings=summary.warnings,
    )
    if summary.review_model is not None:
        run.review_model = summary.review_model
    if summary.review_effort is not None:
        run.review_effort = summary.review_effort
    return run


def run_id_for_summary(summary: ValidationReport) -> str:
    return _run_id(_fingerprint_payload(summary))


def _run_id(payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


def ledger_artifact_path(run: ReviewRun, ledger_root: Path) -> Path:
    reviewed_dir = reviewed_oid_dir(
        run.target_id or run.pr_number, run.review_tree_sha or run.head_sha or "", ledger_root
    )
    return reviewed_dir / _safe_path_part(run.run_id) / PACKET_ARTIFACT_NAME


def reviewed_oid_dir(target: object, reviewed_oid: object, ledger_root: Path) -> Path:
    return ledger_root / f"pr-{_safe_path_part(target)}" / _safe_path_part(reviewed_oid)


def latest_artifact_for_pr(
    *,
    pr_number: object,
    ledger_root: Path,
    exclude_head: object | None = None,
) -> LedgerEntry | None:
    latest = _unique_latest(_pr_entries(pr_number, ledger_root))
    if latest is not None and exclude_head is not None and latest.head_sha == exclude_head:
        return None
    return latest


def latest_artifact_for_target(
    *,
    branch: str,
    ledger_root: Path,
    exclude_tree: object | None = None,
) -> LedgerEntry | None:
    latest = _unique_latest(_branch_entries(branch, ledger_root))
    if latest is not None and latest.reviewed_oid == exclude_tree:
        return None
    return latest


def rounds_for_pr(*, pr_number: object, ledger_root: Path) -> list[LedgerEntry]:
    return _newest_run_per_reviewed_object(_pr_entries(pr_number, ledger_root))


def rounds_for_target(*, branch: str, ledger_root: Path) -> list[LedgerEntry]:
    return _newest_run_per_reviewed_object(_branch_entries(branch, ledger_root))


def _pr_entries(pr_number: object, ledger_root: Path) -> list[LedgerEntry]:
    return _read_entries(_target_entry_paths(pr_number, ledger_root))


def _branch_entries(branch: str, ledger_root: Path) -> list[LedgerEntry]:
    paths = sorted(ledger_root.glob(f"pr-*/*/*/{PACKET_ARTIFACT_NAME}"))
    return _read_entries(paths, branch=branch)


def _newest_run_per_reviewed_object(entries: list[LedgerEntry]) -> list[LedgerEntry]:
    newest: dict[str, LedgerEntry] = {}
    for _, entry in _candidates_newest_first(entries):
        newest.setdefault(entry.reviewed_oid, entry)
    return list(reversed(newest.values()))


def _unique_latest(entries: list[LedgerEntry]) -> LedgerEntry | None:
    ordered = _candidates_newest_first(entries)
    if not ordered or (len(ordered) > 1 and ordered[0][0] == ordered[1][0]):
        return None
    return ordered[0][1]


def _candidates_newest_first(entries: list[LedgerEntry]) -> list[tuple[datetime, LedgerEntry]]:
    ordered: list[tuple[datetime, LedgerEntry]] = []
    for entry in entries:
        if not entry.baseline_candidate:
            continue
        try:
            completed_at = datetime.fromisoformat(entry.completed_at)
        except ValueError:
            return []
        if completed_at.utcoffset() is None:
            return []
        ordered.append((completed_at, entry))
    ordered.sort(key=lambda item: item[0], reverse=True)
    return ordered


def _target_entry_paths(target_id: object, ledger_root: Path) -> list[Path]:
    target_dir = ledger_root / f"pr-{_safe_path_part(target_id)}"
    return sorted(target_dir.glob(f"*/*/{PACKET_ARTIFACT_NAME}"))


def _read_entries(paths: list[Path], *, branch: str | None = None) -> list[LedgerEntry]:
    entries: list[LedgerEntry] = []
    for path in paths:
        try:
            run = ReviewRun.model_validate_json(path.read_text())
        except (OSError, ValidationError):
            continue
        if branch is None or (run.target_type == "branch" and run.branch == branch):
            entries.append(_ledger_entry(run, path))
    return entries


def _ledger_entry(run: ReviewRun, path: Path) -> LedgerEntry:
    return LedgerEntry(
        run_id=run.run_id,
        completed_at=run.completed_at,
        head_sha=run.head_sha,
        verdict=run.verdict,
        status=run.status,
        valid=run.valid,
        review_tree_sha=run.review_tree_sha,
        branch_base_sha=run.branch_base_sha,
        findings=tuple(run.findings),
        dismissed_findings=tuple(run.dismissed_findings),
        dispositions=tuple(load_dispositions(reviewed_oid_dir_for(path))),
    )


def recorded_declines(
    *, target: object, branch: str | None, ledger_root: Path
) -> list[tuple[str, DismissedFinding]]:
    paths = (
        sorted(ledger_root.glob(f"pr-*/*/*/{PACKET_ARTIFACT_NAME}"))
        if branch
        else _target_entry_paths(target, ledger_root)
    )
    reviewed_dirs: set[Path] = set()
    for path in paths:
        if branch:
            try:
                run = ReviewRun.model_validate_json(path.read_text())
            except (OSError, ValidationError):
                continue
            if run.target_type != "branch" or run.branch != branch:
                continue
        reviewed_dirs.add(reviewed_oid_dir_for(path))
    declines: list[tuple[str, DismissedFinding]] = []
    for reviewed_dir in sorted(reviewed_dirs):
        try:
            answers = load_dispositions(reviewed_dir)
        except (OSError, ValidationError, UnicodeError):
            continue
        declines.extend((reviewed_dir.name, item) for item in answers if item.rationale.strip())
    return declines


def reviewed_oid_dir_for(ledger_artifact_path: Path) -> Path:
    return ledger_artifact_path.parent.parent


class Dispositions(BaseModel):
    dispositions: list[DismissedFinding]


def load_dispositions(reviewed_oid_dir: Path) -> list[DismissedFinding]:
    try:
        text = (reviewed_oid_dir / DISPOSITIONS_NAME).read_text()
    except FileNotFoundError:
        return []
    return Dispositions.model_validate_json(text).dispositions


def record_disposition(
    *,
    ledger_artifact_path: Path,
    finding_id: str,
    reason: str,
    finding: NormalizedFinding,
) -> list[DismissedFinding]:
    reviewed_oid_dir = reviewed_oid_dir_for(ledger_artifact_path)
    if not reviewed_oid_dir.is_dir():
        raise FileNotFoundError(reviewed_oid_dir)
    dispositions = [item for item in load_dispositions(reviewed_oid_dir) if item.id != finding_id]
    dispositions.append(
        DismissedFinding(id=finding_id, rationale=reason, recorded_at=_now_utc(), finding=finding)
    )
    payload = Dispositions(dispositions=dispositions).model_dump_json(indent=2, exclude_unset=True)
    _write_atomically(reviewed_oid_dir / DISPOSITIONS_NAME, payload)
    return dispositions


def _fingerprint_payload(summary: ValidationReport) -> dict[str, object]:
    def dumped(items: Sequence[BaseModel]) -> list[dict[str, object]]:
        return [item.model_dump(mode="json", exclude_unset=True) for item in items]

    return {
        "source": summary.source,
        "packet_version": summary.packet_version,
        "packet_kind": summary.packet_kind,
        "mode": summary.mode,
        "review_intent": summary.review_intent,
        "repo": summary.repo,
        "pr_number": summary.pr_number,
        "target_id": summary.target_id,
        "target_type": summary.target_type,
        "branch": summary.branch,
        "base_sha": summary.base_sha,
        "branch_base_sha": summary.branch_base_sha,
        "head_sha": summary.head_sha,
        "review_tree_sha": summary.review_tree_sha,
        "status": summary.status,
        "verdict": summary.verdict,
        "specialists": dumped(_specialists(summary)),
        "findings": dumped(summary.findings),
        "dismissed_findings": dumped(summary.dismissed_findings),
        "missing_results": summary.missing_results,
        "malformed_results": summary.malformed_results,
        "errors": dumped(summary.errors),
        "warnings": dumped(summary.warnings),
        "follow_up_result": _follow_up_fingerprint(summary.follow_up_result),
        "follow_up_validation_errors": summary.follow_up_validation_errors,
        "follow_up_unresolved": dumped(summary.follow_up_unresolved),
        "follow_up_needs_full_review": dumped(summary.follow_up_needs_full_review),
    }


def _counts(
    summary: ValidationReport,
    *,
    findings: list[NormalizedFinding],
    dismissed_findings: list[DismissedFinding],
    specialists: list[SpecialistRunEntry],
) -> RunCounts:
    by_priority = Counter(finding.priority for finding in findings)
    by_severity = Counter(finding.severity for finding in findings)
    by_specialist = Counter(finding.specialist for finding in findings)
    by_specialist_status = Counter(specialist.status for specialist in specialists)
    return RunCounts(
        finding_count=summary.finding_count or len(findings),
        blocking_count=summary.blocking_count,
        dismissal_count=summary.dismissal_count or len(dismissed_findings),
        missing_result_count=len(summary.missing_results),
        malformed_result_count=len(summary.malformed_results),
        specialist_count=len(specialists),
        by_priority=dict(sorted(by_priority.items())),
        by_severity=dict(sorted(by_severity.items())),
        by_specialist=dict(sorted(by_specialist.items())),
        by_specialist_status=dict(sorted(by_specialist_status.items())),
    )


def _specialists(summary: ValidationReport) -> list[SpecialistRunEntry]:
    results = summary.specialist_results
    if results is None:
        return [
            SpecialistRunEntry(
                name=specialist,
                status="not_run",
                finding_count=0,
                blocking_count=0,
                result_sha256=None,
                source_result_file=None,
            )
            for specialist in summary.specialists
        ]

    specialists: list[SpecialistRunEntry] = []
    for _name, data in sorted(results.items()):
        result = data.result
        specialists.append(
            SpecialistRunEntry(
                name=data.specialist,
                status=data.status,
                finding_count=len(data.findings),
                blocking_count=sum(1 for finding in data.findings if finding.blocking),
                result_sha256=hashlib.sha256(result.encode()).hexdigest() if result else None,
                source_result_file=data.source_result_file,
            )
        )
    return specialists


def _follow_up_fingerprint(value: FollowUpAnswer | None) -> object:
    if value is None:
        return None
    payload: dict[str, object] = value.model_dump(mode="json", exclude={"overall_assessment"})
    payload["overall_assessment_sha256"] = hashlib.sha256(
        value.overall_assessment.encode()
    ).hexdigest()
    return payload


def _safe_path_part(value: object) -> str:
    raw = str(value or "unknown")
    safe = "".join(char if char.isalnum() or char in {".", "_", "-"} else "-" for char in raw)
    return safe.strip(".-") or "unknown"


def _now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
