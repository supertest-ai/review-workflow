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

# 2: ``verdict`` is nullable — a run that produced no reviewer evidence is
# recorded but decides nothing.
# 3: ``triage``, ``head_commit`` and each finding's ``rule`` — what review-stat
# trends are cut by.
# 4: ``convergence`` — whether a pass converged from what was reviewed, what it
# carried in, and, when it did not, why the recorded prior was unusable.
# 5: ``convergence.baseline_miss_cause`` names a cause for every ``first`` pass.
# 6: ``convergence.escalation_trigger`` names the escape hatch on a full-set re-review.
# 7: ``usage`` — per-call spend and timing telemetry for triage and specialists.
SCHEMA_VERSION = 7
PACKET_ARTIFACT_NAME = "review-run.json"
USAGE_ARTIFACT_NAME = "usage.json"
"""Per-call spend telemetry file in a packet."""
# Per reviewed tree or head — whatever a pass reviewed — beside its runs: what
# the author answered about a finding once the run had recorded it.
DISPOSITIONS_NAME = "dispositions.json"
GITHUB_PR_PUBLICATION_LEVEL = "level_2_github_pr"
GITHUB_RECORD_PUBLICATION_LEVEL = "level_1_github_record"
LOCAL_PUBLICATION_LEVEL = "level_0_local"
# A decline shares the sink with a run and nothing else, so it carries its own
# version rather than borrowing one that describes a different record.
DECLINE_SCHEMA_VERSION = 1


class ValidationIssue(BaseModel):
    """One error or warning a packet's validation raised."""

    code: str
    message: str
    path: str


class DismissedFinding(BaseModel):
    """A finding the author answered, and why.

    Only an answer recorded after its run finished carries a time.
    """

    id: str
    rationale: str
    finding: NormalizedFinding
    recorded_at: str | None = None


class RunCounts(BaseModel):
    """Totals of one recorded run, for the run report."""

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
    """One specialist's outcome in a recorded run."""

    name: str
    status: str
    finding_count: int
    blocking_count: int
    result_sha256: str | None
    source_result_file: str | None


class TokenUsage(BaseModel):
    """Token counts reported by one model call."""

    input: int | None = None
    output: int | None = None
    cache_read: int | None = None


class CallUsage(BaseModel):
    """Spend and timing telemetry for one model call."""

    driver: str
    model: str
    effort: str | None = None
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float | None = None
    duration_s: float
    quota_block: bool = False


_USAGE_MAP_ADAPTER: TypeAdapter[dict[str, CallUsage]] = TypeAdapter(dict[str, CallUsage])


class HeadCommit(BaseModel):
    """Who authored the reviewed head, and when."""

    author_email: str
    authored_at: str


class Convergence(BaseModel):
    """The relation of a pass to the last reviewed head."""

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
    """The contents of review-run.json, the record of one local review attempt."""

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
    """A run read back from the ledger, with the dispositions recorded beside it."""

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
        """The tree the run reviewed where it read one, else its head.

        A local branch run reviews the tree the index described, which is the
        tree the commit it becomes records. A pull-request run reviews a pushed
        head. An entry written before a tree was the identity names only a
        head. It answers with that head, and the caller's anchor check tests the
        head against this history.
        """

        return self.review_tree_sha or self.head_sha or ""

    @property
    def approved(self) -> bool:
        """True when the run approved the head it names."""

        return self.valid and self.verdict == "approve"

    @property
    def failed(self) -> bool:
        """True when the run reviewed the head it names and asked for changes."""

        return self.verdict == "changes-requested" and self.status == "complete"

    @property
    def baseline_candidate(self) -> bool:
        """True when the run can serve as the next pass's review base.

        The ledger records every attempt, including the ones that produced no
        verdict. Such a run reviewed nothing, so the head it names is not a
        reviewed head. Handing it back as the newest prior drops the head that
        was reviewed, and the pass after every broken one rediscovers the whole
        diff.
        """

        return self.approved or self.failed


def ledger_root_for(repo_root: Path) -> Path:
    """The review ledger that every worktree of *repo_root*'s clone shares.

    On GitHub Actions the ledger is under the runner's temporary directory,
    which the runner empties for each job. A self-hosted runner keeps its git
    directory between jobs, so a ledger there would hand one job another's runs.

    :raises RuntimeError: git cannot name the clone's common directory, or
        :code:`RUNNER_TEMP` is unset on GitHub Actions.
    """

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
    """Write the current local review run into the packet and durable ledger."""

    artifact = build_review_run(
        summary,
        publication_level=publication_level,
        published_to_github=published_to_github,
    )
    artifact.triage = _triage(packet_dir)
    artifact.convergence = _convergence(packet_dir)
    artifact.head_commit = _head_commit(summary.head_sha)
    # Attached after run_id is computed and never copied from saved_summary so a
    # cache hit with no usage.json records no spend while keeping the same run_id.
    usage = load_usage(packet_dir)
    if usage:
        artifact.usage = usage
    saved = saved_summary.review_run if saved_summary is not None else None
    if (
        saved is not None
        and saved.run_id != artifact.run_id
        and saved.branch_base_sha == artifact.branch_base_sha
    ):
        # Cleanup issue "Remove legacy review-packet fingerprint support": remove this
        # once no open PR's declared packet uses the old fingerprint.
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
    """Hand one record to the shared run-report sink, detached and fail-open.

    :code:`uploader` is :path:`/scripts/upload-moon-run-report.sh`, which files the
    object under the agent's service account, removes the payload, and never
    fails its caller. A review pass must not wait on or break over telemetry.

    :param prefix: the sink folder. A finalized pass files under the default; a
        decline files under its own, because it is an author's answer rather
        than a review and nothing should read the two as one population.
    :param name: what makes this record unique within its second. The bucket
        grants objectCreator and not objectAdmin, so a colliding key is
        dropped rather than overwritten, and two records that share an
        identity lose one of themselves silently. Defaults to the run.
    """
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        ) as payload:
            payload.write(artifact.model_dump_json(exclude_unset=True))
    except OSError:
        return
    completed_at = artifact.completed_at
    stamp = completed_at.replace("-", "").replace(":", "")
    try:
        subprocess.Popen(
            [
                str(uploader),
                f"{prefix}/{completed_at[:10]}/{stamp}-{name or artifact.run_id}.json",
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
    """The record of one answered finding, for the shared sink."""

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
    """The record for one answered finding, for the shared sink."""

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
    """A decline is identified by its run AND its finding, never the run alone."""

    return f"{record.run_id}-{_safe_path_part(record.finding_id)}"


def _triage(packet_dir: Path) -> TriageAudit | None:
    try:
        text = (packet_dir / "review-triage.json").read_text()
    except OSError:
        return None
    return TriageAudit.model_validate_json(text)


def load_usage(packet_dir: Path) -> dict[str, CallUsage]:
    """Read per-call spend telemetry from *packet_dir*, or an empty map when absent."""

    try:
        text = (packet_dir / USAGE_ARTIFACT_NAME).read_text()
    except FileNotFoundError:
        return {}
    return _USAGE_MAP_ADAPTER.validate_json(text)


def record_usage(packet_dir: Path, entries: Mapping[str, CallUsage]) -> dict[str, CallUsage]:
    """Merge *entries* into *packet_dir*'s :data:`USAGE_ARTIFACT_NAME` atomically."""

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
    """The relation of this pass to the last reviewed head.

    A pass with nothing reviewed before it and one whose recorded prior could
    not be used are both :code:`mode: first`, so the run report cannot otherwise
    show a convergence regression at all.
    """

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
    """Persist a pre-built artifact to the packet and durable ledger.

    Lets callers separate building the artifact (needed early to render its
    hash into a payload) from writing it to disk (which should only happen
    after any external side effect the artifact claims to record has succeeded).
    """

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
            # Re-finalizing or publishing the same evidence cannot reorder the ledger.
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
    """Replace *path* whole, so a reader never sees a half-written file."""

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
    """Build the machine-readable record for one local review attempt."""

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
        # The merge base the pass was taken against. `base_sha` is the diff
        # endpoint, which a convergence pass moves onto what it last reviewed,
        # so only this says whether the next pass shares the same base.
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
    """Where one run's record is filed, under what it reviewed.

    The reviewed tree or head names the directory, not the commit the run sat
    on. That directory also holds the dispositions the author recorded against
    those findings. Rounds that share a commit, as every round before the single
    commit does, would otherwise share one another's answers.
    """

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
    """Return the newest local review run for a PR that reached a verdict."""

    latest = _unique_latest(_read_entries(_target_entry_paths(pr_number, ledger_root)))
    if latest is not None and exclude_head is not None and latest.head_sha == exclude_head:
        return None
    return latest


def latest_artifact_for_target(
    *,
    branch: str,
    ledger_root: Path,
    exclude_tree: object | None = None,
) -> LedgerEntry | None:
    """Return the newest verdict-bearing run for a non-PR review target.

    :param exclude_tree: decline reuse if the latest run reviewed this tree.
        An older verdict cannot supersede it.
    :param branch: exact recorded branch name across base-keyed targets.
        The most recent verdict needs a unique recorded completion time.
    """

    paths = sorted(ledger_root.glob(f"pr-*/*/*/{PACKET_ARTIFACT_NAME}"))
    latest = _unique_latest(_read_entries(paths, branch=branch))
    if latest is not None and latest.reviewed_oid == exclude_tree:
        return None
    return latest


def _unique_latest(entries: list[LedgerEntry]) -> LedgerEntry | None:
    ordered: list[tuple[datetime, LedgerEntry]] = []
    for entry in entries:
        if not entry.baseline_candidate:
            continue
        try:
            completed_at = datetime.fromisoformat(entry.completed_at)
        except ValueError:
            return None
        if completed_at.utcoffset() is None:
            return None
        ordered.append((completed_at, entry))
    ordered.sort(key=lambda item: item[0], reverse=True)
    if not ordered or (len(ordered) > 1 and ordered[0][0] == ordered[1][0]):
        return None
    return ordered[0][1]


def _target_entry_paths(target_id: object, ledger_root: Path) -> list[Path]:
    target_dir = ledger_root / f"pr-{_safe_path_part(target_id)}"
    return sorted(target_dir.glob(f"*/*/{PACKET_ARTIFACT_NAME}"))


def _read_entries(paths: list[Path], *, branch: str | None = None) -> list[LedgerEntry]:
    entries: list[LedgerEntry] = []
    for path in paths:
        try:
            run = ReviewRun.model_validate_json(path.read_text())
        except (OSError, ValidationError):
            # One unreadable or older-schema run must not stop every later
            # pass on its target; it only stops being a baseline.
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


def reviewed_oid_dir_for(ledger_artifact_path: Path) -> Path:
    """The directory of what a run reviewed, holding one of its run artifacts."""

    return ledger_artifact_path.parent.parent


class Dispositions(BaseModel):
    """The contents of dispositions.json."""

    dispositions: list[DismissedFinding]


def load_dispositions(reviewed_oid_dir: Path) -> list[DismissedFinding]:
    """The author's answers to the findings on the reviewed tree or head.

    These are not dismissals. :path:`/docs/architecture/code-review.rst` owns why.
    """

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
    """Add or replace one finding's disposition beside the run that raised it.

    :raises FileNotFoundError: the run's ledger directory is gone, so nothing
        would ever read the record back.
    """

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
