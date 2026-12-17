"""Approval checks against the clone's local review ledger."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path  # noqa: TC003 — autodoc resolves _MatchedRun's annotations at runtime

from pydantic import BaseModel, ValidationError

from review_workflow import run_artifact

APPROVED_STATUSES = frozenset({"complete", "no_review"})


class ApprovalCheckResult(BaseModel):
    """Outcome of checking the local review ledger for an approving run."""

    approved: bool
    pr_number: int | None = None
    head_sha: str | None = None
    tree_sha: str | None = None
    base_sha: str
    run_id: str | None = None
    completed_at: str | None = None
    verdict: str | None = None
    status: str | None = None
    review_driver: str | None = None
    artifact_path: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class _MatchedRun:
    completed_at: datetime
    run: run_artifact.ReviewRun
    artifact_path: Path


def check_local_approval(
    repo_root: Path,
    *,
    base_sha: str,
    tree_sha: str | None,
    head_sha: str | None = None,
    pr_number: int | None = None,
) -> ApprovalCheckResult:
    """Search the review ledger of *repo_root*'s clone for a valid approving run.

    Rejects a symlinked ledger file, so a link into other content cannot spoof
    an approval.
    """

    oids = tuple(dict.fromkeys(oid for oid in (tree_sha, head_sha) if oid))
    if not oids:
        raise ValueError("At least one of tree_sha or head_sha is required.")

    matched, rejected_untrusted = _scan_ledger(
        run_artifact.ledger_root_for(repo_root),
        oids=oids,
        base_sha=base_sha,
        tree_sha=tree_sha,
        head_sha=head_sha,
    )

    matched.sort(key=lambda item: (item.completed_at, item.run.run_id), reverse=True)
    if matched:
        newest_time = matched[0].completed_at
        tied_newest = [item for item in matched if item.completed_at == newest_time]
        approvals = [item for item in tied_newest if _is_valid_approval(item.run)]
        rejections = [item for item in tied_newest if not _is_valid_approval(item.run)]
        if approvals and not rejections:
            winner = approvals[0]
            return ApprovalCheckResult(
                approved=True,
                pr_number=pr_number,
                head_sha=head_sha or winner.run.head_sha,
                tree_sha=tree_sha or winner.run.review_tree_sha,
                base_sha=base_sha,
                run_id=winner.run.run_id,
                completed_at=winner.run.completed_at,
                verdict=winner.run.verdict,
                status=winner.run.status,
                review_driver=winner.run.review_driver,
                artifact_path=str(winner.artifact_path),
            )
        latest = rejections[0]
        return ApprovalCheckResult(
            approved=False,
            pr_number=pr_number,
            head_sha=head_sha,
            tree_sha=tree_sha,
            base_sha=base_sha,
            run_id=latest.run.run_id,
            completed_at=latest.run.completed_at,
            verdict=latest.run.verdict,
            status=latest.run.status,
            review_driver=latest.run.review_driver,
            artifact_path=str(latest.artifact_path),
            reason=(
                f"latest review for tree {(tree_sha or head_sha or '')[:12]} on base "
                f"{base_sha[:12]} has verdict {latest.run.verdict!r} ({latest.artifact_path})"
            ),
        )

    target_label = (tree_sha or head_sha or "")[:12]
    pr_hint = f" --pr {pr_number}" if pr_number is not None else ""
    extra = (
        f" (ignored {rejected_untrusted} symlinked ledger candidate(s))"
        if rejected_untrusted
        else ""
    )
    return ApprovalCheckResult(
        approved=False,
        pr_number=pr_number,
        head_sha=head_sha,
        tree_sha=tree_sha,
        base_sha=base_sha,
        reason=(
            f"no approving local review for tree {target_label} on base {base_sha[:12]}{extra}; "
            f"run: review-workflow local run{pr_hint}"
        ),
    )


def _scan_ledger(
    ledger_root: Path,
    *,
    oids: tuple[str, ...],
    base_sha: str,
    tree_sha: str | None,
    head_sha: str | None,
) -> tuple[list[_MatchedRun], int]:
    if ledger_root.is_symlink() or not ledger_root.is_dir():
        return [], 1 if ledger_root.exists() or ledger_root.is_symlink() else 0
    resolved_ledger = ledger_root.resolve(strict=True)

    seen_paths: set[Path] = set()
    matches: list[_MatchedRun] = []
    rejected_untrusted = 0
    for oid in oids:
        pattern = f"*/{oid}/*/{run_artifact.PACKET_ARTIFACT_NAME}"
        for candidate in sorted(ledger_root.glob(pattern)):
            if candidate in seen_paths:
                continue
            seen_paths.add(candidate)
            if not _is_safe_ledger_file(ledger_root, resolved_ledger, candidate):
                rejected_untrusted += 1
                continue
            matched = _parse_matching_run(
                candidate,
                base_sha=base_sha,
                tree_sha=tree_sha,
                head_sha=head_sha,
            )
            if matched is not None:
                matches.append(matched)
    return matches, rejected_untrusted


def _parse_matching_run(
    candidate: Path,
    *,
    base_sha: str,
    tree_sha: str | None,
    head_sha: str | None,
) -> _MatchedRun | None:
    try:
        run = run_artifact.ReviewRun.model_validate_json(candidate.read_text(encoding="utf-8"))
    except (OSError, ValidationError):
        return None
    if run.branch_base_sha != base_sha:
        return None
    if not _matches_reviewed_identity(run, tree_sha=tree_sha, head_sha=head_sha):
        return None
    if run.verdict not in {"approve", "changes-requested"}:
        return None
    completed_at = _parse_timestamp(run.completed_at)
    if completed_at is None:
        return None
    return _MatchedRun(completed_at=completed_at, run=run, artifact_path=candidate)


def _matches_reviewed_identity(
    run: run_artifact.ReviewRun,
    *,
    tree_sha: str | None,
    head_sha: str | None,
) -> bool:
    if tree_sha is not None:
        if run.review_tree_sha is not None:
            return run.review_tree_sha == tree_sha
        return head_sha is not None and run.head_sha == head_sha
    return head_sha is not None and run.head_sha == head_sha


def _is_valid_approval(run: run_artifact.ReviewRun) -> bool:
    return (
        run.verdict == "approve"
        and run.valid is True
        and run.status in APPROVED_STATUSES
        and not run.errors
        and run.counts.blocking_count == 0
        and run.counts.missing_result_count == 0
        and run.counts.malformed_result_count == 0
    )


def _has_no_symlink_ancestors(stop_root: Path, path: Path) -> bool:
    """Return True when neither *path* nor any ancestor below *stop_root* is a symlink."""

    current = path
    while True:
        if current.is_symlink():
            return False
        if current == stop_root:
            return True
        parent = current.parent
        if parent == current:
            return False
        current = parent


def _is_safe_ledger_file(ledger_root: Path, resolved_ledger: Path, candidate: Path) -> bool:
    if not _has_no_symlink_ancestors(ledger_root, candidate):
        return False
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return False
    return resolved.is_file() and resolved.is_relative_to(resolved_ledger)


def _parse_timestamp(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.utcoffset() is None:
        return None
    return parsed
