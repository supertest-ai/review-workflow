from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

from review_workflow.local_markers import (
    LOCAL_HEAD_MARKER,
    LOCAL_PUBLICATION_LEVEL_MARKER,
    LOCAL_RUN_ARTIFACT_SHA_MARKER,
    LOCAL_RUN_ID_MARKER,
    LOCAL_RUN_MARKER,
    LOCAL_SUMMARY_MARKER,
    LOCAL_VERDICT_MARKER,
    REPORT_SCHEMA_MARKER,
    REPORT_SOURCE_MARKER,
)
from review_workflow.renderers.github_pr import dismissed_finding_rows

if TYPE_CHECKING:
    from review_workflow.local_validate import ValidationReport
    from review_workflow.run_artifact import ReviewRun


def render(summary: ValidationReport, artifact: ReviewRun) -> str:
    verdict = str(summary.verdict)
    head_sha = summary.head_sha or "unknown"
    run_id = artifact.run_id
    publication_level = artifact.publication_level
    artifact_hash = artifact_hash_for_record(artifact)
    counts = artifact.counts
    lines = [
        LOCAL_RUN_MARKER,
        LOCAL_SUMMARY_MARKER,
        f"<!-- {REPORT_SCHEMA_MARKER}: 1 -->",
        f"<!-- {REPORT_SOURCE_MARKER}: local -->",
        f"<!-- {LOCAL_HEAD_MARKER}: {head_sha} -->",
        f"<!-- {LOCAL_VERDICT_MARKER}: {verdict} -->",
        f"<!-- {LOCAL_RUN_ID_MARKER}: {run_id} -->",
        f"<!-- {LOCAL_RUN_ARTIFACT_SHA_MARKER}: {artifact_hash} -->",
        f"<!-- {LOCAL_PUBLICATION_LEVEL_MARKER}: {publication_level} -->",
        "",
        f"## Local Review Record - {verdict}",
        "",
        f"PR: {summary.repo or 'unknown'}#{summary.pr_number or 'unknown'}",
        f"Head: `{head_sha}`",
        f"Run: `{run_id}`",
        f"Mode: `{summary.mode or 'unknown'}`",
        f"Packet: `{summary.packet_kind or 'unknown'}`",
        f"Status: `{summary.status}`",
        (
            "Findings: "
            f"{counts.finding_count} active, "
            f"{counts.blocking_count} blocking, "
            f"{counts.dismissal_count} dismissed"
        ),
    ]
    dismissed_findings = artifact.dismissed_findings
    if dismissed_findings:
        lines.extend(
            ["", "### Dismissed Findings", "", *dismissed_finding_rows(dismissed_findings)]
        )
    lines.extend(
        [
            "",
            "<sub>Compact local review record. Full local artifacts remain in the packet "
            "directory and ignored `.reviews/review-workflow/runs/` ledger.</sub>",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def artifact_hash_for_record(artifact: ReviewRun) -> str:
    hash_payload = artifact.model_dump(
        mode="json",
        exclude_unset=True,
        exclude={"packet_artifact_path", "ledger_artifact_path"},
    )
    payload = json.dumps(hash_payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()
