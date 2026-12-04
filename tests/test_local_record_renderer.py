from __future__ import annotations

import re

import pytest
from conftest import recorded_finding, validation_report
from review_workflow import classify, run_artifact
from review_workflow.renderers import local_record


@pytest.mark.parametrize("findings", [(), (recorded_finding("tests"),)], ids=["approve", "changes"])
def test_local_record_is_consumable_for_its_reviewed_head(findings) -> None:
    summary = validation_report(*findings, head_sha="abc123")
    artifact = run_artifact.build_review_run(
        summary, publication_level=run_artifact.GITHUB_RECORD_PUBLICATION_LEVEL
    )

    rendered = local_record.render(summary, artifact)

    comment = {
        "body": rendered,
        "user": {"login": "github-actions[bot]"},
        "created_at": "2026-11-12T12:00:00Z",
    }
    assert summary.verdict is not None
    assert classify._latest_local_review_for_head([comment], "abc123") == classify.LocalReview(
        verdict=summary.verdict, head_sha="abc123", created_at=comment["created_at"]
    )
    assert classify._latest_local_review_for_head([comment], "another-head") is None


def test_local_record_renderer_uses_artifact_counts() -> None:
    findings = (
        recorded_finding("tests", line=1),
        recorded_finding("tests", line=2),
        recorded_finding("tests", line=3, severity="low"),
    )
    artifact = run_artifact.build_review_run(
        validation_report(*findings, head_sha="abc123"),
        publication_level=run_artifact.GITHUB_RECORD_PUBLICATION_LEVEL,
    )
    summary = validation_report(head_sha="abc123")
    summary.finding_count = 99
    summary.blocking_count = 88

    rendered = local_record.render(summary, artifact)

    assert "supertest-ai/supertest#1648" in rendered
    displayed_numbers = set(re.findall(r"\b\d+\b", rendered))
    assert {"3", "2"} <= displayed_numbers
    assert {"99", "88"}.isdisjoint(displayed_numbers)


def test_local_record_renderer_lists_dismissed_findings() -> None:
    finding = recorded_finding("tests", "a.py", title="Declined")
    summary = validation_report(head_sha="abc123")
    summary.dismissed_findings = [
        run_artifact.DismissedFinding(id=finding.id, rationale="self-referential", finding=finding)
    ]
    summary.dismissal_count = 1
    artifact = run_artifact.build_review_run(
        summary, publication_level=run_artifact.GITHUB_RECORD_PUBLICATION_LEVEL
    )

    rendered = local_record.render(summary, artifact)

    assert "self-referential" in rendered
