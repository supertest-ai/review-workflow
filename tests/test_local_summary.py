from __future__ import annotations

import json
import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest
from conftest import (
    NO_ISSUES,
    finding,
    follow_up_context,
    follow_up_result,
    packet_manifest,
    specialist_answer,
    thread_item,
    validation_report,
    write_manifest,
)
from review_workflow import classify, local_summary, run_artifact
from review_workflow.follow_up import FollowUpAnswer, FollowUpDecision
from review_workflow.local_summary import LocalSummary
from review_workflow.local_validate import ResolvedDismissal

if TYPE_CHECKING:
    from pathlib import Path


def test_summarize_specialist_packet_reports_findings(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    write_manifest(
        packet_manifest(
            packet_dir,
            str(prompts_dir / "security.md"),
            str(prompts_dir / "tests.md"),
            kind="specialist",
            mode="first",
            results_dir=str(results_dir),
        )
    )
    (results_dir / "security.json").write_text(NO_ISSUES)
    (results_dir / "tests.json").write_text(
        specialist_answer(
            finding(
                "packages/review-workflow/tests/test_cli.py",
                42,
                "medium",
                "The local review path lacks coverage for malformed results.",
                title="Missing local coverage",
            )
        )
    )

    summary = local_summary.summarize_packet(packet_dir)

    assert summary.status == "complete"
    assert summary.verdict == "changes-requested"
    assert summary.blocking_count == 1
    assert "Missing local coverage" in summary.markdown
    assert _specialist_status(summary, "security") == "no_issues"
    assert _specialist_status(summary, "tests") == "findings"


def test_summarize_specialist_packet_approves_when_blocking_finding_dismissed(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    write_manifest(
        packet_manifest(
            packet_dir,
            str(prompts_dir / "tests.md"),
            kind="specialist",
            mode="first",
            results_dir=str(results_dir),
        )
    )
    (results_dir / "tests.json").write_text(
        specialist_answer(
            finding(
                "packages/review-workflow/tests/test_cli.py",
                42,
                "medium",
                "The local review path lacks coverage for malformed results.",
                title="Missing local coverage",
            )
        )
    )

    summary = local_summary.summarize_packet(
        packet_dir,
        dismissals=(
            ResolvedDismissal(
                id="tests:packages/review-workflow/tests/test_cli.py:42:1",
                rationale="self-referential test with no signal",
            ),
        ),
    )

    assert summary.verdict == "approve"
    assert summary.blocking_count == 0
    assert summary.finding_count == 0
    assert summary.dismissal_count == 1
    assert summary.dismissed_findings[0].rationale == "self-referential test with no signal"
    assert "self-referential test with no signal" in summary.markdown


def test_summarize_specialist_packet_keeps_other_blocking_findings_active(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    write_manifest(
        packet_manifest(
            packet_dir,
            str(prompts_dir / "tests.md"),
            kind="specialist",
            mode="first",
            results_dir=str(results_dir),
        )
    )
    (results_dir / "tests.json").write_text(
        specialist_answer(
            finding(
                "a.py", 1, "medium", "The first issue is intentionally declined.", title="Declined"
            ),
            finding(
                "b.py", 2, "medium", "The second issue remains actionable.", title="Still active"
            ),
        )
    )

    summary = local_summary.summarize_packet(
        packet_dir,
        dismissals=(
            ResolvedDismissal(id="tests:a.py:1:1", rationale="not actionable for this PR"),
        ),
    )

    assert summary.verdict == "changes-requested"
    assert summary.blocking_count == 1
    assert [finding.id for finding in summary.findings] == ["tests:b.py:2:2"]
    assert summary.dismissal_count == 1


def test_summarize_specialist_packet_rejects_unknown_dismissal_id(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    write_manifest(
        packet_manifest(
            packet_dir,
            str(prompts_dir / "tests.md"),
            kind="specialist",
            mode="first",
            results_dir=str(results_dir),
        )
    )
    (results_dir / "tests.json").write_text(NO_ISSUES)

    summary = local_summary.summarize_packet(
        packet_dir,
        dismissals=(ResolvedDismissal(id="tests:missing.py:1:1", rationale="wrong finding"),),
    )

    assert summary.valid is False
    assert summary.verdict is None


def test_summarize_specialist_packet_marks_missing_results_incomplete(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    write_manifest(
        packet_manifest(
            packet_dir,
            str(prompts_dir / "security.md"),
            kind="specialist",
            mode="first",
            results_dir=str(results_dir),
        )
    )

    summary = local_summary.summarize_packet(packet_dir)

    assert summary.status == "incomplete"
    assert summary.verdict is None
    assert summary.missing_results == [str(results_dir / "security.json")]


def test_summarize_specialist_packet_marks_unparseable_results_incomplete(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    write_manifest(
        packet_manifest(
            packet_dir,
            str(prompts_dir / "security.md"),
            kind="specialist",
            mode="first",
            results_dir=str(results_dir),
        )
    )
    (results_dir / "security.json").write_text("I looked around and everything seems fine.")

    summary = local_summary.summarize_packet(packet_dir)

    assert summary.status == "incomplete"
    assert summary.verdict is None
    assert summary.malformed_results == [str(results_dir / "security.json")]
    assert _specialist_status(summary, "security") == "unparseable"


def test_summarize_specialist_packet_renders_nonblocking_findings(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    write_manifest(
        packet_manifest(
            packet_dir,
            str(prompts_dir / "runtime.md"),
            kind="specialist",
            mode="first",
            results_dir=str(results_dir),
        )
    )
    (results_dir / "runtime.json").write_text(
        specialist_answer(
            finding(
                "packages/review-workflow/src/review_workflow/local_summary.py",
                240,
                "low",
                "The Markdown table title includes a pipe character.",
                title="Table | cell",
            )
        )
    )

    summary = local_summary.summarize_packet(packet_dir)

    assert summary.status == "complete"
    assert summary.verdict == "approve"
    assert summary.blocking_count == 0
    assert "Table \\| cell" in summary.markdown


def test_summarize_follow_up_packet_uses_json_verdict(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    results_dir.mkdir(parents=True)
    write_manifest(
        packet_manifest(
            packet_dir,
            str(packet_dir / "prompts" / "follow-up.md"),
            kind="follow_up",
            mode="follow_up",
            results_dir=str(results_dir),
        )
    )
    _write_follow_up_context(packet_dir, ["T1"])
    (results_dir / "follow-up.json").write_text(
        follow_up_result(
            FollowUpAnswer(
                verdict="approve",
                overall_assessment="All prior threads are fixed.",
                resolved_item_ids=["T1"],
                unresolved=[],
                needs_full_review=[],
            )
        )
    )

    summary = local_summary.summarize_packet(packet_dir)

    assert summary.status == "complete"
    assert summary.verdict == "approve"
    assert summary.follow_up_result == FollowUpAnswer.model_validate_json(
        (results_dir / "follow-up.json").read_text()
    )
    assert "All prior threads are fixed." in summary.markdown


def test_summarize_follow_up_packet_unresolved_overrides_approve_verdict(
    tmp_path,
) -> None:
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    results_dir.mkdir(parents=True)
    write_manifest(
        packet_manifest(
            packet_dir,
            str(packet_dir / "prompts" / "follow-up.md"),
            kind="follow_up",
            mode="follow_up",
            results_dir=str(results_dir),
        )
    )
    _write_follow_up_context(packet_dir, ["T1", "T2"])
    (results_dir / "follow-up.json").write_text(
        follow_up_result(
            FollowUpAnswer(
                verdict="approve",
                overall_assessment="One thread is still open.",
                resolved_item_ids=["T1"],
                unresolved=[FollowUpDecision(item_id="T2", reason="Still fails.")],
                needs_full_review=[],
            )
        )
    )

    summary = local_summary.summarize_packet(packet_dir)

    assert summary.status == "complete"
    assert summary.verdict == "changes-requested"


def test_summarize_follow_up_packet_needs_full_review_overrides_approve_verdict(
    tmp_path,
) -> None:
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    results_dir.mkdir(parents=True)
    write_manifest(
        packet_manifest(
            packet_dir,
            str(packet_dir / "prompts" / "follow-up.md"),
            kind="follow_up",
            mode="follow_up",
            results_dir=str(results_dir),
        )
    )
    _write_follow_up_context(packet_dir, ["T3"])
    (results_dir / "follow-up.json").write_text(
        follow_up_result(
            FollowUpAnswer(
                verdict="approve",
                overall_assessment="Bounded evidence was insufficient.",
                resolved_item_ids=[],
                unresolved=[],
                needs_full_review=[FollowUpDecision(item_id="T3", reason="Needs repo context.")],
            )
        )
    )

    summary = local_summary.summarize_packet(packet_dir)

    assert summary.status == "complete"
    assert summary.verdict == "changes-requested"


@pytest.fixture(scope="module")
def follow_up_packet(tmp_path_factory: pytest.TempPathFactory) -> Path:
    packet_dir = tmp_path_factory.mktemp("summary-follow-up")
    (packet_dir / "results").mkdir()
    write_manifest(
        packet_manifest(
            packet_dir,
            "prompts/follow-up.md",
            kind="follow_up",
            mode="follow_up",
            results_dir="results",
        )
    )
    return packet_dir


@pytest.mark.parametrize(
    "problem",
    [
        "invalid-verdict",
        "non-array-decisions",
        "unknown-resolved",
        "unknown-unresolved",
        "unknown-full-review",
        "missing-context",
        "missing-item-id",
    ],
)
def test_follow_up_summary_cannot_supply_a_verdict_for_untrustworthy_evidence(
    follow_up_packet: Path, problem: str
) -> None:
    packet_dir = follow_up_packet
    _write_follow_up_context(packet_dir, ["T1"])
    result = {
        "verdict": "approve",
        "overall_assessment": "Looks fixed.",
        "resolved_item_ids": ["T1"],
        "unresolved": [],
        "needs_full_review": [],
    }
    match problem:
        case "invalid-verdict":
            result["verdict"] = "maybe"
        case "non-array-decisions":
            result["resolved_item_ids"] = "T1"
        case "unknown-resolved":
            result["resolved_item_ids"] = ["T999"]
        case "unknown-unresolved":
            result["unresolved"] = [{"item_id": "T999", "reason": "Still broken."}]
        case "unknown-full-review":
            result["needs_full_review"] = [{"item_id": "T999", "reason": "Needs context."}]
        case "missing-context":
            (packet_dir / "follow-up-context.json").unlink()
        case "missing-item-id":
            (packet_dir / "follow-up-context.json").write_text(
                json.dumps({"unresolved_threads": [{"path": "CLAUDE.md"}], "thread_ids": {}})
            )
    (packet_dir / "results/follow-up.json").write_text(json.dumps(result))

    summary = local_summary.summarize_packet(packet_dir)

    assert summary.verdict is None
    assert summary.valid is False
    comment = {
        "body": summary.markdown,
        "user": {"login": "github-actions[bot]"},
        "created_at": "2026-11-12T12:00:00Z",
    }
    assert classify._latest_local_review_for_head([comment], "abc123") is None


def test_write_summary_outputs_json_markdown_and_run_artifact(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    packet_dir = tmp_path / "packet"
    packet_dir.mkdir()
    write_manifest(packet_manifest(packet_dir, kind="none", mode="no_review"))
    json_output = packet_dir / "local-summary.json"
    markdown_output = packet_dir / "local-summary.md"

    summary = local_summary.write_summary(
        ledger_root=tmp_path / "runs",
        packet_dir=packet_dir,
        json_output=json_output,
        markdown_output=markdown_output,
    )

    assert summary.verdict == "approve"
    assert json.loads(json_output.read_text())["verdict"] == summary.verdict
    markdown = markdown_output.read_text()
    comment = {
        "body": markdown,
        "user": {"login": "github-actions[bot]"},
        "created_at": "2026-11-12T12:00:00Z",
    }
    selected = classify._latest_local_review_for_head([comment], "abc123")
    assert selected is not None
    assert selected.verdict == "approve"
    assert classify._latest_local_review_for_head([comment], "another-head") is None
    review_run = json.loads(packet_dir.joinpath("review-run.json").read_text())
    assert review_run["published_to_github"] is False
    assert review_run["repo"] == "supertest-ai/supertest"
    assert review_run["pr_number"] == 1648
    assert review_run["head_sha"] == "abc123"
    assert review_run["counts"]["finding_count"] == 0
    ledger_path = run_artifact.ledger_artifact_path(
        run_artifact.ReviewRun.model_validate(review_run), tmp_path / "runs"
    )
    assert ledger_path.exists()
    assert json.loads(ledger_path.read_text())["run_id"] == review_run["run_id"]


def test_write_summary_run_artifact_records_specialist_metrics(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    write_manifest(
        packet_manifest(
            packet_dir,
            str(prompts_dir / "tests.md"),
            str(prompts_dir / "security.md"),
            kind="specialist",
            mode="first",
        )
    )
    (results_dir / "tests.json").write_text(
        specialist_answer(
            finding(
                "packages/review-workflow/tests/test_cli.py",
                42,
                "medium",
                "The local review path lacks coverage for malformed results.",
                title="Missing local coverage",
            ),
            finding(
                "packages/review-workflow/tests/test_classify.py",
                99,
                "low",
                "The draft override ordering lacks regression coverage.",
                title="Add precedence coverage",
            ),
        )
    )
    (results_dir / "security.json").write_text(NO_ISSUES)

    summary = local_summary.write_summary(ledger_root=tmp_path / "runs", packet_dir=packet_dir)

    review_run = summary.review_run

    assert review_run is not None
    assert review_run.verdict == "changes-requested"
    assert review_run.counts.finding_count == 2
    assert review_run.counts.blocking_count == 1
    assert review_run.counts.by_priority == {"P2": 1, "P3": 1}
    assert review_run.counts.by_specialist == {"tests": 2}
    assert review_run.counts.by_specialist_status == {
        "findings": 1,
        "no_issues": 1,
    }
    tests_result = next(item for item in review_run.specialists if item.name == "tests")
    assert tests_result.finding_count == 2
    assert tests_result.blocking_count == 1


def test_write_summary_run_artifact_records_dismissed_findings(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    write_manifest(
        packet_manifest(packet_dir, str(prompts_dir / "tests.md"), kind="specialist", mode="first")
    )
    (results_dir / "tests.json").write_text(
        specialist_answer(
            finding("a.py", 1, "medium", "The issue is intentionally declined.", title="Declined")
        )
    )

    summary = local_summary.write_summary(
        ledger_root=tmp_path / "runs",
        packet_dir=packet_dir,
        dismissals=(ResolvedDismissal(id="tests:a.py:1:1", rationale="operator judgment says no"),),
    )

    review_run = summary.review_run

    assert review_run is not None
    assert review_run.verdict == "approve"
    assert review_run.counts.blocking_count == 0
    assert review_run.counts.dismissal_count == 1
    assert review_run.dismissed_findings[0].id == "tests:a.py:1:1"
    assert review_run.dismissed_findings[0].rationale == "operator judgment says no"


def test_post_summary_comments_on_pr(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    calls: list[list[str]] = []
    packet_dir = tmp_path / "packet"
    packet_dir.mkdir()
    write_manifest(packet_manifest(packet_dir, kind="none", mode="no_review"))

    def fake_run_gh(args: list[str], **_: object) -> str:
        calls.append(args)
        if args[:3] == ["api", "--paginate", "--slurp"]:
            return "[[]]"
        return ""

    monkeypatch.setattr(local_summary.github_pr.contract, "run_gh", fake_run_gh)

    local_run = local_summary.write_summary(
        ledger_root=tmp_path / "runs", packet_dir=packet_dir
    ).review_run
    assert local_run is not None
    local_run_id = local_run.run_id
    summary = local_summary.post_summary(packet_dir, ledger_root=tmp_path / "runs")

    assert summary.verdict == "approve"
    pr_comment_calls = [c for c in calls if len(c) >= 2 and c[0] == "pr" and c[1] == "comment"]
    assert pr_comment_calls, "expected a pr comment call"
    assert classify._latest_review_verdict(({"body": pr_comment_calls[-1][-1]},)) == "approve"
    review_run = summary.review_run
    assert review_run is not None
    assert review_run.published_to_github is True
    assert review_run.run_id == local_run_id
    assert (
        review_run.run_id
        == json.loads(packet_dir.joinpath("review-run.json").read_text())["run_id"]
    )


def test_post_summary_submits_request_changes_on_changes_requested(monkeypatch, tmp_path) -> None:
    """changes-requested verdict drives a PR Review with REQUEST_CHANGES,
    not a success status."""
    monkeypatch.chdir(tmp_path)
    calls: list[list[str]] = []
    packet_dir = tmp_path / "packet"
    packet_dir.mkdir()
    manifest = packet_manifest(
        packet_dir,
        str(packet_dir / "prompts" / "tests.md"),
        kind="specialist",
        mode="first",
        pr_number=1648,
        results_dir="results",
    )
    manifest.prompts_dir = "prompts"
    write_manifest(manifest)
    (packet_dir / "prompts").mkdir(exist_ok=True)
    (packet_dir / "prompts" / "tests.md").write_text("prompt")
    (packet_dir / "results").mkdir(exist_ok=True)
    (packet_dir / "results" / "tests.json").write_text(
        specialist_answer(
            finding(
                "scripts/foo.py",
                1,
                "high",
                "The function has no test.",
                title="Missing required coverage",
            )
        )
    )

    def fake_run_gh(args: list[str], **_: object) -> str:
        calls.append(args)
        if args[:3] == ["api", "--paginate", "--slurp"]:
            return "[[]]"
        return ""

    monkeypatch.setattr(local_summary.github_pr.contract, "run_gh", fake_run_gh)
    local_summary.write_summary(ledger_root=tmp_path / "runs", packet_dir=packet_dir)
    summary = local_summary.post_summary(packet_dir, ledger_root=tmp_path / "runs")

    assert summary.verdict == "changes-requested"
    assert summary.blocking_count == 1
    # Should call /pulls/<n>/reviews POST with REQUEST_CHANGES
    review_post_calls = [
        c
        for c in calls
        if c[:3] == ["api", "--method", "POST"]
        and len(c) > 3
        and c[3].endswith("/reviews")
        and "event=REQUEST_CHANGES" in c
    ]
    assert review_post_calls, f"expected REQUEST_CHANGES PR Review, got {calls}"
    # MUST NOT submit the success commit status on changes-requested
    success_status_calls = [
        c
        for c in calls
        if c[:3] == ["api", "--method", "POST"]
        and len(c) > 3
        and "statuses/" in c[3]
        and "state=success" in c
    ]
    assert not success_status_calls, "changes-requested must not write a success status"


def test_post_summary_follow_up_comment_verdict_matches_formal_review(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.chdir(tmp_path)
    calls: list[list[str]] = []
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    results_dir.mkdir(parents=True)
    write_manifest(
        packet_manifest(
            packet_dir,
            str(packet_dir / "prompts" / "follow-up.md"),
            kind="follow_up",
            mode="follow_up",
            results_dir=str(results_dir),
        )
    )
    _write_follow_up_context(packet_dir, ["T1"])
    (results_dir / "follow-up.json").write_text(
        follow_up_result(
            FollowUpAnswer(
                verdict="changes-requested",
                overall_assessment="One prior thread is still open.",
                resolved_item_ids=[],
                unresolved=[FollowUpDecision(item_id="T1", reason="Still broken.")],
                needs_full_review=[],
            )
        )
    )

    def fake_run_gh(args: list[str], **_: object) -> str:
        calls.append(args)
        if args[:3] == ["api", "--paginate", "--slurp"]:
            return "[[]]"
        return ""

    monkeypatch.setattr(local_summary.github_pr.contract, "run_gh", fake_run_gh)
    local_summary.write_summary(ledger_root=tmp_path / "runs", packet_dir=packet_dir)
    summary = local_summary.post_summary(packet_dir, ledger_root=tmp_path / "runs")

    assert summary.verdict == "changes-requested"

    comment_calls = [c for c in calls if len(c) >= 2 and c[:2] == ["pr", "comment"]]
    assert comment_calls, "expected a pr comment call"
    body = comment_calls[-1][comment_calls[-1].index("--body") + 1]
    assert classify._latest_review_verdict(({"body": body},)) == "changes-requested"
    # The open thread must be surfaced so the changes-requested comment is
    # actionable (the convergence signal).
    assert "CLAUDE.md:150" in body
    assert "Still broken." in body

    # And the formal PR Review must agree: REQUEST_CHANGES, not approval status.
    review_post_calls = [
        c
        for c in calls
        if c[:3] == ["api", "--method", "POST"]
        and len(c) > 3
        and c[3].endswith("/reviews")
        and "event=REQUEST_CHANGES" in c
    ]
    assert review_post_calls, f"expected REQUEST_CHANGES PR Review, got {calls}"


def test_post_summary_follow_up_comment_approves_when_all_threads_resolved(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.chdir(tmp_path)
    calls: list[list[str]] = []
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    results_dir.mkdir(parents=True)
    write_manifest(
        packet_manifest(
            packet_dir,
            str(packet_dir / "prompts" / "follow-up.md"),
            kind="follow_up",
            mode="follow_up",
            results_dir=str(results_dir),
        )
    )
    _write_follow_up_context(packet_dir, ["T1"])
    (results_dir / "follow-up.json").write_text(
        follow_up_result(
            FollowUpAnswer(
                verdict="approve",
                overall_assessment="All prior threads are fixed.",
                resolved_item_ids=["T1"],
                unresolved=[],
                needs_full_review=[],
            )
        )
    )

    def fake_run_gh(args: list[str], **_: object) -> str:
        calls.append(args)
        if args[:3] == ["api", "--paginate", "--slurp"]:
            return "[[]]"
        return ""

    monkeypatch.setattr(local_summary.github_pr.contract, "run_gh", fake_run_gh)
    local_summary.write_summary(ledger_root=tmp_path / "runs", packet_dir=packet_dir)
    summary = local_summary.post_summary(packet_dir, ledger_root=tmp_path / "runs")

    assert summary.verdict == "approve"
    comment_calls = [c for c in calls if len(c) >= 2 and c[:2] == ["pr", "comment"]]
    body = comment_calls[-1][comment_calls[-1].index("--body") + 1]
    assert classify._latest_review_verdict(({"body": body},)) == "approve"


def test_post_summary_follow_up_comment_lists_needs_full_review_threads(
    monkeypatch, tmp_path
) -> None:
    """A thread the follow-up pass could not judge (needs_full_review) is
    surfaced in the changes-requested comment alongside its reason."""
    monkeypatch.chdir(tmp_path)
    calls: list[list[str]] = []
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    results_dir.mkdir(parents=True)
    write_manifest(
        packet_manifest(
            packet_dir,
            str(packet_dir / "prompts" / "follow-up.md"),
            kind="follow_up",
            mode="follow_up",
            results_dir=str(results_dir),
        )
    )
    _write_follow_up_context(packet_dir, ["T1"])
    (results_dir / "follow-up.json").write_text(
        follow_up_result(
            FollowUpAnswer(
                verdict="changes-requested",
                overall_assessment="Bounded evidence was insufficient.",
                resolved_item_ids=[],
                unresolved=[],
                needs_full_review=[FollowUpDecision(item_id="T1", reason="Cross-file flow.")],
            )
        )
    )

    def fake_run_gh(args: list[str], **_: object) -> str:
        calls.append(args)
        if args[:3] == ["api", "--paginate", "--slurp"]:
            return "[[]]"
        return ""

    monkeypatch.setattr(local_summary.github_pr.contract, "run_gh", fake_run_gh)
    local_summary.write_summary(ledger_root=tmp_path / "runs", packet_dir=packet_dir)
    summary = local_summary.post_summary(packet_dir, ledger_root=tmp_path / "runs")

    assert summary.verdict == "changes-requested"
    comment_calls = [c for c in calls if len(c) >= 2 and c[:2] == ["pr", "comment"]]
    body = comment_calls[-1][comment_calls[-1].index("--body") + 1]
    assert classify._latest_review_verdict(({"body": body},)) == "changes-requested"
    assert "Cross-file flow." in body
    assert "CLAUDE.md:150" in body


def test_post_summary_persists_ledger_before_verdict_finalize(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    packet_dir = tmp_path / "packet"
    packet_dir.mkdir()
    write_manifest(packet_manifest(packet_dir, kind="none", mode="no_review"))
    local_summary.write_summary(ledger_root=tmp_path / "runs", packet_dir=packet_dir)
    observed = []

    def github(args: list[str], **_: object) -> str:
        if args[:3] == ["api", "--paginate", "--slurp"]:
            return "[[]]"
        if any("statuses/abc123" in arg for arg in args):
            artifact = json.loads((packet_dir / "review-run.json").read_text())
            ledger_path = run_artifact.ledger_artifact_path(
                run_artifact.ReviewRun.model_validate(artifact), tmp_path / "runs"
            )
            ledger = json.loads(ledger_path.read_text())
            observed.append((artifact["published_to_github"], ledger["published_to_github"]))
            raise subprocess.CalledProcessError(1, args, stderr="temporary GitHub failure")
        return ""

    monkeypatch.setattr(local_summary.github_pr.contract, "run_gh", github)

    with pytest.raises(subprocess.CalledProcessError):
        local_summary.post_summary(packet_dir, ledger_root=tmp_path / "runs")
    assert observed == [(True, True)]


def test_post_summary_pr_number_override_accepts_branch_only_packet(monkeypatch, tmp_path) -> None:
    """When a packet has no PR identity (built via the cacheable moon task),
    the workflow's post step supplies --pr / --repo overrides.
    :func:`~review_workflow.local_summary.post_summary` should accept these and
    post to the named PR."""
    monkeypatch.chdir(tmp_path)
    calls: list[list[str]] = []
    packet_dir = tmp_path / "packet"
    packet_dir.mkdir()
    manifest = packet_manifest(packet_dir, kind="none", mode="no_review", pr_number=None)
    manifest.target_id = "diff-aaaaaaaaaaaa-bbbbbbbbbbbb"
    manifest.target_type = "branch"
    manifest.branch = "(explicit-shas)"
    manifest.base_sha = "a" * 40
    write_manifest(manifest)

    def fake_run_gh(args: list[str], **_: object) -> str:
        calls.append(args)
        if args[:3] == ["api", "--paginate", "--slurp"]:
            return "[[]]"
        return ""

    monkeypatch.setattr(local_summary.github_pr.contract, "run_gh", fake_run_gh)

    local_summary.write_summary(ledger_root=tmp_path / "runs", packet_dir=packet_dir)
    summary = local_summary.post_summary(
        packet_dir, ledger_root=tmp_path / "runs", pr_number=4242, repo="example/repo"
    )

    assert summary.pr_number == 4242
    assert summary.repo == "example/repo"
    pr_comment_calls = [c for c in calls if len(c) >= 2 and c[0] == "pr" and c[1] == "comment"]
    assert pr_comment_calls, "expected a pr comment call"
    assert "4242" in pr_comment_calls[-1]
    assert "example/repo" in pr_comment_calls[-1]


def test_post_summary_posts_local_findings_inline(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    calls: list[tuple[list[str], str | None]] = []
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    write_manifest(
        packet_manifest(packet_dir, str(prompts_dir / "tests.md"), kind="specialist", mode="first")
    )
    (results_dir / "tests.json").write_text(
        specialist_answer(
            finding(
                "scripts/foo.py",
                12,
                "medium",
                "The output writer is untested.",
                title="Cover output writer",
            )
        )
    )

    def fake_run_gh(args: list[str], *, input_text: str | None = None, **_: object) -> str:
        calls.append((args, input_text))
        if args[:3] == ["api", "--paginate", "--slurp"] and "/pulls/1648/files" in args[3]:
            return (
                '[[{"filename":"scripts/foo.py","patch":"@@ -11,1 +11,2 @@\\n'
                ' unchanged\\n+new writer"}]]'
            )
        if args[:3] == ["api", "--paginate", "--slurp"] and "/pulls/1648/comments" in args[3]:
            return "[[]]"
        if args[:3] == ["api", "--paginate", "--slurp"] and "/reviews" in args[3]:
            return "[[]]"
        return ""

    monkeypatch.setattr(local_summary.github_pr.contract, "run_gh", fake_run_gh)

    summary = local_summary.post_summary(packet_dir, ledger_root=tmp_path / "runs")

    assert summary.verdict == "changes-requested"
    inline_reviews = [
        (args, body)
        for args, body in calls
        if args[:3] == ["api", "--method", "POST"]
        and "/pulls/1648/reviews" in args[3]
        and body is not None
    ]
    assert len(inline_reviews) == 1
    payload = json.loads(inline_reviews[0][1])
    assert len(payload["comments"]) == 1
    assert "The output writer is untested." in payload["comments"][0]["body"]


def test_post_summary_renders_dismissed_findings_without_inline_comments(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.chdir(tmp_path)
    calls: list[list[str]] = []
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    write_manifest(
        packet_manifest(packet_dir, str(prompts_dir / "tests.md"), kind="specialist", mode="first")
    )
    (results_dir / "tests.json").write_text(
        specialist_answer(
            finding(
                "scripts/foo.py",
                12,
                "medium",
                "The output writer is untested.",
                title="Cover output writer",
            )
        )
    )

    def fake_run_gh(args: list[str], **_: object) -> str:
        calls.append(args)
        if args[:3] == ["api", "--paginate", "--slurp"]:
            return "[[]]"
        return ""

    monkeypatch.setattr(local_summary.github_pr.contract, "run_gh", fake_run_gh)

    local_summary.write_summary(
        ledger_root=tmp_path / "runs",
        packet_dir=packet_dir,
        dismissals=(
            ResolvedDismissal(
                id="tests:scripts/foo.py:12:1",
                rationale="absence test would only mirror implementation",
            ),
        ),
    )
    summary = local_summary.post_summary(packet_dir, ledger_root=tmp_path / "runs")

    assert summary.verdict == "approve"
    inline_calls = [
        call
        for call in calls
        if call[:3] == ["api", "--method", "POST"]
        and ("/pulls/1648/comments" in call[3] or "/pulls/1648/reviews" in call[3])
    ]
    assert inline_calls == []
    pr_comment_calls = [c for c in calls if len(c) >= 2 and c[0] == "pr" and c[1] == "comment"]
    assert pr_comment_calls, "expected a pr comment call"
    body = pr_comment_calls[-1][-1]
    assert "absence test would only mirror implementation" in body


@pytest.mark.parametrize("result", [None, "I cannot return NO_ISSUES: missing source."])
def test_post_summary_never_reuses_approval_over_incomplete_evidence(
    monkeypatch, tmp_path, result: str | None
) -> None:
    monkeypatch.chdir(tmp_path)
    calls: list[list[str]] = []
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    prompts_dir = packet_dir / "prompts"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    write_manifest(
        packet_manifest(
            packet_dir,
            str(prompts_dir / "coherence.md"),
            kind="specialist",
            mode="first",
            results_dir=str(results_dir),
        )
    )
    (results_dir / "coherence.json").write_text(NO_ISSUES)

    def fake_run_gh(args: list[str], **_: object) -> str:
        calls.append(args)
        if args[:3] == ["api", "--paginate", "--slurp"]:
            return json.dumps(
                [
                    [
                        {
                            "id": 17,
                            "user": {"login": "github-actions[bot]"},
                            "commit_id": "abc123",
                            "state": "CHANGES_REQUESTED",
                            "body": "Claude review verdict: changes requested.",
                        }
                    ]
                ]
            )
        return ""

    monkeypatch.setattr(local_summary.github_pr.contract, "run_gh", fake_run_gh)

    local_summary.write_summary(
        ledger_root=tmp_path / "runs",
        packet_dir=packet_dir,
        json_output=packet_dir / "local-summary.json",
    )
    if result is None:
        shutil.rmtree(results_dir)
    else:
        (results_dir / "coherence.json").write_text(result)

    summary = local_summary.post_summary(
        packet_dir, ledger_root=tmp_path / "runs", from_cache=True, cache_hash="e173ccc7"
    )

    assert summary.verdict is None
    assert summary.valid is False
    assert not any("state=success" in call for call in calls)
    assert not any("/dismissals" in arg for call in calls for arg in call)


def test_post_summary_applies_dismissals_to_a_packet_that_kept_its_results(
    monkeypatch, tmp_path
) -> None:
    """A packet that can still show its evidence is judged on that evidence.

    Its serialized summary predates the dismissals a post is handed, so reading
    that instead would drop them and post the write-time verdict.
    """
    monkeypatch.chdir(tmp_path)
    calls: list[list[str]] = []
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    prompts_dir = packet_dir / "prompts"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    write_manifest(
        packet_manifest(
            packet_dir,
            str(prompts_dir / "tests.md"),
            kind="specialist",
            mode="first",
            results_dir=str(results_dir),
        )
    )
    (results_dir / "tests.json").write_text(
        specialist_answer(
            finding(
                "packages/review-workflow/tests/test_cli.py",
                42,
                "medium",
                "The local review path lacks coverage for malformed results.",
                title="Missing local coverage",
            )
        )
    )

    def fake_run_gh(args: list[str], **_: object) -> str:
        calls.append(args)
        if args[:3] == ["api", "--paginate", "--slurp"]:
            return "[[]]"
        return ""

    monkeypatch.setattr(local_summary.github_pr.contract, "run_gh", fake_run_gh)

    local_summary.write_summary(
        ledger_root=tmp_path / "runs",
        packet_dir=packet_dir,
        json_output=packet_dir / "local-summary.json",
    )
    summary = local_summary.post_summary(
        packet_dir,
        ledger_root=tmp_path / "runs",
        dismissals=(
            ResolvedDismissal(
                id="tests:packages/review-workflow/tests/test_cli.py:42:1",
                rationale="self-referential test with no signal",
            ),
        ),
    )

    assert summary.verdict == "approve"
    assert summary.dismissal_count == 1


def _write_follow_up_context(packet_dir: Path, item_ids: list[str]) -> None:
    context = follow_up_context(
        *(
            thread_item(item_id, path="CLAUDE.md", line=150, body=f"Fix {item_id}")
            for item_id in item_ids
        )
    )
    (packet_dir / "follow-up-context.json").write_text(context.model_dump_json(exclude_unset=True))


def test_verdict_matching_review_exists_dedupes_on_identity() -> None:
    body = local_summary.CHANGES_REQUESTED_REVIEW_BODY
    reviews = [
        {
            "user": {"login": "github-actions[bot]"},
            "commit_id": "abc",
            "state": "CHANGES_REQUESTED",
            "body": body,
        }
    ]
    assert local_summary._verdict_matching_review_exists(reviews, "abc", "CHANGES_REQUESTED", body)
    assert not local_summary._verdict_matching_review_exists(
        reviews, "def", "CHANGES_REQUESTED", body
    )
    assert not local_summary._verdict_matching_review_exists(reviews, "abc", "APPROVED", body)
    reviews[0]["user"]["login"] = "someone-else"
    assert not local_summary._verdict_matching_review_exists(
        reviews, "abc", "CHANGES_REQUESTED", body
    )


@pytest.fixture(scope="module")
def prior_reviews() -> list[dict]:
    return [
        {
            "id": 1,
            "user": {"login": "github-actions[bot]"},
            "state": "CHANGES_REQUESTED",
            "body": local_summary.CLAUDE_REVIEW_PREFIX + " changes-requested",
        },
        {
            "id": 2,
            "user": {"login": "github-actions[bot]"},
            "state": "CHANGES_REQUESTED",
            "body": "Some other bot review",
        },
        {
            "id": 3,
            "user": {"login": "human-reviewer"},
            "state": "CHANGES_REQUESTED",
            "body": local_summary.CLAUDE_REVIEW_PREFIX + " changes-requested",
        },
    ]


@pytest.mark.parametrize("dismissal_succeeds", [True, False])
def test_approval_waits_for_its_own_blocking_review_to_be_dismissed(
    monkeypatch, capsys, prior_reviews, dismissal_succeeds
) -> None:
    dismissed = []
    approvals = []

    def github(args: list[str], **_: object) -> str:
        endpoint = args[3]
        if args[:3] == ["api", "--paginate", "--slurp"]:
            remaining = [
                review
                for review in prior_reviews
                if not (dismissal_succeeds and review["id"] in dismissed)
            ]
            return json.dumps([remaining])
        if endpoint.endswith("/dismissals"):
            dismissed.append(int(endpoint.split("/")[-2]))
        elif "statuses/" in endpoint:
            approvals.append(endpoint)
        else:
            pytest.fail(f"Unexpected GitHub call: {args}")
        return ""

    monkeypatch.setattr(local_summary.contract, "run_gh", github)
    report = validation_report(head_sha="abc")
    report.repo = "example/review-target"
    report.pr_number = 1234
    local_summary._finalize_verdict(
        LocalSummary(**report.model_dump(exclude_unset=True), marker="local-summary")
    )

    assert dismissed == [1]
    assert approvals == (["repos/example/review-target/statuses/abc"] if dismissal_succeeds else [])
    output = capsys.readouterr().out
    if not dismissal_succeeds:
        assert "1" in output


def _specialist_status(summary: LocalSummary, specialist: str) -> str:
    assert summary.specialist_results is not None
    return summary.specialist_results[specialist].status
