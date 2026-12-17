from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from conftest import (
    NO_ISSUES,
    finding,
    follow_up_context,
    follow_up_result,
    packet_manifest,
    review_decision,
    specialist_answer,
    thread_item,
    write_manifest,
)
from review_workflow import diff_findings, local_summary, local_validate, run_artifact
from review_workflow.follow_up import FollowUpAnswer, FollowUpDecision
from review_workflow.local_packet import (
    PacketManifest,
    PriorFinding,
    PriorReviewContext,
)
from review_workflow.renderers import github_pr
from review_workflow.routing import DiffRuleConfig

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="module")
def follow_up_packet(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    packet_dir, results_dir = _follow_up_packet(tmp_path_factory.mktemp("follow-up"))
    _write_follow_up_context(packet_dir, ["T1"])
    return packet_dir, results_dir


@pytest.mark.parametrize(
    "result",
    [
        None,
        "{not json",
        json.dumps({"verdict": "approve", "overall_assessment": "Partial JSON."}),
        json.dumps(
            {
                "verdict": "approve",
                "overall_assessment": "Malformed decision.",
                "resolved_item_ids": ["T1"],
                "unresolved": ["T1"],
                "needs_full_review": [],
            }
        ),
        json.dumps(
            {
                "verdict": "approve",
                "overall_assessment": "Unknown decision.",
                "resolved_item_ids": ["T999"],
                "unresolved": [],
                "needs_full_review": [],
            }
        ),
        json.dumps(
            {
                "verdict": "approve",
                "overall_assessment": "Conflicting decision.",
                "resolved_item_ids": ["T1"],
                "unresolved": [{"item_id": "T1", "reason": "Still broken."}],
                "needs_full_review": [],
            }
        ),
    ],
    ids=[
        "missing",
        "invalid-json",
        "missing-decisions",
        "malformed-item",
        "unknown-item",
        "conflict",
    ],
)
def test_follow_up_untrustworthy_evidence_produces_no_verdict(follow_up_packet, result) -> None:
    packet_dir, results_dir = follow_up_packet
    result_path = results_dir / "follow-up.json"
    if result is None:
        result_path.unlink(missing_ok=True)
    else:
        result_path.write_text(result)

    report = local_validate.validate_packet(packet_dir)

    assert report.valid is False
    assert report.verdict is None
    assert local_validate.evidence_incomplete(report)


def test_validate_follow_up_rejects_missing_expected_decision(follow_up_packet) -> None:
    packet_dir, results_dir = follow_up_packet
    _write_follow_up_result(
        results_dir,
        FollowUpAnswer(
            verdict="approve",
            overall_assessment="Fixed.",
            resolved_item_ids=[],
            unresolved=[],
            needs_full_review=[],
        ),
    )

    report = local_validate.validate_packet(packet_dir)

    assert report.valid is False
    assert report.verdict == "changes-requested"
    assert [item.item_id for item in report.follow_up_unresolved] == ["T1"]


def test_dismissing_a_diff_rule_finding_keeps_an_unresolved_follow_up_rejected(tmp_path) -> None:
    packet_dir, results_dir = _follow_up_packet(tmp_path)
    manifest = PacketManifest.model_validate_json((packet_dir / "manifest.json").read_text())
    manifest.diff_rule_findings = diff_findings.findings(
        "+++ b/svc/moon.yml\n@@ -1 +1 @@\n-cmd --cpus 2\n+cmd --cpus 4\n",
        [DiffRuleConfig(paths=("*/moon.yml",), pattern=r"--cpus\s+\S+", title="W", issue="I")],
    )
    write_manifest(manifest)
    _write_follow_up_context(packet_dir, ["T1"])
    _write_follow_up_result(
        results_dir,
        FollowUpAnswer(
            verdict="changes-requested",
            overall_assessment="Still broken.",
            resolved_item_ids=[],
            unresolved=[FollowUpDecision(item_id="T1", reason="Still broken.")],
            needs_full_review=[],
        ),
    )

    report = local_validate.validate_packet(
        packet_dir,
        dismissals=(
            local_validate.ResolvedDismissal(
                id=manifest.diff_rule_findings[0].id, rationale="Measured."
            ),
        ),
    )

    assert report.dismissal_count == 1
    assert report.verdict == "changes-requested"


def test_validate_follow_up_rejects_malformed_context(tmp_path) -> None:
    packet_dir, results_dir = _follow_up_packet(tmp_path)
    (packet_dir / "follow-up-context.json").write_text(
        json.dumps({"unresolved_threads": "T1", "thread_ids": {}})
    )
    _write_follow_up_result(
        results_dir,
        FollowUpAnswer(
            verdict="approve",
            overall_assessment="Fixed.",
            resolved_item_ids=[],
            unresolved=[],
            needs_full_review=[],
        ),
    )

    report = local_validate.validate_packet(packet_dir)

    assert report.valid is False
    assert report.verdict is None
    assert local_validate.evidence_incomplete(report)


@pytest.fixture(scope="module")
def specialist_packet(tmp_path_factory: pytest.TempPathFactory) -> Path:
    packet_dir = tmp_path_factory.mktemp("specialist-packet")
    (packet_dir / "results").mkdir()
    write_manifest(
        packet_manifest(packet_dir, "prompts/security.md", kind="specialist", mode="first")
    )
    return packet_dir


@pytest.mark.parametrize(
    "result",
    [
        "Seems okay to me.",
        "NO_ISSUES",
        "Here is my review:\n" + NO_ISSUES,
        '{"findings": []}',
        specialist_answer(finding("a.py", 1, "low", "Cosmetic.")).replace(
            '"line": 1', '"line": "1 (near guard)"'
        ),
        specialist_answer(finding("a.py", 1, "high", "Broken.")).replace('"high"', '"critical"'),
        specialist_answer(finding("a.py", 1, "low", "Cosmetic.")).replace('"issue"', '"comment"'),
    ],
)
def test_validate_specialist_rejects_a_result_off_its_schema(
    specialist_packet: Path, result: str
) -> None:
    packet_dir = specialist_packet
    (packet_dir / "results/security.json").write_text(result)

    report = local_validate.validate_packet(packet_dir)

    assert report.valid is False
    assert report.verdict is None
    assert report.status == "incomplete"


def test_a_specialist_that_cannot_review_fails_validation_with_its_reason(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    write_manifest(
        packet_manifest(
            packet_dir,
            str(prompts_dir / "architecture.md"),
            kind="specialist",
            mode="first",
            results_dir=str(results_dir),
        )
    )
    # Findings alongside a refusal must not turn it into a verdict.
    (results_dir / "architecture.json").write_text(
        specialist_answer(
            finding("a.py", 1, "low", "Cosmetic."),
            cannot_review="the AGENTS.md chain for apps/x is not readable here",
        )
    )

    report = local_validate.validate_packet(packet_dir)

    assert report.valid is False
    assert report.verdict is None
    [error] = report.errors
    assert "the AGENTS.md chain for apps/x is not readable here" in error.message


def test_validate_rejects_invalid_manifest_json(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    packet_dir.mkdir()
    (packet_dir / "manifest.json").write_text("{not json")

    report = local_validate.validate_packet(packet_dir)

    assert report.valid is False
    assert report.verdict is None


def test_validate_rejects_specialist_packet_without_expected_reviewers(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    results_dir.mkdir(parents=True)
    write_manifest(
        packet_manifest(packet_dir, kind="specialist", mode="first", results_dir=str(results_dir))
    )

    report = local_validate.validate_packet(packet_dir)

    assert report.valid is False
    assert report.verdict is None


def test_validate_resolves_relative_results_dir_from_packet_dir(tmp_path, monkeypatch) -> None:
    packet_dir, results_dir = _follow_up_packet(tmp_path, results_dir="results")
    _write_follow_up_context(packet_dir, ["T1"])
    _write_follow_up_result(
        results_dir,
        FollowUpAnswer(
            verdict="approve",
            overall_assessment="Fixed.",
            resolved_item_ids=["T1"],
            unresolved=[],
            needs_full_review=[],
        ),
    )
    other_cwd = tmp_path / "other"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    report = local_validate.validate_packet(packet_dir)

    assert report.valid is True
    assert report.verdict == "approve"


def _follow_up_packet(tmp_path: Path, *, results_dir: str | None = None) -> tuple[Path, Path]:
    packet_dir = tmp_path / "packet"
    result_path = packet_dir / "results"
    result_path.mkdir(parents=True)
    write_manifest(
        packet_manifest(
            packet_dir,
            str(packet_dir / "prompts" / "follow-up.md"),
            kind="follow_up",
            mode="follow_up",
            results_dir=results_dir or str(result_path),
        )
    )
    return packet_dir, result_path


def _write_follow_up_context(packet_dir: Path, item_ids: list[str]) -> None:
    context = follow_up_context(
        *(
            thread_item(item_id, path="CLAUDE.md", line=150, body=f"Fix {item_id}")
            for item_id in item_ids
        )
    )
    (packet_dir / "follow-up-context.json").write_text(context.model_dump_json(exclude_unset=True))


def _write_follow_up_result(results_dir: Path, payload: FollowUpAnswer) -> None:
    (results_dir / "follow-up.json").write_text(follow_up_result(payload))


def test_validate_specialist_missing_results_emits_no_verdict(tmp_path) -> None:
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

    report = local_validate.validate_packet(packet_dir)

    assert report.verdict is None
    assert report.valid is False
    assert report.status == "incomplete"
    assert report.specialist_results == {}
    assert report.blocking_count == 0


def test_a_missing_clarity_result_is_reported_but_leaves_the_review_complete(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    (results_dir / "tests.json").write_text(NO_ISSUES)
    write_manifest(
        packet_manifest(
            packet_dir,
            str(prompts_dir / "tests.md"),
            str(prompts_dir / "clarity--1.md"),
            kind="specialist",
            mode="first",
            results_dir=str(results_dir),
        )
    )

    report = local_validate.validate_packet(packet_dir)

    assert report.status == "complete"
    assert report.verdict == "approve"
    assert report.warnings


def test_batched_clarity_results_stay_distinct_while_findings_record_clarity(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    (results_dir / "clarity--1.json").write_text(
        specialist_answer(finding("a.py", 4, "low", "Coined term.", rule="A wh-clause"))
    )
    (results_dir / "clarity--2.json").write_text(
        specialist_answer(finding("b.py", 9, "low", "Unclear pronoun.", rule="A wh-clause"))
    )
    write_manifest(
        packet_manifest(
            packet_dir,
            str(prompts_dir / "clarity--1.md"),
            str(prompts_dir / "clarity--2.md"),
            kind="specialist",
            mode="first",
            results_dir=str(results_dir),
        )
    )

    report = local_validate.validate_packet(packet_dir)

    assert report.status == "complete"
    assert report.verdict == "changes-requested"
    assert report.specialist_results is not None
    assert sorted(report.specialist_results) == ["clarity--1", "clarity--2"]
    assert [(item.specialist, item.id) for item in report.findings] == [
        ("clarity", "clarity:a.py:4:1"),
        ("clarity", "clarity:b.py:9:1"),
    ]
    summary = local_summary.summarize_packet(
        packet_dir,
        dismissals=(
            local_validate.ResolvedDismissal(
                id="clarity:a.py:4:1", rationale="term is defined in package docstring"
            ),
        ),
    )
    assert sorted(local_summary._specialist_results(summary)) == ["clarity--1", "clarity--2"]
    assert [item.id for item in summary.findings] == ["clarity:b.py:9:1"]
    assert "| clarity | `b.py:9`" in summary.markdown


@pytest.fixture(scope="module")
def diagnostic_packet(tmp_path_factory: pytest.TempPathFactory) -> Path:
    packet_dir = tmp_path_factory.mktemp("diagnostic-packet")
    write_manifest(
        packet_manifest(packet_dir, "prompts/security.md", kind="specialist", mode="first")
    )
    return packet_dir


@pytest.mark.parametrize(
    "log_path",
    [
        "codex-logs/security.last-message.md",
        "codex-logs/security.stderr.log",
        "claude-logs/security.stderr.log",
        "command-logs/security.stderr.log",
    ],
)
def test_missing_result_reports_the_reviewers_diagnostic(
    diagnostic_packet: Path, log_path: str
) -> None:
    log = diagnostic_packet / log_path
    log.parent.mkdir(exist_ok=True)
    diagnostic = "The reviewer could not read its checkout."
    log.write_text(diagnostic)
    try:
        report = local_validate.validate_packet(diagnostic_packet)
        assert report.verdict is None
        assert diagnostic in report.errors[0].message
    finally:
        log.unlink()


def test_missing_result_reports_the_end_of_a_long_reviewer_log(diagnostic_packet: Path) -> None:
    log = diagnostic_packet / "codex-logs/security.stderr.log"
    log.parent.mkdir(exist_ok=True)
    diagnostic = "stream disconnected before completion"
    log.write_text("\x1b[2mworkdir:\x1b[0m /repo\n" + "prompt echo line\n" * 400 + diagnostic)
    try:
        message = local_validate.validate_packet(diagnostic_packet).errors[0].message
        assert diagnostic in message
        assert "\x1b" not in message
    finally:
        log.unlink()


@pytest.mark.parametrize(
    ("result", "verdict", "blocking_count"),
    [
        (NO_ISSUES, "approve", 0),
        (specialist_answer(finding("a.py", 1, "low", "Cosmetic.")), "approve", 0),
        (
            specialist_answer(
                finding("a.py", 1, "low", "Cosmetic."),
                finding("b.py", 2, "high", "Missing authorization."),
            ),
            "changes-requested",
            1,
        ),
    ],
)
def test_validate_specialist_derives_verdict_from_complete_results(
    specialist_packet: Path, result: str, verdict: str, blocking_count: int
) -> None:
    packet_dir = specialist_packet
    (packet_dir / "results/security.json").write_text(result)

    report = local_validate.validate_packet(packet_dir)

    assert report.verdict == verdict
    assert report.status == "complete"
    assert report.blocking_count == blocking_count


def test_command_specialist_validates_as_plain_specialist_answer_on_convergence(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    results_dir.mkdir(parents=True)
    manifest = packet_manifest(
        packet_dir,
        "prompts/tests.md",
        kind="specialist",
        mode="escalated",
        review_intent="implementation-convergence",
    )
    manifest.command_specialists = ["system-map"]
    write_manifest(manifest)

    # Model specialist uses ConvergenceAnswer; command specialist stays plain SpecialistAnswer.
    (results_dir / "tests.json").write_text(NO_ISSUES)
    (results_dir / "system-map.json").write_text(
        specialist_answer(
            finding(
                "docs/SYSTEM-MAP.html",
                12,
                "high",
                "Student could not locate the new queue consumer.",
                title="System map missing queue consumer",
            )
        )
    )

    report = local_validate.validate_packet(packet_dir)

    assert report.status == "complete"
    assert report.verdict == "changes-requested"
    assert report.valid is False
    assert report.blocking_count == 1
    assert report.specialists == ["tests", "system-map"]
    assert report.specialist_results is not None
    assert report.specialist_results["system-map"].status == "findings"

    summary = local_summary.summarize_packet(packet_dir)
    assert "system-map" in summary.markdown
    assert "System map missing queue consumer" in summary.markdown
    pr_markdown = github_pr.build_summary(
        context=local_summary._github_context(summary),
        results=local_summary._specialist_results(summary),
        findings=local_summary._findings(summary),
        missing=summary.missing_results,
        unparseable=summary.malformed_results,
        posted=0,
        skipped=0,
        unposted=[],
        failed=[],
        from_cache=True,
        verdict=summary.verdict,
    )
    assert "`system-map`" in pr_markdown
    assert "System map missing queue consumer" in pr_markdown

    run = run_artifact.build_review_run(summary, publication_level="level_0_local")
    assert [entry.name for entry in run.specialists] == ["system-map", "tests"]


@pytest.mark.parametrize(
    "command_result",
    [
        pytest.param(None, id="missing"),
        pytest.param("not json", id="invalid-json"),
        pytest.param(
            specialist_answer(cannot_review="missing model credentials"),
            id="cannot-review",
        ),
        pytest.param(
            json.dumps(
                {
                    "cannot_review": None,
                    "findings": [
                        {
                            "file": "a.py",
                            "line": 1,
                            "severity": "low",
                            "tier": None,
                            "rule": None,
                            "title": "Extra convergence fields",
                            "issue": "Command answers must stay plain SpecialistAnswer.",
                            "convergence": "new",
                            "prior_finding_id": None,
                            "rebuttal": None,
                        }
                    ],
                }
            ),
            id="convergence-fields-rejected",
        ),
    ],
)
def test_command_specialist_incomplete_or_malformed_result_blocks(
    tmp_path, command_result: str | None
) -> None:
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    results_dir.mkdir(parents=True)
    manifest = packet_manifest(
        packet_dir,
        "prompts/tests.md",
        kind="specialist",
        mode="escalated",
        review_intent="implementation-convergence",
    )
    manifest.command_specialists = ["system-map"]
    write_manifest(manifest)
    (results_dir / "tests.json").write_text(NO_ISSUES)
    if command_result is not None:
        (results_dir / "system-map.json").write_text(command_result)

    report = local_validate.validate_packet(packet_dir)

    assert report.status == "incomplete"
    assert report.verdict is None
    assert report.valid is False
    assert local_validate.evidence_incomplete(report)


def _prior_blocking(
    specialist: str, *, disposition: str = "open", blocking: bool = True
) -> PriorFinding:
    return PriorFinding(
        id=f"{specialist}:src/app.py:1:1",
        specialist=specialist,
        priority="P2",
        file="src/app.py",
        line=1,
        title="Prior blocker",
        issue="Must be verified.",
        blocking=blocking,
        disposition="declined" if disposition == "declined" else "open",
        rationale="Answered." if disposition == "declined" else None,
    )


@pytest.mark.parametrize(
    "case",
    ["omitted", "cannot_review", "none_packet", "valid", "prior_approved", "non_owner_blockers"],
)
def test_convergence_packet_requires_valid_result_from_every_blocking_owner(
    tmp_path: Path, case: str
) -> None:
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    results_dir.mkdir(parents=True)
    prompt_paths = [] if case == "none_packet" else ["prompts/delta.md"]
    if case in {"cannot_review", "valid"}:
        prompt_paths.append("prompts/runtime.md")
    write_manifest(
        packet_manifest(
            packet_dir,
            *prompt_paths,
            kind="none" if case == "none_packet" else "specialist",
            mode="no_review" if case == "none_packet" else "escalated",
            review_intent="implementation-convergence",
        )
    )
    decision = review_decision(
        "no_review" if case == "none_packet" else "escalated",
        specialists=() if case == "none_packet" else ("delta", "runtime"),
    )
    findings = (
        [_prior_blocking("clarity"), _prior_blocking("system-map")]
        if case == "non_owner_blockers"
        else [
            _prior_blocking(
                "runtime",
                disposition="declined" if case == "prior_approved" else "open",
            )
        ]
    )
    decision.prior_review_context = PriorReviewContext(
        run_id="prior-run",
        head_sha="old123",
        review_tree_sha=None,
        verdict="approve" if case == "prior_approved" else "changes-requested",
        completed_at="2026-12-16T00:00:00Z",
        findings=findings,
    )
    (packet_dir / "review-decision.json").write_text(decision.model_dump_json(exclude_unset=True))
    if case != "none_packet":
        (results_dir / "delta.json").write_text(NO_ISSUES)
    if case == "cannot_review":
        (results_dir / "runtime.json").write_text(
            specialist_answer(cannot_review="sandbox denied read")
        )
    elif case == "valid":
        (results_dir / "runtime.json").write_text(NO_ISSUES)

    report = local_validate.validate_packet(packet_dir)

    if case in {"omitted", "cannot_review", "none_packet"}:
        assert report.status == "incomplete"
        assert report.verdict is None
        assert report.valid is False
        assert local_validate.evidence_incomplete(report)
    else:
        assert report.status == "complete"
        assert report.verdict == "approve"
        assert report.valid is True
