"""Pytest configuration for review-workflow tests."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import pytest
from review_workflow import cli, driver_quota, run_artifact
from review_workflow.classify import ReviewDecision, ReviewIntent, ReviewMode
from review_workflow.extract_result import (
    ConvergenceAnswer,
    ConvergenceFinding,
    NormalizedFinding,
    ReportedFinding,
    SpecialistAnswer,
    findings_from_answer,
)
from review_workflow.follow_up import (
    EvidencePlan,
    FollowUpAnswer,
    FollowUpContext,
    PrSummary,
    ReviewDeltaUnavailable,
    ThreadItem,
)
from review_workflow.local_packet import (
    PacketKind,
    PacketManifest,
    PrPayload,
    ReviewContext,
    ReviewDecisionRecord,
)
from review_workflow.local_validate import ValidationReport
from review_workflow.triage import TriageAnswer, TriageEntry

# Hook-leaked GIT_* env is now caught globally by the pytest-git-guard plugin
# (it fails the session at config time), so this suite no longer scrubs ambient
# GIT_* per-test. Tests that execute Git use the fixtures and environment API
# from that package; hostile-caller tests use its linked-worktree sentinel.
# See tools/pytest-git-guard and .githooks/run-without-git-env.sh.


@pytest.fixture(autouse=True)
def _publish_no_review_runs(monkeypatch) -> None:
    """A test's review pass must never reach the real run-report bucket."""
    monkeypatch.setattr(cli, "_review_run_uploader", lambda: None)


LEDGER_ROOT_FOR = run_artifact.ledger_root_for


@pytest.fixture(autouse=True)
def _ledger_per_test(monkeypatch, tmp_path_factory) -> None:
    ledger_root = tmp_path_factory.mktemp("ledger") / "runs"
    monkeypatch.setattr(run_artifact, "ledger_root_for", lambda repo_root: ledger_root)


PINNED_DRIVER_BIN = cli._pinned_driver_bin


@pytest.fixture(autouse=True)
def _driver_bins_as_given(monkeypatch) -> None:
    """Resolving a pin asks mise for an installed CLI; a test that needs that restores it."""
    monkeypatch.setattr(cli, "_pinned_driver_bin", lambda bin_name: bin_name)


@pytest.fixture(autouse=True)
def _isolate_driver_quota_state(tmp_path, monkeypatch) -> None:
    """Keep driver quota marks out of the developer's own checkout.

    The marks are machine-scoped by design — one worktree's discovery has to
    reach the next — so an un-redirected test run would take the developer's
    real review driver out of commission.
    """
    monkeypatch.setenv(driver_quota.STATE_DIR_ENV, str(tmp_path / "driver-quota"))


@pytest.fixture(autouse=True)
def _isolate_model_ladder(tmp_path, monkeypatch) -> None:
    """Keep the developer's own model ladder file out of every test, subprocesses included."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))


def _codex_moment(when: datetime) -> str:
    day = when.day
    suffix = "th" if 11 <= day % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"{when:%b} {day}{suffix}, {when.year} {when.hour % 12 or 12}:{when:%M %p}"


def codex_usage_limit_stderr(reset_at: datetime) -> str:
    return (
        "codex_skills_extension::host_service: failed to install system skills: "
        "Directory not empty (os error 66)\n"
        "ERROR: You've hit your usage limit. Visit "
        "https://chatgpt.com/codex/settings/usage to purchase more credits or try "
        f"again at {_codex_moment(reset_at)}.\n"
    )


CODEX_USAGE_LIMIT_STDERR = codex_usage_limit_stderr(datetime(2026, 9, 7, 19, 56).astimezone())


@pytest.fixture
def stub_repository_rules(monkeypatch) -> None:
    """For packet tests whose base commit is fabricated; the rules are not under test there."""
    from review_workflow import prompt

    monkeypatch.setattr(
        prompt,
        "repository_rules",
        lambda _head_sha, _diff="": prompt.RepositoryRules("Repository rules.\n"),
    )


@pytest.fixture
def fabricated_branch_base(monkeypatch) -> None:
    """For PR packet tests whose head is fabricated; the branch base and what is read there are not under test."""
    from review_workflow import diff_findings, governance, routing

    monkeypatch.setattr(cli, "_recorded_branch_base", lambda _base, *, head_sha: "b" * 40)
    monkeypatch.setattr(governance, "light_routing", lambda routing, **_: routing)
    monkeypatch.setattr(diff_findings, "between", lambda _base, _reviewed: [])
    monkeypatch.setattr(
        routing, "load_repo_config_at", lambda _base, **_: routing.ReviewWorkflowConfig()
    )


@pytest.fixture
def codex_quota_stderr() -> str:
    """Keep the quota active for tests that exercise the blocked-driver handoff."""
    return codex_usage_limit_stderr(datetime.now().astimezone() + timedelta(hours=5))


def finding(
    file: str,
    line: int,
    severity: Literal["high", "medium", "low"],
    issue: str,
    *,
    title: str = "Review finding",
    tier: Literal["violation", "opinion"] | None = None,
    rule: str | None = None,
) -> ReportedFinding:
    """One finding as a specialist reports it."""
    return ReportedFinding(
        file=file, line=line, severity=severity, tier=tier, rule=rule, title=title, issue=issue
    )


def specialist_answer(*findings: ReportedFinding, cannot_review: str | None = None) -> str:
    """A specialist's result file."""
    answer = SpecialistAnswer(cannot_review=cannot_review, findings=list(findings))
    return json.dumps(answer.model_dump())


def convergence_answer(*findings: ReportedFinding) -> str:
    answer = ConvergenceAnswer(
        cannot_review=None,
        findings=[
            ConvergenceFinding(
                **reported.model_dump(), convergence="new", prior_finding_id=None, rebuttal=None
            )
            for reported in findings
        ],
    )
    return answer.model_dump_json()


NO_ISSUES = specialist_answer()


def claude_print_output(answer: str) -> str:
    """The output of :code:`claude -p --output-format json --json-schema` for *answer*."""
    return json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": answer,
            "structured_output": json.loads(answer),
        }
    )


@dataclass(frozen=True, slots=True)
class TriageVerdict:
    """Whether triage engages one specialist, and why."""

    engage: bool
    reason: str


def triage_answer(verdicts: Mapping[str, TriageVerdict]) -> str:
    """A triage result file engaging or skipping each named specialist."""
    return TriageAnswer(
        verdicts=[
            TriageEntry(specialist=name, engage=verdict.engage, reason=verdict.reason)
            for name, verdict in verdicts.items()
        ]
    ).model_dump_json()


def review_decision(
    mode: ReviewMode = "first",
    *,
    reason: str = "review requested",
    specialists: tuple[str, ...] = (),
    head_sha: str = "head123",
    base_sha: str | None = None,
) -> ReviewDecisionRecord:
    """A review-decision.json as the classifier writes it."""
    return ReviewDecisionRecord.from_decision(
        ReviewDecision(
            mode=mode,
            reason=reason,
            specialists=specialists,
            prior_bot_inline_comments=0,
            prior_bot_pr_comments=0,
            latest_bot_verdict=None,
            latest_bot_activity=None,
            base_sha=base_sha,
            head_sha=head_sha,
            files=(),
            commits_since_review=(),
        )
    )


def recorded_finding(
    specialist: str,
    file: str = "src/app.py",
    line: int = 1,
    *,
    severity: Literal["high", "medium", "low"] = "medium",
    title: str = "Review finding",
    issue: str = "Review issue.",
) -> NormalizedFinding:
    """One finding as a run records it, derived from a specialist's report."""
    return findings_from_answer(
        SpecialistAnswer(
            cannot_review=None,
            findings=[finding(file, line, severity, issue, title=title)],
        ),
        specialist,
    )[0]


_KIND_MODES: dict[PacketKind, ReviewMode] = {
    "specialist": "first",
    "follow_up": "follow_up",
    "none": "no_review",
}


def packet_manifest(
    packet_dir: Path,
    *prompt_paths: str,
    kind: PacketKind = "specialist",
    mode: ReviewMode | None = None,
    review_intent: ReviewIntent | None = None,
    head_sha: str = "abc123",
    results_dir: str = "results",
    pr_number: int | None = 1648,
) -> PacketManifest:
    """A manifest.json as write_packet writes it; mode and intent default to what the kind implies."""
    mode = mode or _KIND_MODES[kind]
    return PacketManifest(
        packet_version=1,
        kind=kind,
        mode=mode,
        review_intent=review_intent
        or ("implementation-discovery" if mode == "first" else "implementation-convergence"),
        reason="review requested",
        repo="supertest-ai/supertest",
        pr_number=pr_number,
        target_id=None,
        target_type="pr" if pr_number is not None else None,
        branch=None,
        base_sha=None,
        branch_base_sha=None,
        review_tree_sha=None,
        head_sha=head_sha,
        output_dir=str(packet_dir),
        prompts_dir="prompts",
        results_dir=results_dir,
        prompt_paths=list(prompt_paths),
        result_contract="Write each result beside its prompt.",
    )


def review_context(
    decision: ReviewDecisionRecord | None = None, *, pr_number: int = 1648
) -> ReviewContext:
    """A review-context.json as the CLI writes it for a pull request."""
    decision = decision or review_decision()
    return ReviewContext(
        repo="supertest-ai/supertest",
        repo_owner="supertest-ai",
        repo_name="supertest",
        pr_number=pr_number,
        target_id=None,
        target_type="pr",
        branch=None,
        base_sha=decision.base_sha,
        branch_base_sha=None,
        review_tree_sha=None,
        head_sha=decision.head_sha,
        mode=decision.mode,
        review_intent=decision.review_intent,
        reason=decision.reason,
        specialists=decision.specialists,
        decision=decision,
    )


def pr_payload(*, title: str = "Review title", body: str = "", diff: str = "") -> PrPayload:
    """A pr-payload.json for pull request 1648."""
    return PrPayload(
        pr=PrSummary(
            title=title,
            body=body,
            baseRefName="main",
            headRefName="feature",
            baseRefOid="a" * 40,
            headRefOid="b" * 40,
        ),
        pr_number=1648,
        head_sha="b" * 40,
        diff=diff,
    )


def thread_item(
    item_id: str, *, path: str = "src/app.py", line: int = 1, body: str = "Prior finding."
) -> ThreadItem:
    """One open prior bot review thread."""
    return ThreadItem(
        item_id=item_id,
        path=path,
        line=line,
        is_outdated=False,
        first_comment_url=f"https://example.test/{item_id}",
        first_comment_body=body,
        comments=[],
    )


def follow_up_context(*threads: ThreadItem) -> FollowUpContext:
    """A follow-up-context.json asking about *threads*."""
    return FollowUpContext(
        pr=pr_payload().pr,
        pr_number=1648,
        head_sha="b" * 40,
        base_sha=None,
        classifier_reason="review requested",
        unresolved_threads=list(threads),
        thread_ids={thread.item_id: f"PRRT_{thread.item_id}" for thread in threads},
        evidence_plan=EvidencePlan(
            head_evidence_viable=True,
            head_evidence_reason="bounded HEAD evidence fits follow-up caps",
            max_unresolved_threads=12,
            max_head_evidence_chars=60_000,
            head_evidence_chars=0,
        ),
        review_delta_since_prior_review=ReviewDeltaUnavailable(
            available=False,
            reason="no prior reviewed head was available",
            base_sha=None,
            head_sha="b" * 40,
        ),
        diff="",
        diff_truncated=False,
    )


def validation_report(*findings: NormalizedFinding, head_sha: str = "head123") -> ValidationReport:
    """A local-validation.json for a completed specialist packet on pull request 1648."""
    blocking = sum(1 for finding in findings if finding.blocking)
    return ValidationReport(
        schema_version=2,
        source="local",
        packet_version=1,
        packet_kind="specialist",
        mode="first",
        review_intent="implementation-discovery",
        review_driver=None,
        review_origin=None,
        reason="review requested",
        repo="supertest-ai/supertest",
        pr_number=1648,
        target_id=None,
        target_type="pr",
        branch=None,
        base_sha=None,
        branch_base_sha=None,
        review_tree_sha=None,
        head_sha=head_sha,
        output_dir="packet",
        status="complete",
        verdict="changes-requested" if blocking else "approve",
        errors=[],
        warnings=[],
        missing_results=[],
        malformed_results=[],
        findings=list(findings),
        finding_count=len(findings),
        blocking_count=blocking,
        dismissed_findings=[],
        dismissal_count=0,
        valid=not blocking,
    )


def write_manifest(manifest: PacketManifest) -> None:
    """Write *manifest* into the packet directory it names."""
    path = Path(manifest.output_dir) / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(exclude_unset=True))


def follow_up_result(answer: FollowUpAnswer) -> str:
    """A follow-up reviewer's result file."""
    return answer.model_dump_json()
