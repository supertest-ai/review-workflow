from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pytest
from conftest import LEDGER_ROOT_FOR, recorded_finding, review_decision, validation_report
from pytest_git_guard import GitSandboxFactory
from review_workflow import run_artifact
from review_workflow.local_packet import PriorFinding, PriorReviewContext, RejectedPrior
from review_workflow.local_summary import LocalSummary
from review_workflow.local_validate import ParsedSpecialistResult
from review_workflow.triage import TriageAudit

if TYPE_CHECKING:
    from review_workflow.classify import ReviewVerdict
    from review_workflow.local_validate import ValidationReport


def test_run_id_is_deterministic_for_same_normalized_result() -> None:
    finding = recorded_finding(
        "tests",
        "packages/review-workflow/src/review_workflow/run_artifact.py",
        title="Add direct tests",
        issue="The artifact module needs direct coverage.",
    )
    summary = validation_report(finding, head_sha="abc123")
    result = ParsedSpecialistResult(
        specialist="tests",
        status="findings",
        findings=[finding],
        result='{"cannot_review": null, "findings": []}',
        source_result_file="results/tests.json",
    )
    summary.specialist_results = {"tests": result}

    first = run_artifact.build_review_run(
        summary,
        publication_level="level_0_local",
        completed_at="2026-05-18T09:00:00Z",
    )
    rendered = LocalSummary(
        **summary.model_dump(exclude_unset=True),
        marker="local-summary",
        markdown="rendered markdown is not part of the run identity",
    )
    second = run_artifact.build_review_run(
        rendered,
        publication_level="level_2_github_pr",
        published_to_github=True,
        completed_at="2026-05-18T10:00:00Z",
    )
    changed = summary.model_copy()
    changed_result = result.model_copy()
    changed_result.result = "Different evidence"
    changed.specialist_results = {"tests": changed_result}
    changed_run = run_artifact.build_review_run(changed, publication_level="level_0_local")

    assert changed_run.run_id != first.run_id
    assert first.run_id == second.run_id
    assert first.counts.by_priority == {finding.priority: 1}
    assert first.counts.by_specialist_status == {"findings": 1}


def test_ledger_artifact_path_sanitizes_pr_head_and_run_id(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger"
    summary = validation_report(head_sha=str(tmp_path / "outside"))
    summary.target_id = "../branch/id"
    summary.target_type = "branch"
    summary.branch = "branch/id"
    artifact = run_artifact.build_review_run(
        summary, publication_level=run_artifact.LOCAL_PUBLICATION_LEVEL
    )
    artifact.run_id = "../run/id"
    written = run_artifact.persist_review_run(
        artifact, packet_dir=tmp_path / "packet", ledger_root=ledger
    )

    path = run_artifact.ledger_artifact_path(written, ledger)
    assert path.resolve().is_relative_to(ledger.resolve())
    assert json.loads(path.read_text())["run_id"] == artifact.run_id
    selected = run_artifact.latest_artifact_for_target(branch="branch/id", ledger_root=ledger)
    assert selected is not None
    assert selected.head_sha == artifact.head_sha


def test_build_review_run_records_expected_specialists_without_results() -> None:
    summary = validation_report(head_sha="abc123")
    summary.status = "incomplete"
    summary.verdict = None
    summary.specialists = ["tests", "runtime"]
    summary.missing_results = ["results/tests.json", "results/runtime.json"]
    artifact = run_artifact.build_review_run(
        summary,
        publication_level="level_0_local",
        completed_at="2026-05-18T09:00:00Z",
    )

    assert artifact.counts.specialist_count == 2
    assert artifact.counts.missing_result_count == 2
    assert artifact.counts.by_specialist_status == {"not_run": 2}
    assert {item.name for item in artifact.specialists} == {"tests", "runtime"}


def test_latest_artifact_lookup_selects_newest_valid_candidate(tmp_path) -> None:
    ledger_root = tmp_path / "runs"
    for run_id, completed_at in (
        ("older", "2026-05-18T09:00:00Z"),
        ("newest", "2026-05-18T10:00:00Z"),
    ):
        _write_artifact(
            ledger_root,
            pr_number=1673,
            head_sha="abc123",
            completed_at=completed_at,
            run_id=run_id,
        )
    malformed_path = (
        run_artifact.reviewed_oid_dir(1673, "abc123", ledger_root)
        / "malformed"
        / run_artifact.PACKET_ARTIFACT_NAME
    )
    malformed_path.parent.mkdir(parents=True)
    malformed_path.write_text("{")

    selected = run_artifact.latest_artifact_for_pr(
        pr_number=1673,
        ledger_root=ledger_root,
    )

    assert selected is not None
    assert selected.run_id == "newest"


def _write_artifact(
    ledger_root,
    *,
    head_sha: str,
    completed_at: str,
    target_id: str | None = None,
    branch: str | None = None,
    pr_number: int | None = None,
    verdict: ReviewVerdict | None = "approve",
    status: Literal["complete", "incomplete"] = "complete",
    run_id: str | None = None,
) -> None:
    """Write one real ledger artifact — no hand-built directories, so the test
    breaks if the layout the lookup reads ever changes. :code:`completed_at` is
    passed to the builder rather than carried in the summary, which ignores it,
    so a test can order two runs written in the same second."""
    summary = validation_report(head_sha=head_sha)
    summary.pr_number = pr_number
    summary.target_id = target_id
    summary.target_type = "branch" if target_id else "pr"
    summary.branch = branch
    summary.base_sha = target_id.rsplit("-", 1)[-1] if target_id else "base123"
    summary.status = status
    summary.verdict = verdict
    summary.valid = verdict == "approve"
    artifact = run_artifact.build_review_run(
        summary,
        publication_level=run_artifact.LOCAL_PUBLICATION_LEVEL,
        completed_at=completed_at,
    )
    if run_id is not None:
        artifact.run_id = run_id
    run_artifact.persist_review_run(
        artifact,
        packet_dir=ledger_root.parent / f"packet-{head_sha}",
        ledger_root=ledger_root,
    )


def test_the_branch_lookup_does_not_reach_a_sibling_branch(tmp_path: Path) -> None:
    ledger = tmp_path / "runs"
    _write_artifact(
        ledger,
        target_id="branch-my-feature-wip-000000000000",
        branch="my-feature-wip",
        head_sha="elsewhere",
        completed_at="2026-05-19T08:00:00+00:00",
    )

    assert (
        run_artifact.latest_artifact_for_target(
            ledger_root=ledger,
            branch="my-feature",
        )
        is None
    )


@pytest.mark.parametrize("branches", [(None,), ("my-feature", "my-feature")])
def test_cross_base_lookup_rejects_missing_identity_or_tied_passes(
    tmp_path: Path, branches: tuple[str | None, ...]
) -> None:
    ledger = tmp_path / "runs"
    for index, branch in enumerate(branches):
        _write_artifact(
            ledger,
            target_id=f"branch-my-feature-base{index}",
            branch=branch,
            head_sha=f"reviewed{index}",
            completed_at="2026-05-19T08:00:00+00:00",
        )

    assert (
        run_artifact.latest_artifact_for_target(
            ledger_root=ledger,
            branch="my-feature",
        )
        is None
    )


@pytest.mark.parametrize(
    ("older_verdict", "newer_verdict"),
    [("changes-requested", "approve"), ("approve", "changes-requested")],
)
def test_cross_base_lookup_uses_the_latest_verdict_on_the_exact_branch(
    tmp_path: Path, older_verdict: ReviewVerdict, newer_verdict: ReviewVerdict
) -> None:
    ledger = tmp_path / "runs"
    for head, verdict, completed in (
        ("latest", newer_verdict, "2026-05-19T07:00:00-02:00"),
        ("earlier", older_verdict, "2026-05-19T08:00:00+00:00"),
    ):
        _write_artifact(
            ledger,
            target_id="branch-my-feature-old-base",
            branch="my-feature",
            head_sha=head,
            verdict=verdict,
            completed_at=completed,
        )

    prior = run_artifact.latest_artifact_for_target(
        ledger_root=ledger,
        branch="my-feature",
    )

    assert prior is not None
    assert prior.head_sha == "latest"
    assert prior.approved == (newer_verdict == "approve")


def test_a_run_that_reached_no_verdict_is_not_the_convergence_baseline(tmp_path: Path) -> None:
    """A finalize that lost a specialist result is still recorded, with a null
    verdict."""
    ledger = tmp_path / "runs"
    _write_artifact(
        ledger,
        target_id="branch-my-feature-000000000000",
        branch="my-feature",
        head_sha="reviewed1",
        completed_at="2026-09-17T08:00:00+00:00",
    )
    _write_artifact(
        ledger,
        target_id="branch-my-feature-000000000000",
        branch="my-feature",
        head_sha="broken1",
        completed_at="2026-09-17T09:00:00+00:00",
        verdict=None,
        status="incomplete",
    )

    found = run_artifact.latest_artifact_for_target(
        branch="my-feature",
        ledger_root=ledger,
    )

    assert found is not None
    assert found.head_sha == "reviewed1"


def test_a_pr_run_that_reached_no_verdict_is_not_the_convergence_baseline(
    tmp_path: Path,
) -> None:
    """The pull request lookup answers the same question from the same ledger,
    so a broken attempt must not shadow the reviewed head there either."""
    ledger = tmp_path / "runs"
    _write_artifact(
        ledger,
        pr_number=4242,
        head_sha="reviewed1",
        completed_at="2026-09-17T08:00:00+00:00",
        verdict="changes-requested",
    )
    _write_artifact(
        ledger,
        pr_number=4242,
        head_sha="broken1",
        completed_at="2026-09-17T09:00:00+00:00",
        verdict=None,
        status="incomplete",
    )

    found = run_artifact.latest_artifact_for_pr(pr_number=4242, ledger_root=ledger)

    assert found is not None
    assert found.head_sha == "reviewed1"


def test_a_recorded_run_carries_its_triage_and_head_commit(tmp_path: Path, monkeypatch) -> None:
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("review-run-head")
    repo.write("README.md", "reviewed\n")
    head = repo.commit("base")
    monkeypatch.chdir(repo.path)
    packet_dir = tmp_path / "packet"
    packet_dir.mkdir()
    triage = TriageAudit(
        candidates=["tests", "economy"],
        engaged=["tests"],
        skipped=["economy"],
        reasons={"tests": "changed tests", "economy": "no cost change"},
    )
    (packet_dir / "review-triage.json").write_text(triage.model_dump_json(exclude_unset=True))

    artifact = run_artifact.write_review_run(
        packet_dir=packet_dir,
        summary=validation_report(head_sha=head),
        publication_level="level_0_local",
        ledger_root=tmp_path / "ledger",
    )

    assert artifact.triage == triage
    author = repo.run("log", "-1", "--format=%ae%n%aI", head).stdout.split()
    head_commit = artifact.head_commit
    assert head_commit is not None
    assert head_commit.author_email == author[0]
    assert datetime.fromisoformat(head_commit.authored_at) == datetime.fromisoformat(author[1])


def test_a_recorded_run_is_handed_to_the_uploader_as_one_review_runs_object(
    tmp_path: Path,
) -> None:
    received = tmp_path / "received"
    uploader = tmp_path / "uploader.sh"
    uploader.write_text(
        f'#!/usr/bin/env bash\nprintf \'%s\' "$1" > {received}.suffix\ncp "$2" {received}.tmp && rm "$2" && mv {received}.tmp {received}.json\n'
    )
    uploader.chmod(0o755)
    artifact = run_artifact.build_review_run(
        validation_report(), publication_level="level_0_local", completed_at="2026-09-17T12:00:00Z"
    )

    run_artifact.publish_review_run(artifact, uploader=uploader, prefix="audit-events")

    deadline = time.monotonic() + 30
    while not (received.with_suffix(".json").exists()) and time.monotonic() < deadline:
        time.sleep(0.05)
    suffix = Path(f"{received}.suffix").read_text()
    assert suffix.startswith("audit-events/2026-09-17/")
    assert suffix.endswith(f"{artifact.run_id}.json")
    assert json.loads(Path(f"{received}.json").read_text()) == artifact.model_dump(
        mode="json", exclude_unset=True
    )


_FINDING = recorded_finding("coherence", title="Comment names a removed path")


def _recorded_run(ledger_root: Path, head_sha: str) -> run_artifact.ReviewRun:
    summary = validation_report(_FINDING, head_sha=head_sha)
    summary.target_id = "branch-demo-abc"
    summary.target_type = "branch"
    summary.branch = "demo"
    artifact = run_artifact.build_review_run(
        summary, publication_level=run_artifact.LOCAL_PUBLICATION_LEVEL
    )
    return run_artifact.persist_review_run(
        artifact, packet_dir=ledger_root.parent, ledger_root=ledger_root
    )


def test_a_run_recorded_in_one_worktree_is_the_baseline_in_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("shared-ledger")
    repo.write("README.md", "base\n")
    repo.commit("base")
    other_worktree = tmp_path / "other-worktree"
    repo.run("worktree", "add", "-b", "other", str(other_worktree))

    recorded = _recorded_run(LEDGER_ROOT_FOR(other_worktree), "head1")
    found = run_artifact.latest_artifact_for_target(
        branch="demo", ledger_root=LEDGER_ROOT_FOR(repo.path)
    )

    assert found is not None
    assert found.run_id == recorded.run_id


def test_a_github_actions_job_keeps_its_ledger_in_the_runner_temp_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path / "runner-temp"))

    assert LEDGER_ROOT_FOR(tmp_path / "checkout").is_relative_to(tmp_path / "runner-temp")


def test_a_disposition_recorded_after_a_run_reaches_the_next_lookup(tmp_path: Path) -> None:
    """A finding is answered after its run finished, so the record cannot ride
    in the run itself. The next round reads the head through the ledger
    lookups, so the answer has to surface there."""

    ledger_root = tmp_path / "runs"
    recorded = _recorded_run(ledger_root, "head1")

    run_artifact.record_disposition(
        ledger_artifact_path=run_artifact.ledger_artifact_path(recorded, ledger_root),
        finding_id=_FINDING.id,
        reason="editing it selects the frontend production deploy lanes",
        finding=_FINDING,
    )
    found = run_artifact.latest_artifact_for_target(branch="demo", ledger_root=ledger_root)

    assert found is not None
    assert [item.id for item in found.dispositions] == [_FINDING.id]
    assert "production deploy lanes" in found.dispositions[0].rationale


def test_answering_the_same_finding_twice_keeps_the_later_reason(tmp_path: Path) -> None:
    ledger_root = tmp_path / "runs"
    recorded = _recorded_run(ledger_root, "head1")
    ledger_artifact_path = run_artifact.ledger_artifact_path(recorded, ledger_root)

    for reason in ("first reason", "second reason"):
        run_artifact.record_disposition(
            ledger_artifact_path=ledger_artifact_path,
            finding_id=_FINDING.id,
            reason=reason,
            finding=_FINDING,
        )

    dispositions = run_artifact.load_dispositions(
        run_artifact.reviewed_oid_dir_for(ledger_artifact_path)
    )
    assert [item.rationale for item in dispositions] == ["second reason"]


def test_the_run_report_carries_why_a_pass_could_not_converge(tmp_path: Path) -> None:
    packet_dir = tmp_path / "run"
    packet_dir.mkdir()
    decision = review_decision("first")
    decision.baseline_miss_cause = "anchor_orphaned"
    decision.rejected_prior = RejectedPrior(
        run_id="run1",
        head_sha="old123",
        verdict="approve",
        completed_at="2026-09-17T08:00:00Z",
    )
    (packet_dir / "review-decision.json").write_text(decision.model_dump_json(exclude_unset=True))

    artifact = run_artifact.write_review_run(
        packet_dir=packet_dir,
        summary=_branch_report(),
        publication_level=run_artifact.LOCAL_PUBLICATION_LEVEL,
        ledger_root=tmp_path / "runs",
    )

    convergence = artifact.convergence
    assert convergence is not None
    assert convergence.baseline_miss_cause == "anchor_orphaned"
    assert convergence.rejected_prior == decision.rejected_prior


def _branch_report() -> ValidationReport:
    summary = validation_report(head_sha="new123")
    summary.target_id = "branch-demo-abc"
    return summary


def _carried(finding_id: str, disposition: Literal["open", "declined"]) -> PriorFinding:
    return PriorFinding(
        id=finding_id,
        specialist="tests",
        priority="P2",
        file="src/app.py",
        line=1,
        title="Review finding",
        issue="Review issue.",
        blocking=True,
        disposition=disposition,
    )


@pytest.mark.parametrize("trigger", [None, "threshold_files"])
def test_the_run_report_counts_what_a_converging_pass_carried_in(
    tmp_path: Path, trigger: Literal["threshold_files"] | None
) -> None:
    packet_dir = tmp_path / "run"
    packet_dir.mkdir()
    declined = _carried("b", "declined")
    declined.rationale = "answered"
    decision = review_decision("escalated", specialists=("tests",))
    decision.escalation_trigger = trigger
    decision.prior_review_context = PriorReviewContext(
        run_id="run1",
        head_sha="old123",
        review_tree_sha=None,
        verdict="changes-requested",
        completed_at="2026-09-17T08:00:00Z",
        findings=[_carried("a", "open"), declined],
    )
    (packet_dir / "review-decision.json").write_text(decision.model_dump_json(exclude_unset=True))

    ledger_root = tmp_path / "runs"
    summary = _branch_report()
    summary.target_type = "branch"
    summary.branch = "demo"
    artifact = run_artifact.write_review_run(
        packet_dir=packet_dir,
        summary=summary,
        publication_level=run_artifact.LOCAL_PUBLICATION_LEVEL,
        ledger_root=ledger_root,
    )

    convergence = artifact.convergence
    assert convergence is not None
    assert convergence.prior_head_sha == "old123"
    assert convergence.carried_finding_count == 2
    assert convergence.carried_declined_count == 1
    assert convergence.baseline_miss_cause is None
    assert convergence.escalation_trigger == trigger

    if trigger is None:
        ledger_path = run_artifact.ledger_artifact_path(artifact, ledger_root)
        base_payload = json.loads(ledger_path.read_text())
        for prior_version in (5, 6):
            payload = json.loads(json.dumps(base_payload))
            payload["schema_version"] = prior_version
            payload.pop("usage", None)
            if prior_version == 5:
                payload["convergence"].pop("escalation_trigger", None)
            ledger_path.write_text(json.dumps(payload))
            found = run_artifact.latest_artifact_for_target(branch="demo", ledger_root=ledger_root)
            assert found is not None
            assert found.run_id == artifact.run_id


def test_usage_rides_into_review_run_without_changing_run_id(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "runs"
    fresh_packet = tmp_path / "fresh"
    cached_packet = tmp_path / "cached"
    fresh_packet.mkdir()
    cached_packet.mkdir()

    run_artifact.record_usage(
        fresh_packet,
        {
            "triage": run_artifact.CallUsage(
                driver="claude",
                model="claude-sonnet",
                effort="low",
                tokens=run_artifact.TokenUsage(input=100, output=40, cache_read=250),
                cost_usd=0.0125,
                duration_s=1.25,
                quota_block=False,
            ),
            "tests": run_artifact.CallUsage(
                driver="claude",
                model="claude-opus",
                effort="high",
                tokens=run_artifact.TokenUsage(input=500, output=120, cache_read=None),
                cost_usd=0.045,
                duration_s=4.5,
                quota_block=False,
            ),
            "security": run_artifact.CallUsage(
                driver="claude",
                model="claude-opus",
                effort="high",
                tokens=run_artifact.TokenUsage(input=None, output=None, cache_read=None),
                cost_usd=None,
                duration_s=0.0,
                quota_block=True,
            ),
        },
    )

    summary = _branch_report()
    fresh_run = run_artifact.write_review_run(
        packet_dir=fresh_packet,
        summary=summary,
        publication_level=run_artifact.LOCAL_PUBLICATION_LEVEL,
        ledger_root=ledger,
    )
    cached_run = run_artifact.write_review_run(
        packet_dir=cached_packet,
        summary=summary,
        publication_level=run_artifact.LOCAL_PUBLICATION_LEVEL,
        ledger_root=tmp_path / "cached-runs",
    )

    assert fresh_run.run_id == cached_run.run_id
    assert set(fresh_run.usage) == {"triage", "tests", "security"}
    assert cached_run.usage == {}

    fresh_json = json.loads((fresh_packet / run_artifact.PACKET_ARTIFACT_NAME).read_text())
    cached_json = json.loads((cached_packet / run_artifact.PACKET_ARTIFACT_NAME).read_text())
    assert "usage" in fresh_json
    assert "usage" not in cached_json


def test_refinalize_with_saved_summary_from_cache_records_no_spend_and_preserves_ledger_usage(
    tmp_path: Path,
) -> None:
    shared_ledger = tmp_path / "shared-runs"
    fresh_packet = tmp_path / "fresh"
    fresh_packet.mkdir()
    run_artifact.record_usage(
        fresh_packet,
        {
            "tests": run_artifact.CallUsage(
                driver="antigravity",
                model="gemini-4-neon",
                effort="high",
                tokens=run_artifact.TokenUsage(input=900, output=100, cache_read=0),
                cost_usd=None,
                duration_s=2.5,
                quota_block=False,
            )
        },
    )
    summary = _branch_report()
    fresh_run = run_artifact.write_review_run(
        packet_dir=fresh_packet,
        summary=summary,
        publication_level=run_artifact.LOCAL_PUBLICATION_LEVEL,
        ledger_root=shared_ledger,
    )
    saved = summary.model_copy(update={"review_run": fresh_run})

    # Constraint: moon caches local-summary.json but not usage.json, so a cache hit restores the summary alone.
    restored_packet = tmp_path / "restored"
    restored_packet.mkdir()
    restored_run = run_artifact.write_review_run(
        packet_dir=restored_packet,
        summary=summary,
        publication_level=run_artifact.GITHUB_PR_PUBLICATION_LEVEL,
        published_to_github=True,
        ledger_root=shared_ledger,
        saved_summary=saved,
    )

    assert restored_run.run_id == fresh_run.run_id
    assert restored_run.usage == {}
    assert "usage" not in json.loads(
        (restored_packet / run_artifact.PACKET_ARTIFACT_NAME).read_text()
    )
    ledger_json = json.loads(
        run_artifact.ledger_artifact_path(restored_run, shared_ledger).read_text()
    )
    assert ledger_json["published_to_github"] is True
    assert set(ledger_json["usage"]) == {"tests"}
