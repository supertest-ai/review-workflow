from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from click.testing import CliRunner
from conftest import LEDGER_ROOT_FOR, recorded_finding, validation_report
from pytest_git_guard import GitSandbox, GitSandboxFactory
from review_workflow import cli, local_approval, local_run, run_artifact

if TYPE_CHECKING:
    import pytest
    from review_workflow.classify import ReviewVerdict


def _make_repo(tmp_path: Path, name: str) -> tuple[GitSandbox, GitSandbox, str, str, str]:
    factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    origin = factory.create(f"{name}-origin")
    origin.write("README.md", "base\n")
    base_sha = origin.commit("base")

    repo = factory.clone(origin, name)
    repo.run("checkout", "-b", "feature")
    repo.write("app.py", "x = 1\n")
    head_sha = repo.commit("feature")
    tree_sha = repo.run("rev-parse", f"{head_sha}^{{tree}}").stdout.strip()
    return origin, repo, base_sha, head_sha, tree_sha


def _persist_run(
    ledger_root: Path,
    *,
    base_sha: str,
    head_sha: str,
    tree_sha: str | None,
    pr_number: int | None = 48,
    verdict: ReviewVerdict | None = "approve",
    status: Literal["complete", "incomplete", "no_review"] = "complete",
    completed_at: str = "2026-12-04T10:00:00Z",
    run_id: str | None = None,
) -> Path:
    findings = ()
    if verdict == "changes-requested":
        findings = (recorded_finding("security", "app.py", severity="high", title="Blocker"),)
    summary = validation_report(*findings, head_sha=head_sha)
    summary.pr_number = pr_number
    summary.target_type = "pr" if pr_number is not None else "branch"
    summary.target_id = None if pr_number is not None else f"branch-feature-{base_sha[:12]}"
    summary.branch = "feature"
    summary.base_sha = base_sha
    summary.branch_base_sha = base_sha
    summary.review_tree_sha = tree_sha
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
    written = run_artifact.persist_review_run(
        artifact,
        packet_dir=ledger_root.parent / f"packet-{artifact.run_id}",
        ledger_root=ledger_root,
    )
    return run_artifact.ledger_artifact_path(written, ledger_root)


def test_check_approval_finds_an_approval_recorded_in_a_sibling_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_artifact, "ledger_root_for", LEDGER_ROOT_FOR)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    _origin, repo, base_sha, head_sha, tree_sha = _make_repo(tmp_path, "sibling")

    sibling_path = tmp_path / "sibling-wt"
    repo.run("worktree", "add", "-b", "review-branch", str(sibling_path), head_sha)
    artifact_path = _persist_run(
        LEDGER_ROOT_FOR(sibling_path),
        base_sha=base_sha,
        head_sha=head_sha,
        tree_sha=tree_sha,
        pr_number=48,
    )

    monkeypatch.chdir(repo.path)
    monkeypatch.setattr(
        local_run,
        "fetch_pr_refs",
        lambda pr, repo=None: local_run.PrRefs(
            head_sha=head_sha, base_ref="main", base_sha=base_sha
        ),
    )

    res = CliRunner().invoke(cli.main, ["local", "check-approval", "--pr", "48", "--json"])

    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["approved"] is True
    assert data["tree_sha"] == tree_sha
    assert data["base_sha"] == base_sha
    assert Path(data["artifact_path"]).resolve() == artifact_path.resolve()


def test_check_approval_accepts_no_review_approval_and_respects_newer_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _origin, repo, base_sha, head_sha, tree_sha = _make_repo(tmp_path, "verdicts")
    monkeypatch.chdir(repo.path)

    _persist_run(
        run_artifact.ledger_root_for(repo.path),
        base_sha=base_sha,
        head_sha=head_sha,
        tree_sha=tree_sha,
        status="no_review",
        completed_at="2026-12-04T10:00:00Z",
        run_id="approved-run",
    )
    ok = local_approval.check_local_approval(
        repo.path, base_sha=base_sha, tree_sha=tree_sha, head_sha=head_sha
    )
    assert ok.approved is True

    _persist_run(
        run_artifact.ledger_root_for(repo.path),
        base_sha=base_sha,
        head_sha=head_sha,
        tree_sha=tree_sha,
        verdict="changes-requested",
        status="complete",
        completed_at="2026-12-04T11:00:00Z",
        run_id="rejected-run",
    )
    rejected = local_approval.check_local_approval(
        repo.path, base_sha=base_sha, tree_sha=tree_sha, head_sha=head_sha
    )
    assert rejected.approved is False
    assert rejected.verdict == "changes-requested"


def test_security_symlinked_ledger_file_and_ancestor_dir_cannot_spoof_approval(
    tmp_path: Path,
) -> None:
    _origin, repo, base_sha, head_sha, tree_sha = _make_repo(tmp_path, "spoof-symlink")
    ledger_root = run_artifact.ledger_root_for(repo.path)

    forged = _persist_run(
        tmp_path / "outside-stage" / "runs",
        base_sha=base_sha,
        head_sha=head_sha,
        tree_sha=tree_sha,
        run_id="symlink-spoof",
    )
    target_dir = ledger_root / "pr-48" / tree_sha / "symlink-spoof"
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / run_artifact.PACKET_ARTIFACT_NAME).symlink_to(forged)

    assert (
        local_approval.check_local_approval(
            repo.path, base_sha=base_sha, tree_sha=tree_sha, head_sha=head_sha
        ).approved
        is False
    )

    # A symlinked directory inside the ledger, leading to a forged run, is rejected too.
    (target_dir / run_artifact.PACKET_ARTIFACT_NAME).unlink()
    (ledger_root / "pr-48" / tree_sha).rename(tmp_path / "moved-aside")
    (ledger_root / "pr-48" / tree_sha).symlink_to(forged.parent.parent)

    assert (
        local_approval.check_local_approval(
            repo.path, base_sha=base_sha, tree_sha=tree_sha, head_sha=head_sha
        ).approved
        is False
    )
