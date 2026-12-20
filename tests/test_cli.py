from __future__ import annotations

import errno
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
from datetime import datetime, timedelta
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, assert_never, cast

import click
import pytest
from click.testing import CliRunner, Result
from conftest import (
    NO_ISSUES,
    PINNED_DRIVER_BIN,
    TriageVerdict,
    claude_print_output,
    convergence_answer,
    finding,
    follow_up_context,
    follow_up_result,
    packet_manifest,
    pr_payload,
    recorded_finding,
    review_context,
    review_decision,
    specialist_answer,
    triage_answer,
    validation_report,
    write_manifest,
)
from pytest_git_guard import GitSandbox, GitSandboxFactory
from review_workflow import (
    clarity,
    classify,
    cli,
    diff_findings,
    driver_quota,
    extract_result,
    follow_up,
    ladder,
    local_packet,
    local_summary,
    local_validate,
    run_artifact,
)
from review_workflow import prompt as prompt_module
from review_workflow.classify import (
    ReviewChangedFile,
    ReviewDecision,
)
from review_workflow.routing import (
    LocalConvergenceRouting,
    specialist_of,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pytest import MonkeyPatch
    from review_workflow.local_packet import PriorFinding


def _checkout(
    tmp_path: Path, monkeypatch: MonkeyPatch, *, branch: str = "codex/local-only"
) -> GitSandbox:
    """Chdir into a real checkout of *branch*, one commit on from origin/main."""
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("checkout")
    repo.write("README.md", "base\n")
    repo.run("update-ref", "refs/remotes/origin/main", repo.commit("chore: base"))
    repo.run("checkout", "--quiet", "-b", branch)
    repo.write("README.md", "reviewed\n")
    repo.commit("feat: the reviewed change")
    monkeypatch.chdir(repo.path)
    return repo


def _head(repo: GitSandbox) -> str:
    return repo.run("rev-parse", "HEAD").stdout.strip()


def _orphan(repo: GitSandbox) -> str:
    """A reviewed head a rebase replaced: on a base this history no longer has."""
    tree = repo.run("rev-parse", "HEAD^{tree}").stdout.strip()
    old_base = repo.run("commit-tree", tree, "-m", "chore: main before the rebase").stdout.strip()
    return repo.run("commit-tree", tree, "-p", old_base, "-m", "feat: rebased away").stdout.strip()


def _converging_branch(
    tmp_path: Path, monkeypatch: MonkeyPatch, *, changed: str
) -> tuple[GitSandbox, str, str]:
    """A checkout whose last reviewed commit is followed by one that changes *changed*.

    Returns the checkout, the reviewed commit and the head.
    """
    repo = _checkout(tmp_path, monkeypatch)
    prior = _head(repo)
    repo.write(changed, "new\n")
    return repo, prior, repo.commit("test: cover convergence")


@pytest.fixture(scope="module")
def packet_pr_history(tmp_path_factory):
    factory = GitSandboxFactory(tmp_path_factory.mktemp("packet-pr-history"))
    seed = factory.create("seed")
    seed.write("AGENTS.md", "Review the supplied behavior.\n")
    seed.write("app.py", "value = 1\n")
    seed.write("tests/test_value.py", "value = 1\n")
    base = seed.commit("base")
    seed.run("switch", "-c", "feature")

    @cache
    def history(with_config: bool, changed: str) -> tuple[GitSandbox, str, str]:
        repo = factory.clone(seed, f"history-{with_config}-{Path(changed).stem}")
        if with_config:
            repo.write(
                ".review-workflow.toml",
                '[local_convergence]\nfull_specialists = ["runtime", "tests"]\n'
                'default_specialists = ["runtime"]\n',
            )
        repo.write("app.py", "value = 2\n")
        prior = repo.commit("feat: supplied feature")
        repo.write(changed, "value = 3\n")
        head = repo.commit("fix: address review")
        repo.run("update-ref", "refs/heads/main", base)
        repo.run("update-ref", "refs/pull/1648/head", head)
        return repo, prior, head

    return factory, base, history


@pytest.fixture
def packet_pr(tmp_path, monkeypatch, packet_pr_history, request):
    factory, base, history = packet_pr_history
    with_config, changed = getattr(request, "param", (True, "app.py"))
    prepared, prior, head = history(with_config, changed)
    repo = factory.clone(prepared, tmp_path.name)
    monkeypatch.chdir(repo.path)
    data = {
        "issues/1648/comments": [],
        "pulls/1648/comments": [],
        "pulls/1648/reviews": [],
        "pulls/1648/commits": [
            {"sha": sha, "commit": {"message": message, "committer": {"date": date}}}
            for sha, message, date in (
                (prior, "feat: supplied feature", "2026-01-01T09:00:00Z"),
                (head, "fix: address review", "2026-01-01T11:00:00Z"),
            )
        ],
        "pulls/1648/files": [{"filename": changed, "status": "modified", "additions": 1}],
    }
    threads = []
    requests = []

    def github(args: list[str], **kwargs: object) -> str:
        requests.append(args)
        if ".head.sha" in args:
            return head
        if args[:2] == ["pr", "view"]:
            return json.dumps(
                {
                    "title": "Supplied PR title",
                    "body": "Supplied description",
                    "baseRefName": "main",
                    "baseRefOid": base,
                    "headRefName": "feature",
                    "headRefOid": head,
                }
            )
        endpoint = args[1].removeprefix("repos/example/project/")
        if endpoint == "graphql":
            return json.dumps(
                {"data": {"repository": {"pullRequest": {"reviewThreads": {"nodes": threads}}}}}
            )
        if endpoint == "pulls/1648":
            return json.dumps(
                {
                    "title": "Supplied PR title",
                    "body": "Supplied description",
                    "base": {"ref": "main", "sha": base},
                    "head": {"ref": "feature", "sha": head},
                }
            )
        if endpoint.endswith("/statuses"):
            return "[]"
        if endpoint.startswith("compare/"):
            return json.dumps({"files": data["pulls/1648/files"]})
        return json.dumps(data[endpoint])

    for module in (cli, classify, follow_up):
        monkeypatch.setattr(module, "run_gh", github)
    return repo, base, prior, head, data, threads, requests


@pytest.mark.parametrize("case", ["first", "follow-up", "escalated", "approved"])
def test_pr_packet_contains_the_evidence_selected_from_github(
    tmp_path,
    monkeypatch,
    packet_pr,
    case: Literal["first", "follow-up", "escalated", "approved"],
) -> None:
    _, _, prior, head, data, threads, requests = packet_pr
    match case:
        case "follow-up" | "escalated":
            data["issues/1648/comments"] = [
                {
                    "user": {"login": "github-actions[bot]"},
                    "created_at": "2026-01-01T10:00:00Z",
                    "body": "<!-- claude-review-summary -->\n<!-- claude-review-verdict: changes-requested -->",
                }
            ]
            data["pulls/1648/reviews"] = [
                {
                    "user": {"login": "github-actions[bot]"},
                    "commit_id": prior,
                    "submitted_at": "2026-01-01T10:00:00Z",
                    "body": "Claude review verdict: changes requested.",
                }
            ]
            threads.append(
                {
                    "id": "private-thread",
                    "isResolved": False,
                    "path": "app.py",
                    "line": 1,
                    "comments": {
                        "nodes": [
                            {
                                "author": {"login": "github-actions[bot]"},
                                "body": "Correct the supplied value",
                                "path": "app.py",
                                "line": 1,
                                "url": "https://example.test/thread",
                            }
                        ]
                    },
                }
            )
            if case == "escalated":
                monkeypatch.setattr(follow_up, "MAX_HEAD_EVIDENCE_CHARS", 1)
        case "approved":
            data["issues/1648/comments"] = [
                {
                    "author_association": "OWNER",
                    "created_at": "2026-01-01T12:00:00Z",
                    "body": f"<!-- review-workflow-local-summary -->\n<!-- review-workflow-local-head: {head} -->\n<!-- review-workflow-local-verdict: approve -->",
                }
            ]
        case "first":
            pass
        case _:
            assert_never(case)
    packet = tmp_path / "packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "local",
            "packet",
            "--repo",
            "example/project",
            "--pr",
            "1648",
            "--output-dir",
            str(packet),
        ],
    )
    assert result.exit_code == 0, result.output
    manifest = json.loads((packet / "manifest.json").read_text())
    assert manifest["head_sha"] == head
    # Clarity prompts carry no review context by design.
    prompts = [
        (packet / path).read_text()
        for path in manifest["prompt_paths"]
        if specialist_of(Path(path).stem) != "clarity"
    ]
    match case:
        case "approved":
            assert manifest["kind"] == "none"
            assert not prompts
            assert not any(args[:2] == ["pr", "diff"] for args in requests)
        case "follow-up":
            assert manifest["kind"] == "follow_up"
            [prompt] = prompts
            assert "Correct the supplied value" in prompt
            assert "value = 3" in prompt
            assert "private-thread" not in prompt
        case "first" | "escalated":
            assert manifest["kind"] == "specialist"
            assert manifest["mode"] == ("escalated" if case == "escalated" else "first")
            assert prompts
            for prompt in prompts:
                assert "Supplied PR title" in prompt
                assert "+value = 3" in prompt
                assert "Review the supplied behavior." in prompt
        case _:
            assert_never(case)


def _record_prior_run(
    tmp_path: Path,
    *,
    head_sha: str,
    pr_number: int | None = None,
    target_id: str | None = None,
    branch: str | None = None,
) -> None:
    """Record an approved run in the ledger under the current directory."""
    summary = validation_report(head_sha=head_sha)
    summary.pr_number = pr_number
    summary.target_id = target_id
    if branch is not None:
        summary.target_type = "branch"
        summary.branch = branch
    run_artifact.persist_review_run(
        run_artifact.build_review_run(
            summary,
            publication_level=run_artifact.LOCAL_PUBLICATION_LEVEL,
            completed_at="2026-01-01T10:00:00Z",
        ),
        packet_dir=tmp_path / "prior-packet",
        ledger_root=cli._ledger_root(),
    )


@pytest.mark.parametrize(
    "packet_pr", [(True, "app.py"), (False, "app.py"), (True, "tests/test_value.py")], indirect=True
)
def test_pr_packet_converges_from_persisted_evidence_using_reviewed_policy(
    tmp_path, packet_pr
) -> None:
    repo, _, prior, head, data, _, _ = packet_pr
    _record_prior_run(tmp_path, pr_number=1648, head_sha=prior)
    repo.write(
        ".review-workflow.toml",
        "[local_convergence]\n[[local_convergence.rules]]\n"
        'name = "unreviewed policy"\npaths = ["**"]\nspecialists = []\n',
    )
    packet = tmp_path / "packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "local",
            "packet",
            "--repo",
            "example/project",
            "--pr",
            "1648",
            "--head",
            head,
            "--output-dir",
            str(packet),
        ],
    )
    assert result.exit_code == 0, result.output
    decision = json.loads((packet / "review-decision.json").read_text())
    assert decision["mode"] == "escalated"
    assert decision["base_sha"] == prior
    changed = data["pulls/1648/files"][0]["filename"]
    assert [item["filename"] for item in decision["files"]] == [changed]
    assert decision["specialists"]
    if changed.startswith("tests/"):
        assert decision["specialists"] == ["delta", "clarity"]
    manifest = json.loads((packet / "manifest.json").read_text())
    for path in manifest["prompt_paths"]:
        if specialist_of(Path(path).stem) == "clarity":
            continue
        prompt = (packet / path).read_text()
        assert prior in prompt
        assert "fix: address review" in prompt


@pytest.mark.usefixtures("stub_repository_rules")
def test_packet_build_writes_shared_packet_from_prepared_artifacts(tmp_path) -> None:
    decision = review_decision(
        "first", reason="no prior bot review found", specialists=("security",), head_sha="abc123"
    )
    context = review_context(decision)
    payload = pr_payload(title="Remote packet", body="Body", diff="diff --git a/x b/x\n+new\n")
    context_path = tmp_path / "review-context.json"
    decision_path = tmp_path / "review-decision.json"
    payload_path = tmp_path / "pr-payload.json"
    output_dir = tmp_path / "review-packet"
    context_path.write_text(context.model_dump_json(exclude_unset=True))
    decision_path.write_text(decision.model_dump_json(exclude_unset=True))
    payload_path.write_text(payload.model_dump_json())

    result = CliRunner().invoke(
        cli.main,
        [
            "packet",
            "build",
            "--context",
            str(context_path),
            "--decision",
            str(decision_path),
            "--pr-payload",
            str(payload_path),
            "--output-dir",
            str(output_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["kind"] == "specialist"
    [prompt_path] = manifest["prompt_paths"]
    prompt = (output_dir / prompt_path).read_text()
    assert "Remote packet" in prompt
    assert payload.diff in prompt
    assert (
        json.loads((output_dir / "review-decision.json").read_text())["specialists"]
        == decision.specialists
    )
    assert json.loads((output_dir / "pr-payload.json").read_text()) == payload.model_dump()


def test_local_changed_files_parses_renames_and_deletions(monkeypatch) -> None:
    def fake_run_git(args: list[str]) -> str:
        if args[:3] == ["diff", "--numstat", "--find-renames"]:
            return "2\t1\tpackages/review-workflow/src/{old_name.py => new_name.py}\n0\t7\told_name.py\n"
        if args[:3] == ["diff", "--name-status", "--find-renames"]:
            return "R100\told_name.py\tpackages/review-workflow/src/new_name.py\nD\told_name.py\n"
        raise RuntimeError(args)

    monkeypatch.setattr(cli.follow_up, "run_git", fake_run_git)

    files = cli._local_changed_files(base_sha="base123", reviewed_tree="tree123")

    assert files == (
        ReviewChangedFile(
            filename="packages/review-workflow/src/new_name.py",
            status="renamed",
            additions=2,
            deletions=1,
        ),
        ReviewChangedFile(
            filename="old_name.py",
            status="removed",
            additions=0,
            deletions=7,
        ),
    )


def test_local_changed_files_parses_unbraced_renames(monkeypatch) -> None:
    def fake_run_git(args: list[str]) -> str:
        if args[:3] == ["diff", "--numstat", "--find-renames"]:
            return "3\t4\told_name.py => new_name.py\n"
        if args[:3] == ["diff", "--name-status", "--find-renames"]:
            return "R100\told_name.py\tnew_name.py\n"
        raise RuntimeError(args)

    monkeypatch.setattr(cli.follow_up, "run_git", fake_run_git)

    files = cli._local_changed_files(base_sha="base123", reviewed_tree="tree123")

    assert files == (
        ReviewChangedFile(
            filename="new_name.py",
            status="renamed",
            additions=3,
            deletions=4,
        ),
    )


def test_local_changed_files_parses_braced_renames_when_old_path_has_arrow(
    monkeypatch,
) -> None:
    def fake_run_git(args: list[str]) -> str:
        if args[:3] == ["diff", "--numstat", "--find-renames"]:
            return "8\t1\tpackages/review-workflow/src/{old=>name.py => new_name.py}\n"
        if args[:3] == ["diff", "--name-status", "--find-renames"]:
            return "R100\tpackages/review-workflow/src/old=>name.py\tpackages/review-workflow/src/new_name.py\n"
        raise RuntimeError(args)

    monkeypatch.setattr(cli.follow_up, "run_git", fake_run_git)

    files = cli._local_changed_files(base_sha="base123", reviewed_tree="tree123")

    assert files == (
        ReviewChangedFile(
            filename="packages/review-workflow/src/new_name.py",
            status="renamed",
            additions=8,
            deletions=1,
        ),
    )


def test_local_changed_files_keeps_non_rename_arrow_paths(monkeypatch) -> None:
    def fake_run_git(args: list[str]) -> str:
        if args[:3] == ["diff", "--numstat", "--find-renames"]:
            return "5\t2\tpackages/review-workflow/src/foo=>bar.py\n"
        if args[:3] == ["diff", "--name-status", "--find-renames"]:
            return "M\tpackages/review-workflow/src/foo=>bar.py\n"
        raise RuntimeError(args)

    monkeypatch.setattr(cli.follow_up, "run_git", fake_run_git)

    files = cli._local_changed_files(base_sha="base123", reviewed_tree="tree123")

    assert files == (
        ReviewChangedFile(
            filename="packages/review-workflow/src/foo=>bar.py",
            status="modified",
            additions=5,
            deletions=2,
        ),
    )


@pytest.mark.usefixtures("stub_repository_rules", "fabricated_branch_base")
def test_local_packet_clears_generated_files_between_runs(monkeypatch, tmp_path) -> None:
    decisions = [
        ReviewDecision(
            mode="first",
            reason="no prior bot review found",
            specialists=("security",),
            prior_bot_inline_comments=0,
            prior_bot_pr_comments=0,
            latest_bot_verdict=None,
            latest_bot_activity=None,
            base_sha=None,
            head_sha="abc123",
            files=(ReviewChangedFile("src/app.py", "modified"),),
            commits_since_review=(),
        ),
        ReviewDecision(
            mode="no_review",
            reason="classifier skipped docs-only change",
            specialists=(),
            prior_bot_inline_comments=0,
            prior_bot_pr_comments=0,
            latest_bot_verdict=None,
            latest_bot_activity=None,
            base_sha=None,
            head_sha="abc123",
            files=(ReviewChangedFile("docs/example.md", "modified"),),
            commits_since_review=(),
        ),
    ]

    def fake_classify_review_from_github(
        repo: str,
        pr_number: int,
        head_sha: str,
        *,
        event_action: str,
        routing: LocalConvergenceRouting | None,
    ) -> ReviewDecision:
        return decisions.pop(0)

    def fake_run_gh(args: list[str]) -> str:
        if args[:1] == ["api"] and ".head.sha" in args:
            return "abc123\n"
        if args[:1] == ["api"]:
            return json.dumps(
                {
                    "title": "T",
                    "body": "B",
                    "base": {"ref": "main", "sha": "base-sha"},
                    "head": {"ref": "feature", "sha": "abc123"},
                }
            )
        raise AssertionError(args)

    monkeypatch.setattr(cli, "classify_review_from_github", fake_classify_review_from_github)
    monkeypatch.setattr(cli, "run_gh", fake_run_gh)
    monkeypatch.setattr(
        follow_up, "_pr_diff", lambda pr_number, repo, pr: "diff --git a/x b/x\n+new\n"
    )
    output_dir = tmp_path / "packet"

    first = CliRunner().invoke(
        cli.main,
        [
            "local",
            "packet",
            "--repo",
            "supertest-ai/supertest",
            "--pr",
            "1648",
            "--output-dir",
            str(output_dir),
        ],
    )
    assert first.exit_code == 0, first.output
    (output_dir / "results" / "security.json").write_text("stale result")
    (output_dir / "review-run.json").write_text('{"stale": true}')
    (output_dir / "usage.json").write_text('{"stale": true}')

    second = CliRunner().invoke(
        cli.main,
        [
            "local",
            "packet",
            "--repo",
            "supertest-ai/supertest",
            "--pr",
            "1648",
            "--output-dir",
            str(output_dir),
        ],
    )

    assert second.exit_code == 0, second.output
    assert json.loads((output_dir / "manifest.json").read_text())["kind"] == "none"
    assert not (output_dir / "prompts" / "security.md").exists()
    assert not (output_dir / "results" / "security.json").exists()
    assert not (output_dir / "pr-payload.json").exists()
    assert not (output_dir / "review-run.json").exists()
    assert not (output_dir / "usage.json").exists()


def test_local_summarize_cli_writes_outputs(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    packet_dir.mkdir()
    manifest = packet_manifest(
        packet_dir,
        kind="none",
        mode="no_review",
        pr_number=1648,
        head_sha="abc123",
        results_dir=str(packet_dir / "results"),
    )
    manifest.reason = "docs-only"
    manifest.prompts_dir = str(packet_dir / "prompts")
    write_manifest(manifest)
    json_output = packet_dir / "local-summary.json"
    markdown_output = packet_dir / "local-summary.md"

    result = CliRunner().invoke(
        cli.main,
        [
            "local",
            "summarize",
            "--packet-dir",
            str(packet_dir),
            "--json-output",
            str(json_output),
            "--markdown-output",
            str(markdown_output),
            "--format",
            "json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["verdict"] == "approve"
    assert json.loads(json_output.read_text())["status"] == "no_review"
    parsed_review = classify._latest_local_review_for_head(
        [
            {
                "body": markdown_output.read_text(),
                "author_association": "OWNER",
                "created_at": "2026-01-01",
            }
        ],
        "abc123",
    )
    assert parsed_review is not None
    assert parsed_review.verdict == "approve"


def test_local_validate_cli_rejects_invalid_packet(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    results_dir.mkdir(parents=True)
    manifest = packet_manifest(
        packet_dir,
        str(packet_dir / "prompts" / "follow-up.md"),
        kind="follow_up",
        mode="follow_up",
        pr_number=1648,
        head_sha="abc123",
        results_dir=str(results_dir),
    )
    manifest.reason = "prior review has blocking feedback"
    manifest.prompts_dir = str(packet_dir / "prompts")
    write_manifest(manifest)
    (packet_dir / "follow-up-context.json").write_text(
        json.dumps({"unresolved_threads": "T1", "thread_ids": {}})
    )
    (results_dir / "follow-up.json").write_text(
        follow_up_result(
            follow_up.FollowUpAnswer(
                verdict="approve",
                overall_assessment="Looks fixed.",
                resolved_item_ids=[],
                unresolved=[],
                needs_full_review=[],
            )
        )
    )

    result = CliRunner().invoke(
        cli.main,
        ["local", "validate", "--packet-dir", str(packet_dir)],
    )

    assert result.exit_code != 0, result.output
    report = json.loads(result.stdout)
    assert report["valid"] is False
    assert report["verdict"] is None


def test_local_finalize_records_complete_approval_run(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    prompts_dir = packet_dir / "prompts"
    results_dir.mkdir(parents=True)
    prompts_dir.mkdir()
    manifest = packet_manifest(
        packet_dir,
        str(prompts_dir / "tests.md"),
        kind="specialist",
        mode="escalated",
        review_intent="implementation-convergence",
        pr_number=1648,
        head_sha="abc123",
        results_dir=str(results_dir),
    )
    manifest.reason = "test-only convergence"
    manifest.prompts_dir = str(prompts_dir)
    write_manifest(manifest)
    (results_dir / "tests.json").write_text(NO_ISSUES)
    validation_json = packet_dir / "local-validation.json"
    summary_json = packet_dir / "local-summary.json"
    summary_md = packet_dir / "local-summary.md"

    result = CliRunner().invoke(
        cli.main,
        [
            "local",
            "finalize",
            "--packet-dir",
            str(packet_dir),
            "--validation-json",
            str(validation_json),
            "--json-output",
            str(summary_json),
            "--markdown-output",
            str(summary_md),
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(validation_json.read_text())["valid"] is True
    summary = json.loads(summary_json.read_text())
    assert summary["verdict"] == "approve"
    assert summary["blocking_count"] == 0
    artifact = json.loads((packet_dir / "review-run.json").read_text())
    assert artifact["head_sha"] == "abc123"
    assert artifact["verdict"] == "approve"
    latest = run_artifact.latest_artifact_for_pr(pr_number=1648, ledger_root=cli._ledger_root())
    assert latest is not None
    assert latest.run_id == artifact["run_id"]
    parsed_review = classify._latest_local_review_for_head(
        [
            {
                "body": summary_md.read_text(),
                "author_association": "OWNER",
                "created_at": "2026-01-01",
            }
        ],
        "abc123",
    )
    assert parsed_review is not None
    assert parsed_review.verdict == summary["verdict"]


def test_local_finalize_records_complete_findings_run(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    prompts_dir = packet_dir / "prompts"
    results_dir.mkdir(parents=True)
    prompts_dir.mkdir()
    manifest = packet_manifest(
        packet_dir,
        str(prompts_dir / "tests.md"),
        kind="specialist",
        mode="escalated",
        review_intent="implementation-convergence",
        pr_number=1648,
        head_sha="abc123",
        results_dir=str(results_dir),
    )
    manifest.reason = "test-only convergence"
    manifest.prompts_dir = str(prompts_dir)
    write_manifest(manifest)
    (results_dir / "tests.json").write_text(
        convergence_answer(
            finding(
                "packages/review-workflow/tests/test_cli.py",
                12,
                "medium",
                "Add coverage for the new branch.",
                title="Missing assertion",
            )
        )
    )
    validation_json = packet_dir / "local-validation.json"
    summary_json = packet_dir / "local-summary.json"
    summary_md = packet_dir / "local-summary.md"

    result = CliRunner().invoke(
        cli.main,
        [
            "local",
            "finalize",
            "--packet-dir",
            str(packet_dir),
            "--validation-json",
            str(validation_json),
            "--json-output",
            str(summary_json),
            "--markdown-output",
            str(summary_md),
        ],
    )

    # A review that produced findings still RAN: exit 0. The verdict lives in
    # the packet, which is the only channel that carries it (#4146).
    assert result.exit_code == 0, result.output
    assert json.loads(validation_json.read_text())["status"] == "complete"
    summary = json.loads(summary_json.read_text())
    assert summary["verdict"] == "changes-requested"
    assert summary["blocking_count"] == 1
    artifact = json.loads((packet_dir / "review-run.json").read_text())
    assert artifact["head_sha"] == "abc123"
    assert artifact["verdict"] == "changes-requested"
    latest = run_artifact.latest_artifact_for_pr(pr_number=1648, ledger_root=cli._ledger_root())
    assert latest is not None
    assert latest.run_id == artifact["run_id"]
    parsed_review = classify._latest_local_review_for_head(
        [
            {
                "body": summary_md.read_text(),
                "author_association": "OWNER",
                "created_at": "2026-01-01",
            }
        ],
        "abc123",
    )
    assert parsed_review is not None
    assert parsed_review.verdict == summary["verdict"]


def test_local_finalize_dismisses_blocking_finding(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    prompts_dir = packet_dir / "prompts"
    results_dir.mkdir(parents=True)
    prompts_dir.mkdir()
    manifest = packet_manifest(
        packet_dir,
        str(prompts_dir / "tests.md"),
        kind="specialist",
        mode="escalated",
        review_intent="implementation-convergence",
        pr_number=1648,
        head_sha="abc123",
        results_dir=str(results_dir),
    )
    manifest.reason = "test-only convergence"
    manifest.prompts_dir = str(prompts_dir)
    write_manifest(manifest)
    (results_dir / "tests.json").write_text(
        convergence_answer(
            finding(
                "packages/review-workflow/tests/test_cli.py",
                12,
                "medium",
                "Add coverage for the new branch.",
                title="Missing assertion",
            )
        )
    )

    result = CliRunner().invoke(
        cli.main,
        [
            "local",
            "finalize",
            "--packet-dir",
            str(packet_dir),
            "--json-output",
            str(packet_dir / "local-summary.json"),
            "--markdown-output",
            str(packet_dir / "local-summary.md"),
            "--dismiss-finding",
            "tests:packages/review-workflow/tests/test_cli.py:12:1:operator disagrees",
        ],
    )

    assert result.exit_code == 0, result.output
    summary = json.loads((packet_dir / "local-summary.json").read_text())
    assert summary["verdict"] == "approve"
    assert summary["dismissal_count"] == 1
    artifact = json.loads((packet_dir / "review-run.json").read_text())
    assert artifact["counts"]["dismissal_count"] == 1


def _finalize_reported_finding(packet_dir: Path, reported: dict[str, Any]) -> dict[str, Any]:
    results_dir = packet_dir / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "behavior.json").write_text(
        json.dumps({"cannot_review": None, "findings": [reported]})
    )
    result = CliRunner().invoke(cli.main, ["local", "finalize", "--packet-dir", str(packet_dir)])
    assert result.exit_code == 0, result.output
    return json.loads((packet_dir / "local-summary.json").read_text())


def test_refinalizing_an_approval_keeps_its_bytes_and_review_order(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    timestamps = iter(["2026-01-12T10:00:00Z", "2026-01-12T11:00:00Z", "2026-01-12T12:00:00Z"])
    monkeypatch.setattr(run_artifact, "_now_utc", lambda: next(timestamps))
    approval = tmp_path / "approved"
    rejection = tmp_path / "rejected"
    for packet in (approval, rejection):
        write_manifest(packet_manifest(packet, "prompts/behavior.md"))

    advisory = finding("src/orders.py", 7, "low", "Rename this helper.").model_dump()
    blocker = finding("src/orders.py", 7, "medium", "This loses new orders.").model_dump()
    first = _finalize_reported_finding(approval, advisory)
    newer = _finalize_reported_finding(rejection, blocker)
    summary_bytes = (approval / "local-summary.json").read_bytes()
    repeated = _finalize_reported_finding(approval, advisory)

    assert first["verdict"] == "approve"
    assert newer["verdict"] == "changes-requested"
    assert repeated["review_run"]["completed_at"] == first["review_run"]["completed_at"]
    assert (approval / "local-summary.json").read_bytes() == summary_bytes
    latest = run_artifact.latest_artifact_for_pr(
        pr_number=first["pr_number"], ledger_root=cli._ledger_root()
    )
    assert latest is not None
    assert latest.run_id == newer["review_run"]["run_id"]


def test_refinalizing_a_restored_declined_packet_keeps_its_digest(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    timestamp = "2026-01-12T10:00:00Z"
    monkeypatch.setattr(run_artifact, "_now_utc", lambda: timestamp)
    packet = Path(".review/run")
    manifest = packet_manifest(packet, "prompts/behavior.md")
    manifest.review_tree_sha = "orders-tree"
    write_manifest(manifest)
    reported = finding("src/orders.py", 37, "medium", "Orders use the wrong date.").model_dump()
    run_artifact.record_usage(
        packet,
        {
            "behavior": run_artifact.CallUsage(
                driver="codex",
                model="codex-model",
                effort="high",
                tokens=run_artifact.TokenUsage(input=400, output=60, cache_read=200),
                cost_usd=None,
                duration_s=1.5,
                quota_block=False,
            )
        },
    )
    runner = CliRunner()
    initial = _finalize_reported_finding(packet, reported)
    assert "usage" not in initial["review_run"]
    assert set(json.loads((packet / run_artifact.PACKET_ARTIFACT_NAME).read_text())["usage"]) == {
        "behavior"
    }
    declined = runner.invoke(
        cli.main,
        [
            "local",
            "decline",
            "--packet-dir",
            str(packet),
            "--finding",
            initial["findings"][0]["id"],
            "--reason",
            "Orders use UTC.",
        ],
    )
    assert declined.exit_code == 0, declined.output
    approved = _finalize_reported_finding(packet, reported)
    assert approved["verdict"] == "approve"
    assert "usage" not in approved["review_run"]
    cache_meta = Path(__file__).resolve().parents[1] / "scripts/ci-review-cache-meta.sh"

    def digest() -> str:
        return subprocess.check_output(
            ["bash", str(cache_meta), "--packet-digest", str(packet)], text=True, timeout=30
        ).strip()

    original = digest()
    restored = tmp_path / "restored"
    shutil.copytree(
        packet,
        restored / packet,
        ignore=shutil.ignore_patterns("review-run.json", run_artifact.USAGE_ARTIFACT_NAME),
    )
    monkeypatch.chdir(restored)
    timestamp = "2026-01-12T11:00:00Z"
    result = runner.invoke(cli.main, ["local", "finalize", "--packet-dir", str(packet)])

    assert result.exit_code == 0, result.output
    summary = json.loads((packet / "local-summary.json").read_text())
    assert summary["verdict"] == "approve"
    assert summary["review_run"]["completed_at"] == approved["review_run"]["completed_at"]
    assert digest() == original


def test_convergence_on_a_different_merge_base_records_a_new_run(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    timestamps = iter(["2026-01-12T10:00:00Z", "2026-01-12T11:00:00Z"])
    monkeypatch.setattr(run_artifact, "_now_utc", lambda: next(timestamps))
    packet = Path("packet")
    manifest = packet_manifest(packet, "prompts/behavior.md", mode="escalated")
    manifest.base_sha = "prior-reviewed-tree"
    manifest.branch_base_sha = "original-merge-base"
    write_manifest(manifest)
    reported = finding("src/orders.py", 7, "low", "Rename this helper.").model_dump()
    reported.update(convergence="new", prior_finding_id=None, rebuttal=None)
    first = _finalize_reported_finding(packet, reported)["review_run"]
    manifest.branch_base_sha = "updated-merge-base"
    write_manifest(manifest)
    second = _finalize_reported_finding(packet, reported)["review_run"]

    assert first["run_id"] != second["run_id"]
    assert first["completed_at"] != second["completed_at"]


def test_failed_refinalize_invalidates_a_previously_approved_decline_snapshot(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    packet_dir = tmp_path / "packet"
    manifest = packet_manifest(packet_dir, "prompts/behavior.md")
    manifest.review_tree_sha = "reviewed-tree"
    write_manifest(manifest)
    reported = finding("src/orders.py", 37, "medium", "Orders use the wrong date.").model_dump()
    initial = _finalize_reported_finding(packet_dir, reported)
    [finding_id] = [item["id"] for item in initial["findings"]]
    runner = CliRunner()
    decline = runner.invoke(
        cli.main,
        [
            "local",
            "decline",
            "--packet-dir",
            str(packet_dir),
            "--finding",
            finding_id,
            "--reason",
            "The service uses UTC.",
        ],
    )
    assert decline.exit_code == 0, decline.output
    assert _finalize_reported_finding(packet_dir, reported)["verdict"] == "approve"
    artifact = run_artifact.ReviewRun.model_validate_json(
        (packet_dir / "review-run.json").read_text()
    )
    ledger = run_artifact.reviewed_oid_dir_for(
        run_artifact.ledger_artifact_path(artifact, cli._ledger_root())
    )
    dispositions = ledger / run_artifact.DISPOSITIONS_NAME
    original = dispositions.read_text()
    dispositions.write_text("{")

    final = runner.invoke(cli.main, ["local", "finalize", "--packet-dir", str(packet_dir)])
    validated_path = tmp_path / "validation.json"
    validated = runner.invoke(
        cli.main,
        [
            "local",
            "validate",
            "--packet-dir",
            str(packet_dir),
            "--json-output",
            str(validated_path),
        ],
    )
    posted_summary = cli.local_summary.summarize_packet(packet_dir)

    assert final.exit_code != 0, final.output
    assert (json.loads(validated_path.read_text())["verdict"], posted_summary.verdict) == (
        None,
        None,
    )
    assert validated.exit_code != 0, validated.output
    dispositions.write_text(original)
    assert _finalize_reported_finding(packet_dir, reported)["verdict"] == "approve"


def test_local_finalize_rejects_omitted_rebuttal_for_a_declined_finding(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    packet_dir = tmp_path / "packet"
    write_manifest(packet_manifest(packet_dir, "prompts/behavior.md", mode="escalated"))
    prior = _prior_finding(
        "behavior", "src/orders.py", 37, "Use the site's date", "The service uses UTC."
    )
    prior.priority = "P2"
    decision = _convergence_context([prior]).decision
    (packet_dir / "review-decision.json").write_text(decision.model_dump_json())
    reported = finding(prior.file, prior.line, "medium", "Orders use the wrong date.").model_dump()
    reported.update(convergence="new", prior_finding_id=prior.id)
    results_dir = packet_dir / "results"
    results_dir.mkdir()
    (results_dir / "behavior.json").write_text(
        json.dumps({"cannot_review": None, "findings": [reported]})
    )

    result = CliRunner().invoke(cli.main, ["local", "finalize", "--packet-dir", str(packet_dir)])

    validation = json.loads((packet_dir / "local-validation.json").read_text())
    assert validation["verdict"] is None
    assert result.exit_code != 0, result.output


@pytest.mark.parametrize(
    ("decline", "severity", "classification", "rebuttal", "verdict"),
    [
        ("current", "medium", "new", None, "approve"),
        ("carried", "medium", "new", None, "approve"),
        ("carried-unlinked", "medium", "new", None, "changes-requested"),
        ("carried-p1", "medium", "new", None, "changes-requested"),
        ("carried-p3", "medium", "new", None, "changes-requested"),
        ("same-tree-refinement", "low", "same-check-refinement", None, "changes-requested"),
        ("open-anchor-blocker", "low", "same-check-refinement", None, "changes-requested"),
        ("open-anchor-blocker", "medium", "new", None, "changes-requested"),
        (
            "carried",
            "medium",
            "new",
            "UTC midnight precedes this site's close.",
            "changes-requested",
        ),
        ("current", "high", "new", None, "changes-requested"),
        ("other-finding", "medium", "new", None, "changes-requested"),
        ("different-issue", "medium", "new", None, "changes-requested"),
        ("other-tree", "medium", "new", None, "changes-requested"),
        ("malformed", "medium", "new", None, None),
        ("blank-reason", "medium", "new", None, "changes-requested"),
        ("missing", "medium", "new", None, "changes-requested"),
        ("current", "medium", "regression", None, "changes-requested"),
        ("carried", "medium", "unresolved-prior", None, "changes-requested"),
    ],
)
def test_local_finalize_applies_recorded_declines(
    monkeypatch, tmp_path, decline, severity, classification, rebuttal, verdict
) -> None:
    monkeypatch.chdir(tmp_path)
    packet_dir = tmp_path / "packet"
    manifest = packet_manifest(packet_dir, "prompts/behavior.md", mode="escalated")
    manifest.review_tree_sha = "reviewed-tree"
    write_manifest(manifest)
    reason = "The orders service uses UTC throughout."
    reported = finding(
        "src/orders.py", 37, severity, "Orders after local midnight use the wrong date."
    ).model_dump()
    reported.update(convergence=classification, prior_finding_id=None, rebuttal=None)
    if decline.startswith("carried") or decline == "open-anchor-blocker":
        line = 37 if decline == "carried-unlinked" else 36
        prior = _prior_finding("behavior", "src/orders.py", line, "Use the site's date", reason)
        if decline == "carried-p3":
            prior.priority = "P3"
        else:
            prior.priority = "P1" if decline == "carried-p1" else "P2"
        prior_findings = [prior]
        if decline == "open-anchor-blocker":
            prior_findings.append(
                _prior_finding("runtime", "src/orders.py", 37, "Keep the date lookup atomic")
            )
            manifest.prompt_paths.append("prompts/runtime.md")
            write_manifest(manifest)
            (packet_dir / "results").mkdir(exist_ok=True)
            (packet_dir / "results" / "runtime.json").write_text(NO_ISSUES)
        decision = _convergence_context(prior_findings).decision
        (packet_dir / "review-decision.json").write_text(decision.model_dump_json())
        if decline != "carried-unlinked":
            reported["prior_finding_id"] = prior.id
    elif decline != "missing":
        previous_reported = reported.copy()
        if decline in {"other-finding", "same-tree-refinement"}:
            previous_reported["line"] = 38
        if decline == "same-tree-refinement":
            previous_reported["convergence"] = "new"
            previous_reported["severity"] = "medium"
            reported["rule"] = "Validate runtime behavior"
        previous = _finalize_reported_finding(packet_dir, previous_reported)
        [previous_finding] = previous["findings"]
        if decline == "same-tree-refinement":
            reported["prior_finding_id"] = previous_finding["id"]
        result = CliRunner().invoke(
            cli.main,
            [
                "local",
                "decline",
                "--packet-dir",
                str(packet_dir),
                "--finding",
                previous_finding["id"],
                "--reason",
                reason,
            ],
        )
        assert result.exit_code == 0, result.output
        if decline == "other-tree":
            manifest.review_tree_sha = "other-tree"
            write_manifest(manifest)
        if decline in {"malformed", "blank-reason"}:
            artifact = run_artifact.ReviewRun.model_validate_json(
                (packet_dir / "review-run.json").read_text()
            )
            ledger_path = run_artifact.ledger_artifact_path(artifact, cli._ledger_root())
            disposition_path = ledger_path.parent.parent / "dispositions.json"
            dispositions = json.loads(disposition_path.read_text())
            dispositions["dispositions"][0]["rationale"] = " "
            disposition_path.write_text("{" if decline == "malformed" else json.dumps(dispositions))
    if decline == "different-issue":
        reported["issue"] = "Orders before local midnight sometimes use tomorrow's date."
    if rebuttal is not None:
        reported["rebuttal"] = rebuttal

    if verdict is None:
        (packet_dir / "results" / "behavior.json").write_text(
            json.dumps({"cannot_review": None, "findings": [reported]})
        )
        result = CliRunner().invoke(
            cli.main, ["local", "finalize", "--packet-dir", str(packet_dir)]
        )
        validation = json.loads((packet_dir / "local-validation.json").read_text())
        assert validation["verdict"] is None
        assert result.exit_code != 0, result.output
        assert not (packet_dir / "local-summary.json").exists()
        return

    summary = _finalize_reported_finding(packet_dir, reported)

    assert summary["verdict"] == verdict
    [reviewed] = summary["findings"]
    assert reviewed["blocking"] is (verdict == "changes-requested")
    # CI revalidates the restored packet with no checkout-local ledger or
    # planning decision. The approval must travel with the packet's cache files.
    if verdict == "approve" or (decline == "open-anchor-blocker" and classification == "new"):
        (packet_dir / "review-decision.json").unlink(missing_ok=True)
        elsewhere = tmp_path / "ci"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        assert local_validate.validate_packet(packet_dir).verdict == verdict


@pytest.mark.parametrize(
    ("path", "intent", "classification", "expected_verdict", "severity", "in_diff"),
    [
        ("tests/test_orders.py", "implementation-convergence", "new", "approve", "low", True),
        ("src/orders.py", "implementation-convergence", "new", "changes-requested", "low", True),
        (
            "apps/platform/frontend/src/orders.test.ts",
            "implementation-convergence",
            "new",
            "changes-requested",
            "low",
            True,
        ),
        (
            "packages/supertest-shared/src/supertest_shared/models/test_plan.py",
            "implementation-convergence",
            "new",
            "changes-requested",
            "low",
            True,
        ),
        (
            "tests/test_orders.py",
            "implementation-convergence",
            "new",
            "changes-requested",
            "low",
            False,
        ),
        (
            "tests/test_orders.py",
            "implementation-convergence",
            "new",
            "changes-requested",
            "medium",
            True,
        ),
        (
            "tests/test_orders.py",
            "implementation-discovery",
            None,
            "changes-requested",
            "low",
            True,
        ),
        (
            "tests/test_orders.py",
            "implementation-convergence",
            "unresolved-prior",
            "changes-requested",
            "low",
            True,
        ),
        (
            "tests/test_orders.py",
            "implementation-convergence",
            "regression",
            "changes-requested",
            "low",
            True,
        ),
    ],
)
def test_local_finalize_calibrates_rule_findings_in_convergence(
    monkeypatch, tmp_path, path, intent, classification, expected_verdict, severity, in_diff
) -> None:
    monkeypatch.chdir(tmp_path)
    packet_dir = tmp_path / "packet"
    mode = "first" if intent == "implementation-discovery" else "escalated"
    write_manifest(
        packet_manifest(packet_dir, "prompts/behavior.md", review_intent=intent, mode=mode)
    )
    decision = local_packet.ReviewDecisionRecord.from_decision(
        ReviewDecision(
            mode=mode,
            reason="review fixture",
            specialists=("behavior",),
            prior_bot_inline_comments=0,
            prior_bot_pr_comments=0,
            latest_bot_verdict=None,
            latest_bot_activity=None,
            base_sha="old123",
            head_sha="abc123",
            review_intent=intent,
            files=(ReviewChangedFile(path if in_diff else "src/orders.py", "modified"),),
            commits_since_review=(),
        )
    )
    (packet_dir / "review-decision.json").write_text(decision.model_dump_json())
    reported = finding(
        path,
        37,
        severity,
        "An explicit check for the same contract would be easier to maintain.",
        rule="Check runtime behavior",
    ).model_dump()
    if classification is not None:
        reported.update(convergence=classification, prior_finding_id=None, rebuttal=None)

    summary = _finalize_reported_finding(packet_dir, reported)

    assert summary["verdict"] == expected_verdict
    [reviewed] = summary["findings"]
    assert reviewed["blocking"] is (expected_verdict == "changes-requested")


@pytest.mark.usefixtures("stub_repository_rules")
@pytest.mark.parametrize(
    ("condition", "classification", "issue", "rule", "expected_verdict"),
    [
        (
            "quantity < 1",
            "same-check-refinement",
            "Use quantity <= 0 for this integer quantity check.",
            "Prefer clear conditions",
            "approve",
        ),
        (
            "quantity <= 1",
            "regression",
            "The fix also rejects orders for exactly one item.",
            None,
            "changes-requested",
        ),
    ],
)
def test_local_finalize_distinguishes_a_refinement_from_a_regression_at_the_same_anchor(
    monkeypatch, tmp_path, condition, classification, issue, rule, expected_verdict
) -> None:
    monkeypatch.chdir(tmp_path)
    path = "src/orders.py"
    prior = _prior_finding("behavior", path, 357, "Reject nonpositive order quantities")
    context = _convergence_context([prior])
    context.decision.specialists = ["behavior"]
    context.decision.files[0].filename = path
    payload = pr_payload(
        diff=f'''diff --git a/{path} b/{path}
--- a/{path}
+++ b/{path}
@@ -355,6 +355,6 @@
-def order_total(quantity, price):
-    total = quantity * price
-    if quantity == 0:
-        raise ValueError("Order quantity cannot be zero")
-    return total
-# Totals are expressed in cents.
+def order_total(quantity: int, price: int) -> int:
+    """Calculate the total in cents."""
+    if {condition}:
+        raise ValueError("Order quantity must be positive")
+    return quantity * price
+
'''
    )
    packet_dir = tmp_path / "packet"
    local_packet.write_packet(
        context=context, decision=context.decision, pr_payload=payload, output_dir=packet_dir
    )
    reported = finding(path, 357, "low", issue, rule=rule).model_dump()
    reported.update(convergence=classification, prior_finding_id=prior.id, rebuttal=None)

    summary = _finalize_reported_finding(packet_dir, reported)

    assert summary["verdict"] == expected_verdict
    assert summary["review_run"]["convergence"]["carried_finding_count"] == 1
    [reviewed] = summary["findings"]
    assert reviewed["blocking"] is (expected_verdict == "changes-requested")


@pytest.mark.parametrize(
    ("prior_specialist", "prior_path", "prior_line", "severity"),
    [
        (None, "src/orders.py", 357, "low"),
        ("tests", "src/orders.py", 357, "low"),
        ("behavior", "src/orders.py", 357, "medium"),
        ("behavior", "src/orders.py", 357, "high"),
        ("behavior", "src/other.py", 357, "low"),
        ("behavior", "src/orders.py", 355, "low"),
    ],
)
def test_local_finalize_checks_the_evidence_for_a_refinement(
    monkeypatch, tmp_path, prior_specialist, prior_path, prior_line, severity
) -> None:
    monkeypatch.chdir(tmp_path)
    packet_dir = tmp_path / "packet"
    prompt_paths = ["prompts/behavior.md"]
    if prior_specialist and prior_specialist != "behavior":
        prompt_paths.append(f"prompts/{prior_specialist}.md")
        (packet_dir / "results").mkdir(parents=True, exist_ok=True)
        (packet_dir / "results" / f"{prior_specialist}.json").write_text(NO_ISSUES)
    write_manifest(packet_manifest(packet_dir, *prompt_paths, mode="escalated"))
    prior = _prior_finding(
        prior_specialist or "behavior", prior_path, prior_line, "Validate orders"
    )
    decision = _convergence_context([prior] if prior_specialist else []).decision
    (packet_dir / "review-decision.json").write_text(decision.model_dump_json())
    reported = finding(
        "src/orders.py",
        357 if prior_line == 357 else 380,
        severity,
        "The changed validation rejects valid orders.",
        rule="Validate runtime behavior",
    ).model_dump()
    reported.update(convergence="same-check-refinement", prior_finding_id=prior.id, rebuttal=None)

    summary = _finalize_reported_finding(packet_dir, reported)

    assert summary["verdict"] == "changes-requested"
    [reviewed] = summary["findings"]
    assert reviewed["blocking"] is True


@pytest.mark.parametrize(
    ("severity", "verdict"), [("low", "approve"), ("high", "changes-requested")]
)
@pytest.mark.parametrize("classification", ["new", "same-check-refinement"])
def test_local_finalize_treats_an_unsupported_refinement_as_new(
    monkeypatch, tmp_path, severity, verdict, classification
) -> None:
    monkeypatch.chdir(tmp_path)
    packet_dir = tmp_path / "packet"
    write_manifest(packet_manifest(packet_dir, "prompts/behavior.md", mode="escalated"))
    reported = finding(
        "src/orders.py", 37, severity, "Order validation misses nonpositive quantities."
    ).model_dump()
    reported.update(convergence=classification, prior_finding_id=None, rebuttal=None)

    summary = _finalize_reported_finding(packet_dir, reported)

    assert summary["verdict"] == verdict
    [reviewed] = summary["findings"]
    assert reviewed["blocking"] is (verdict == "changes-requested")


@pytest.mark.parametrize("classification", ["new", "same-check-refinement"])
def test_local_finalize_keeps_the_sixth_open_blocker_blocking(
    monkeypatch, tmp_path, classification
) -> None:
    monkeypatch.chdir(tmp_path)
    packet_dir = tmp_path / "packet"
    write_manifest(packet_manifest(packet_dir, "prompts/behavior.md", mode="escalated"))
    path = "tests/test_orders.py"
    prior = [
        _prior_finding("behavior", path, line, f"Broken check at {line}") for line in range(32, 38)
    ]
    decision = _convergence_context(prior).decision
    decision.files = [
        local_packet.ChangedFileRecord(
            filename=path,
            status="modified",
            additions=1,
            deletions=1,
            is_test=True,
        )
    ]
    (packet_dir / "review-decision.json").write_text(decision.model_dump_json())
    reported = finding(
        path,
        37,
        "low",
        "The assertion still tests the wrong behavior.",
        rule="Assert runtime behavior",
    ).model_dump()
    reported.update(
        convergence=classification,
        prior_finding_id=prior[4].id if classification == "same-check-refinement" else None,
        rebuttal=None,
    )

    summary = _finalize_reported_finding(packet_dir, reported)

    assert summary["verdict"] == "changes-requested"
    [reviewed] = summary["findings"]
    assert reviewed["blocking"] is True


@pytest.mark.parametrize("result_kind", ["absent", "unclassified", "malformed"])
def test_local_finalize_records_incomplete_evidence_without_a_summary(
    monkeypatch, tmp_path, result_kind
) -> None:
    monkeypatch.chdir(tmp_path)
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    prompts_dir.mkdir(parents=True)
    manifest = packet_manifest(
        packet_dir,
        str(prompts_dir / "tests.md"),
        kind="specialist",
        mode="escalated",
        review_intent="implementation-convergence",
        pr_number=1648,
        head_sha="abc123",
        results_dir=str(packet_dir / "results"),
    )
    manifest.reason = "missing reviewer output"
    manifest.prompts_dir = str(prompts_dir)
    write_manifest(manifest)
    if result_kind != "absent":
        results_dir = packet_dir / "results"
        results_dir.mkdir()
        reported = finding("tests/test_orders.py", 37, "low", "Repeat this check.").model_dump()
        if result_kind == "malformed":
            reported.update(convergence="advisory", prior_finding_id=None, rebuttal=None)
        (results_dir / "tests.json").write_text(
            json.dumps({"cannot_review": None, "findings": [reported]})
        )
    validation_json = packet_dir / "local-validation.json"

    result = CliRunner().invoke(
        cli.main,
        [
            "local",
            "finalize",
            "--packet-dir",
            str(packet_dir),
            "--validation-json",
            str(validation_json),
            "--json-output",
            str(packet_dir / "local-summary.json"),
            "--markdown-output",
            str(packet_dir / "local-summary.md"),
        ],
    )

    # Evidence-incomplete uses exit 11 so consumers can distinguish "review couldn't produce a verdict" from
    # Click's usage-error exit 2.
    assert result.exit_code != 0, result.output
    assert str(validation_json) in result.output
    report = json.loads(validation_json.read_text())
    assert report["status"] == "incomplete"
    assert report["missing_results" if result_kind == "absent" else "malformed_results"]
    # No verdict, so no summary: nothing renders this as a review.
    assert not (packet_dir / "local-summary.json").exists()
    assert not (packet_dir / "local-summary.md").exists()
    # ...but the attempt IS recorded, in the packet and the durable ledger.
    artifact = json.loads((packet_dir / "review-run.json").read_text())
    assert artifact["verdict"] is None
    assert artifact["valid"] is False
    assert artifact["status"] == "incomplete"
    recorded = run_artifact.ReviewRun.model_validate(artifact)
    assert run_artifact.ledger_artifact_path(recorded, cli._ledger_root()).exists()


def test_local_post_cli_posts_summary(monkeypatch, tmp_path) -> None:
    calls: list[list[str]] = []
    packet_dir = tmp_path / "packet"
    packet_dir.mkdir()
    manifest = packet_manifest(
        packet_dir,
        kind="none",
        mode="no_review",
        pr_number=1648,
        head_sha="abc123",
        results_dir=str(packet_dir / "results"),
    )
    manifest.reason = "docs-only"
    manifest.prompts_dir = str(packet_dir / "prompts")
    write_manifest(manifest)

    def fake_run_gh(args: list[str], **_: object) -> str:
        calls.append(args)
        if args[:3] == ["api", "--paginate", "--slurp"]:
            return "[[]]"
        return ""

    monkeypatch.setattr(cli.local_summary.github_pr.contract, "run_gh", fake_run_gh)

    result = CliRunner().invoke(
        cli.main,
        ["local", "post", "--packet-dir", str(packet_dir)],
    )

    assert result.exit_code == 0, result.output
    pr_comment_calls = [c for c in calls if len(c) >= 2 and c[0] == "pr" and c[1] == "comment"]
    assert pr_comment_calls
    assert pr_comment_calls[-1][2] == "1648"


def test_codex_local_review_rejects_unpushed_local_head(monkeypatch, tmp_path) -> None:
    head = _head(_checkout(tmp_path, monkeypatch))

    def fake_run_gh(args: list[str]) -> str:
        if args[:1] == ["api"] and ".head.sha" in args:
            return "remote1234567890\n"
        raise AssertionError(args)

    monkeypatch.setattr(cli, "run_gh", fake_run_gh)

    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--pr",
            "1648",
        ],
    )

    assert result.exit_code != 0
    assert f"local={head[:12]}" in result.output
    assert "pr=remote123456" in result.output


def test_codex_local_review_rejects_unstaged_tracked_changes(monkeypatch, tmp_path) -> None:
    repo = _checkout(tmp_path, monkeypatch)
    repo.write("README.md", "edited, not staged\n")
    monkeypatch.setattr(cli, "run_gh", lambda args: "supertest-ai/supertest")

    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
        ],
    )

    assert result.exit_code != 0
    assert "README.md" in result.output


def test_default_local_review_dir_creates_unique_runs_under_stable_scope(tmp_path) -> None:
    first = cli._default_local_review_dir(
        repo="supertest-ai/supertest",
        target="pr-1648",
        cwd=tmp_path,
        reviewed_oid="abcdef1234567890",
    )
    second = cli._default_local_review_dir(
        repo="supertest-ai/supertest",
        target="pr-1648",
        cwd=tmp_path,
        reviewed_oid="abcdef1234567890",
    )

    assert first != second
    assert first.parent == second.parent


@pytest.mark.usefixtures("fabricated_branch_base")
def test_local_packet_default_writes_generated_run_dir_and_latest(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def fake_classify_review_from_github(
        repo: str,
        pr_number: int,
        head_sha: str,
        *,
        event_action: str,
        routing: LocalConvergenceRouting | None,
    ) -> ReviewDecision:
        return ReviewDecision(
            mode="no_review",
            reason="covered",
            specialists=(),
            prior_bot_inline_comments=0,
            prior_bot_pr_comments=0,
            latest_bot_verdict=None,
            latest_bot_activity=None,
            base_sha=None,
            head_sha=head_sha,
            files=(),
            commits_since_review=(),
        )

    def fake_run_gh(args: list[str], **_: object) -> str:
        if args[:1] == ["api"] and ".head.sha" in args:
            return "abc123\n"
        raise AssertionError(args)

    monkeypatch.setattr(cli, "classify_review_from_github", fake_classify_review_from_github)
    monkeypatch.setattr(cli, "run_gh", fake_run_gh)

    result = CliRunner().invoke(
        cli.main,
        [
            "local",
            "packet",
            "--repo",
            "supertest-ai/supertest",
            "--pr",
            "1648",
        ],
    )

    assert result.exit_code == 0, result.output
    manifest = json.loads(result.output)
    output_dir = Path(manifest["output_dir"])
    assert output_dir.is_relative_to(tmp_path)
    assert (output_dir / "manifest.json").exists()
    assert (output_dir.parent.parent / "latest").read_text() == str(output_dir) + "\n"


def test_codex_local_review_noops_unchanged_branch_with_custom_base(monkeypatch, tmp_path) -> None:
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("unchanged")
    repo.write("README.md", "base\n")
    base = repo.commit("chore: a commit subject\n\nand the paragraph under it.")
    repo.run("update-ref", "refs/remotes/upstream/main", base)
    repo.run("checkout", "--quiet", "-b", "codex/local-only")
    monkeypatch.chdir(repo.path)

    monkeypatch.setattr(cli, "_current_branch_pr", lambda **_: None)

    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--base",
            "upstream/main",
            "--output-dir",
            str(packet_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    manifest = json.loads((packet_dir / "manifest.json").read_text())
    assert manifest["mode"] == "no_review"
    assert manifest["kind"] == "none"
    assert manifest["base_sha"] == base


@pytest.mark.usefixtures("stub_repository_rules")
def test_codex_local_review_uses_prior_branch_artifact_for_convergence(
    monkeypatch, tmp_path
) -> None:
    _, prior, _ = _converging_branch(
        tmp_path, monkeypatch, changed="packages/review-workflow/tests/test_cli.py"
    )
    prior_artifact = _approved_prior(prior)

    monkeypatch.setattr(cli, "_current_branch_pr", lambda **_: None)
    monkeypatch.setattr(
        cli.run_artifact,
        "latest_artifact_for_target",
        lambda **kwargs: prior_artifact,
    )
    monkeypatch.setattr(
        cli,
        "_run_codex_reviewers",
        _write_no_issues_for_all_reviewers,
    )
    # Triage is the default now; this test exercises convergence/baseline
    # logic, not triage, so neutralize the triage subprocess with a no-op.
    monkeypatch.setattr(cli, "_run_triage_step", lambda *, manifest, **_: manifest)

    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--driver",
            "codex",
            "--output-dir",
            str(packet_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    decision = json.loads((packet_dir / "review-decision.json").read_text())
    assert decision["mode"] == "escalated"
    assert decision["review_intent"] == "implementation-convergence"
    assert decision["base_sha"] == prior
    assert [item["filename"] for item in decision["files"]] == [
        "packages/review-workflow/tests/test_cli.py"
    ]
    assert decision["specialists"] == ["delta", "clarity"]


@pytest.mark.usefixtures("stub_repository_rules")
def test_local_review_without_an_output_dir_writes_a_packet(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    repo = _checkout(tmp_path, monkeypatch)
    tree = repo.run("rev-parse", "HEAD^{tree}").stdout.strip()

    monkeypatch.setattr(cli, "_current_branch_pr", lambda **_: None)
    monkeypatch.setattr(cli.run_artifact, "latest_artifact_for_target", lambda **_: None)
    monkeypatch.setattr(cli, "_run_codex_reviewers", _write_no_issues_for_all_reviewers)
    monkeypatch.setattr(cli, "_run_triage_step", lambda *, manifest, **_: manifest)

    result = CliRunner().invoke(
        cli.main,
        ["scripted", "local-review", "--repo", "supertest-ai/supertest", "--driver", "codex"],
    )

    assert result.exit_code == 0, result.output
    written = re.search(r" in (\S+) \(", result.output)
    assert written is not None, result.output
    packet_dir = Path(written.group(1))
    assert packet_dir.is_relative_to(tmp_path)
    assert json.loads((packet_dir / "manifest.json").read_text())["review_tree_sha"] == tree


def test_explicit_sha_reviews_reuse_the_branch_ledger(monkeypatch, tmp_path) -> None:
    repo, base = _base_with_rules(tmp_path, monkeypatch)
    repo.run("switch", "-c", "feature")
    repo.write("app.py", "value = 1\n")
    first_head = repo.commit("feat: reviewed feature")

    def reviewer(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            command, 0, stdout=claude_print_output(NO_ISSUES), stderr=""
        )

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(reviewer))

    def review(head: str, output: Path) -> dict[str, Any]:
        tree = repo.run("rev-parse", "HEAD^{tree}").stdout.strip()
        result = CliRunner().invoke(
            cli.main,
            [
                "scripted",
                "local-review",
                "--repo",
                "example/project",
                "--tree",
                tree,
                "--head",
                head,
                "--base",
                base,
                "--output-dir",
                str(output),
                "--driver",
                "claude",
                "--no-triage",
            ],
        )
        assert result.exit_code == 0, result.output
        return json.loads((output / "manifest.json").read_text())

    first = review(first_head, tmp_path / "first")
    repo.write("tests/test_value.py", "value = 2\n")
    second_head = repo.commit("test: cover reviewed feature")
    second = review(second_head, tmp_path / "second")
    assert second["target_id"] == first["target_id"]
    decision = json.loads((tmp_path / "second/review-decision.json").read_text())
    assert decision["base_sha"] == first["review_tree_sha"]
    assert [item["filename"] for item in decision["files"]] == ["tests/test_value.py"]
    assert decision["review_intent"] == "implementation-convergence"


@pytest.mark.usefixtures("stub_repository_rules")
def test_codex_local_review_ignores_failed_branch_artifact_as_baseline(
    monkeypatch, tmp_path
) -> None:
    _, prior, _ = _converging_branch(
        tmp_path, monkeypatch, changed="packages/review-workflow/src/review_workflow/cli.py"
    )
    prior_finding = recorded_finding(
        "runtime",
        "packages/review-workflow/src/review_workflow/cli.py",
        366,
        title="Do not approve from failed baseline",
        issue="Failed branch reviews must not become approval baselines.",
    )
    prior_artifact = run_artifact.LedgerEntry(
        run_id="prior-run",
        completed_at="2026-05-19T08:00:00+00:00",
        head_sha=prior,
        verdict="changes-requested",
        status="complete",
        valid=False,
        findings=(prior_finding,),
    )

    monkeypatch.setattr(cli, "_current_branch_pr", lambda **_: None)
    monkeypatch.setattr(
        cli.run_artifact,
        "latest_artifact_for_target",
        lambda **kwargs: prior_artifact,
    )
    monkeypatch.setattr(
        cli,
        "_run_codex_reviewers",
        _write_no_issues_for_all_reviewers,
    )
    # Triage is the default now; this test exercises convergence/baseline
    # logic, not triage, so neutralize the triage subprocess with a no-op.
    monkeypatch.setattr(cli, "_run_triage_step", lambda *, manifest, **_: manifest)

    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--driver",
            "codex",
            "--output-dir",
            str(packet_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    decision = json.loads((packet_dir / "review-decision.json").read_text())
    assert decision["mode"] == "escalated"
    assert decision["review_intent"] == "implementation-convergence"
    assert decision["base_sha"] == prior
    assert "runtime" in decision["specialists"]
    assert decision["prior_review_context"]["findings"][0]["id"] == prior_finding.id
    assert [item["filename"] for item in decision["files"]] == [
        "packages/review-workflow/src/review_workflow/cli.py"
    ]


def _write_no_issues_for_all_reviewers(**kwargs: object) -> int:
    manifest = cast("local_packet.PacketManifest", kwargs["manifest"])
    packet_dir = cast("Path", kwargs["packet_dir"])
    results_dir = packet_dir / Path(manifest.results_dir)
    for prompt_path_rel in manifest.prompt_paths:
        prompt_path = packet_dir / prompt_path_rel
        name = Path(str(prompt_path)).stem
        (results_dir / f"{name}.json").write_text(NO_ISSUES)
    return 0


def test_scripted_local_review_with_head_and_pr_uses_pr_packet(monkeypatch, tmp_path) -> None:
    repo = _checkout(tmp_path, monkeypatch)
    head = _head(repo)
    tree = repo.run("rev-parse", "HEAD^{tree}").stdout.strip()
    monkeypatch.setattr(cli, "run_gh", lambda args: head)

    def github(args: list[str]) -> object:
        endpoint = args[1]
        if endpoint.endswith("issues/1988/comments"):
            return [
                {
                    "author_association": "OWNER",
                    "created_at": "2026-05-15T10:00:00Z",
                    "body": f"<!-- review-workflow-local-summary -->\n<!-- review-workflow-local-head: {head} -->\n<!-- review-workflow-local-verdict: approve -->",
                }
            ]
        if endpoint.endswith("pulls/1988/commits"):
            return [
                {
                    "sha": head,
                    "commit": {
                        "message": "feat: reviewed change",
                        "committer": {"date": "2026-05-15T09:00:00Z"},
                    },
                }
            ]
        if endpoint.endswith(("/comments", "/reviews", "/statuses")):
            return []
        pytest.fail(f"Unexpected GitHub request: {args}")

    monkeypatch.setattr(classify, "_gh_json", github)
    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--pr",
            "1988",
            "--head",
            head,
            "--tree",
            tree,
            "--output-dir",
            str(packet_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    manifest = json.loads((packet_dir / "manifest.json").read_text())
    assert manifest["pr_number"] == 1988
    assert manifest["head_sha"] == head
    assert manifest["review_tree_sha"] == tree
    assert manifest["mode"] == "no_review"
    assert json.loads((packet_dir / "review-run.json").read_text())["verdict"] == "approve"


def test_codex_local_review_rejects_merged_branch_pr(monkeypatch, tmp_path) -> None:
    _checkout(tmp_path, monkeypatch, branch="codex/old")

    def fake_run_gh(args: list[str]) -> str:
        if "head=supertest-ai:codex/old" in args:
            return json.dumps(
                [
                    {
                        "number": 1727,
                        "state": "closed",
                        "merged_at": "2026-05-01",
                        "head": {"sha": "x"},
                    }
                ]
            )
        raise AssertionError(args)

    monkeypatch.setattr(cli, "run_gh", fake_run_gh)

    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
        ],
    )

    assert result.exit_code != 0
    assert "attached to merged PR #1727" in result.output


@pytest.mark.parametrize(
    ("pulls", "expected"),
    [
        ([], None),
        (
            [
                {"number": 9, "state": "closed", "merged_at": None, "head": {"sha": "new"}},
                {"number": 8, "state": "open", "merged_at": None, "head": {"sha": "old"}},
            ],
            {"number": 8, "state": "OPEN", "head_sha": "old"},
        ),
        (
            [{"number": 7, "state": "closed", "merged_at": "2026-10-01", "head": {"sha": "m"}}],
            {"number": 7, "state": "MERGED", "head_sha": "m"},
        ),
    ],
)
def test_current_branch_pr_prefers_the_open_pr(monkeypatch, pulls, expected) -> None:
    monkeypatch.setattr(cli, "run_gh", lambda args: json.dumps(pulls))

    assert cli._current_branch_pr(repo="supertest-ai/supertest", branch="codex/b") == expected


@pytest.fixture(params=["codex", "claude"])
def reviewer_driver(request):
    driver = request.param
    run = cli._run_codex_reviewers if driver == "codex" else cli._run_claude_reviewers
    return driver, partial(
        run,
        rung=ladder.Rung(driver, "test-model", "high"),
        light=ladder.Rung(driver, "light-model", "low"),
    )


@pytest.fixture(scope="module")
def reviewer_seed(tmp_path_factory):
    factory = GitSandboxFactory(tmp_path_factory.mktemp("reviewer-seed"))
    repo = factory.create("seed")
    repo.write("docs/rule.md", "reviewed\n")
    return factory, repo, repo.commit("base")


@pytest.fixture
def reviewer_packet(tmp_path, monkeypatch, reviewer_seed):
    factory, seed, head = reviewer_seed
    repo = factory.clone(seed, tmp_path.name)
    repo.write("docs/rule.md", "edited after the reviewed head\n")
    repo.write("local-secret.txt", "untracked\n")
    monkeypatch.chdir(repo.path)
    packet_dir = Path("packet")
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    for name in ("runtime", "tests"):
        (prompts_dir / f"{name}.md").write_text(f"Review {name}.")
    manifest = packet_manifest(
        packet_dir,
        *(str(path.relative_to(packet_dir)) for path in sorted(prompts_dir.iterdir())),
        head_sha=head,
    )
    return repo, packet_dir, manifest


def test_reviewers_read_the_reviewed_tree_and_collect_parallel_answers(
    monkeypatch, reviewer_driver, reviewer_packet
) -> None:
    driver, run = reviewer_driver
    repo, packet_dir, manifest = reviewer_packet
    rendezvous = threading.Barrier(2, timeout=30)
    seen = []
    answers = {
        "runtime": NO_ISSUES,
        "tests": specialist_answer(finding("example.py", 1, "low", "Missing coverage.")),
    }

    def reviewer_process(
        command: list[str], *, input: str, cwd: Path, **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        rendezvous.wait()
        seen.append(((cwd / "docs/rule.md").read_text(), (cwd / "local-secret.txt").exists()))
        assert "test-model" in command
        name = next(name for name in ("runtime", "tests") if f"Review {name}." in input)
        answer = answers[name]
        if driver == "codex":
            (cwd / command[command.index("--output-last-message") + 1]).write_text(answer)
        stdout = "driver chatter\n" if driver == "codex" else claude_print_output(answer)
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(reviewer_process))
    result = run(
        manifest=manifest,
        packet_dir=packet_dir,
        sequential=False,
        cwd=repo.path,
        **{f"{driver}_bin": "reviewer-test"},
    )

    assert result == 0
    assert seen == [("reviewed\n", False)] * 2
    for name in ("runtime", "tests"):
        assert json.loads((packet_dir / "results" / f"{name}.json").read_text()) == json.loads(
            answers[name]
        )
        stdout = "driver chatter\n" if driver == "codex" else claude_print_output(answers[name])
        assert (packet_dir / f"{driver}-logs" / f"{name}.stdout.log").read_text() == stdout


def test_reviewers_reject_a_real_tracked_file_mutation(
    monkeypatch, reviewer_driver, reviewer_packet
) -> None:
    driver, run = reviewer_driver
    repo, packet_dir, manifest = reviewer_packet

    def reviewer_process(
        command: list[str], *, cwd: Path, **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        repo.write("docs/rule.md", "reviewer changed the source\n")
        if driver == "codex":
            (cwd / command[command.index("--output-last-message") + 1]).write_text(NO_ISSUES)
        return subprocess.CompletedProcess(
            command, 0, stdout=claude_print_output(NO_ISSUES), stderr=""
        )

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(reviewer_process))
    result = run(
        manifest=manifest,
        packet_dir=packet_dir,
        sequential=True,
        cwd=repo.path,
        **{f"{driver}_bin": "reviewer-test"},
    )

    assert result != 0


def test_scripted_review_collects_a_verdict_without_a_pull_request(
    monkeypatch, tmp_path, reviewer_driver
) -> None:
    driver, _ = reviewer_driver
    repo, base = _base_with_rules(tmp_path, monkeypatch)
    repo.write("change.py", "changed = True\n")
    head = repo.commit("change to review")
    seen = []

    def reviewer_process(
        command: list[str], *, input: str, cwd: Path, **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        assert command[0] == "reviewer-test"
        if "You are the clarity reviewer" in input:
            if driver == "codex":
                (cwd / command[command.index("--output-last-message") + 1]).write_text(NO_ISSUES)
            return subprocess.CompletedProcess(
                command, 0, stdout=claude_print_output(NO_ISSUES), stderr=""
            )
        assert "test-model" in command
        assert "+changed = True" in input
        seen.append(command)
        if driver == "codex":
            (cwd / command[command.index("--output-last-message") + 1]).write_text(NO_ISSUES)
        return subprocess.CompletedProcess(
            command, 0, stdout=claude_print_output(NO_ISSUES), stderr=""
        )

    def unexpected_github(*args: object, **kwargs: object) -> str:
        pytest.fail("An explicit local head/base review must not fetch a pull request")

    monkeypatch.setattr(cli, "run_gh", unexpected_github)
    monkeypatch.setattr(cli.subprocess, "run", _git_passes(reviewer_process))
    ladder_file = tmp_path / "xdg-config" / "review-workflow" / "config.toml"
    ladder_file.parent.mkdir(parents=True)
    ladder_file.write_text(f'[models]\npreferred = ["{driver}:test-model"]\n')
    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--head",
            head,
            "--base",
            base,
            "--output-dir",
            str(packet_dir),
            "--no-triage",
            "--driver",
            driver,
            f"--{driver}-bin",
            "reviewer-test",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen
    summary = json.loads((packet_dir / "local-summary.json").read_text())
    assert summary["valid"] is True
    assert summary["verdict"] == "approve"
    artifact = json.loads((packet_dir / "review-run.json").read_text())
    assert artifact["head_sha"] == head
    assert artifact["verdict"] == "approve"
    assert artifact["review_model"] == "test-model"


def _base_with_rules(
    tmp_path: Path, monkeypatch: MonkeyPatch, rules: str = "Test rule.\n"
) -> tuple[GitSandbox, str]:
    """Chdir into a repository whose main carries :code:`rules` as its AGENTS.md; return main."""
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("repository-rules")
    repo.write("AGENTS.md", rules)
    base = repo.commit("base")
    repo.run("update-ref", "refs/remotes/origin/main", base)
    monkeypatch.chdir(repo.path)
    return repo, base


def _reviewed_head(tmp_path: Path) -> tuple[Path, str]:
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("reviewed-head")
    repo.write("README.md", "reviewed\n")
    return repo.path, repo.commit("base")


# ------------------------------------------------------------------ #
# triage CLI                                                          #
# ------------------------------------------------------------------ #


TRIAGE_SPECIALISTS = (
    "security",
    "behavior",
    "runtime",
    "schema",
    "tests",
    "economy",
    "architecture",
)


def _write_triage_packet(packet_dir: Path) -> None:
    """Write synthetic input for triage and reviewer dispatch."""

    packet_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir = packet_dir / "prompts"
    prompts_dir.mkdir(exist_ok=True)
    (packet_dir / "results").mkdir(exist_ok=True)

    specialists = list(TRIAGE_SPECIALISTS)
    prompt_paths: list[str] = []
    for specialist in specialists:
        path = prompts_dir / f"{specialist}.md"
        path.write_text(f"prompt body for {specialist}\n")
        # Relative, as local_packet.write_packet writes it — an absolute value
        # makes every consumer's join against packet_dir a no-op under test.
        prompt_paths.append(f"prompts/{specialist}.md")

    manifest = packet_manifest(
        packet_dir,
        *prompt_paths,
        kind="specialist",
        mode="first",
        review_intent="implementation-discovery",
        pr_number=1545,
        head_sha="abc123",
        results_dir="results",
    )
    manifest.reason = "no prior bot review found"
    manifest.review_tree_sha = "tree000"
    manifest.prompts_dir = "prompts"
    manifest.result_contract = "Write a JSON review result to the path paired with each prompt."
    write_manifest(manifest)
    decision = review_decision(
        "first",
        reason="no prior bot review found",
        specialists=tuple(specialists),
        head_sha="abc123",
        base_sha="base123",
    )
    decision.files = [
        local_packet.ChangedFileRecord(
            filename="apps/platform/backend/src/platform_backend/api/users.py",
            status="modified",
            additions=12,
            deletions=0,
            is_test=False,
        )
    ]
    (packet_dir / "review-context.json").write_text(
        review_context(decision, pr_number=1545).model_dump_json(exclude_unset=True)
    )
    (packet_dir / "review-decision.json").write_text(decision.model_dump_json(exclude_unset=True))
    (packet_dir / "pr-payload.json").write_text(
        pr_payload(
            title="Adjust user lookup",
            body="Fix a thing.",
            diff="diff --git a/x b/x\n@@ -1 +1 @@\n-old\n+new\n",
        ).model_dump_json()
    )


def _rewrite_triage_packet_selection(
    packet_dir: Path,
    *,
    mode: str,
    review_intent: str,
    specialists: tuple[str, ...],
) -> None:
    for specialist in specialists:
        prompt_file = packet_dir / "prompts" / f"{specialist}.md"
        if not prompt_file.exists():
            prompt_file.write_text(f"prompt body for {specialist}\n")
    for filename in ("manifest.json", "review-context.json", "review-decision.json"):
        path = packet_dir / filename
        payload = json.loads(path.read_text())
        payload["mode"] = mode
        payload["review_intent"] = review_intent
        match filename:
            case "manifest.json":
                payload["prompt_paths"] = [f"prompts/{specialist}.md" for specialist in specialists]
            case "review-context.json":
                payload["decision"]["mode"] = mode
                payload["decision"]["specialists"] = list(specialists)
            case "review-decision.json":
                payload["specialists"] = list(specialists)
            case _:
                assert_never(filename)
        path.write_text(json.dumps(payload))


@pytest.mark.usefixtures("stub_repository_rules")
def test_triage_prompt_cli_writes_prompt_to_packet(tmp_path: Path) -> None:
    packet_dir = tmp_path / "packet"
    _write_triage_packet(packet_dir)

    result = CliRunner().invoke(
        cli.main,
        ["triage", "prompt", "--packet-dir", str(packet_dir)],
    )
    assert result.exit_code == 0, result.output
    prompt_path = packet_dir / "triage-prompt.md"
    assert prompt_path.exists()
    body = prompt_path.read_text()
    # Every candidate specialist must be enumerated for the model.
    for specialist in TRIAGE_SPECIALISTS:
        assert specialist in body
    # The diff and PR title must reach the model.
    assert "Adjust user lookup" in body
    assert "+new" in body
    # The CLI prints the written path so callers can pipe it into a driver.
    assert str(prompt_path) in result.output


def test_triage_apply_cli_filters_specialists_and_writes_audit(tmp_path: Path) -> None:
    packet_dir = tmp_path / "packet"
    _write_triage_packet(packet_dir)
    result_path = packet_dir / "triage-result.json"
    engaged = ("behavior", "tests")
    result_path.write_text(
        triage_answer(
            {
                specialist: TriageVerdict(
                    engage=specialist in engaged,
                    reason="logic change in users.py"
                    if specialist in engaged
                    else "nothing in this lens",
                )
                for specialist in TRIAGE_SPECIALISTS
            }
        )
    )

    result = CliRunner().invoke(
        cli.main,
        [
            "triage",
            "apply",
            "--packet-dir",
            str(packet_dir),
            "--result",
            str(result_path),
        ],
    )
    assert result.exit_code == 0, result.output

    audit = json.loads((packet_dir / "review-triage.json").read_text())
    assert audit["engaged"] == list(engaged)
    assert sorted(audit["skipped"]) == sorted(
        specialist for specialist in TRIAGE_SPECIALISTS if specialist not in engaged
    )
    assert audit["reasons"]["behavior"] == "logic change in users.py"

    decision = json.loads((packet_dir / "review-decision.json").read_text())
    assert decision["specialists"]
    assert decision["triage"]["engaged"] == ["behavior", "tests"]

    manifest = json.loads((packet_dir / "manifest.json").read_text())
    engaged_prompts = [Path(p).stem for p in manifest["prompt_paths"]]
    assert engaged_prompts == ["behavior", "tests"]


def test_triage_apply_cli_rejects_unparseable_result(tmp_path: Path) -> None:
    packet_dir = tmp_path / "packet"
    _write_triage_packet(packet_dir)
    result_path = packet_dir / "triage-result.json"
    result_path.write_text("the model returned no JSON at all")
    decision_before = (packet_dir / "review-decision.json").read_bytes()
    manifest_before = (packet_dir / "manifest.json").read_bytes()

    result = CliRunner().invoke(
        cli.main,
        [
            "triage",
            "apply",
            "--packet-dir",
            str(packet_dir),
            "--result",
            str(result_path),
        ],
    )
    # An unparseable response must surface as a real failure, not a silent
    # no-op that would leave the packet in an inconsistent state.
    assert result.exit_code != 0
    assert not (packet_dir / "review-triage.json").exists()
    # Original manifest and decision must be untouched.
    assert (packet_dir / "review-decision.json").read_bytes() == decision_before
    assert (packet_dir / "manifest.json").read_bytes() == manifest_before


def test_triage_apply_cli_is_noop_for_non_specialist_packet(tmp_path: Path) -> None:
    packet_dir = tmp_path / "packet"
    packet_dir.mkdir()
    manifest = packet_manifest(
        packet_dir,
        kind="follow_up",
        mode="follow_up",
        review_intent="implementation-convergence",
        pr_number=1545,
        head_sha="abc123",
        results_dir=str(packet_dir / "results"),
    )
    manifest.reason = "small fix"
    manifest.review_tree_sha = "tree000"
    manifest.prompts_dir = str(packet_dir / "prompts")
    write_manifest(manifest)
    (packet_dir / "review-decision.json").write_text(
        review_decision("follow_up", reason="small fix", head_sha="abc123").model_dump_json(
            exclude_unset=True
        )
    )
    result_path = packet_dir / "triage-result.json"
    result_path.write_text(triage_answer({"security": TriageVerdict(engage=True, reason="x")}))

    result = CliRunner().invoke(
        cli.main,
        [
            "triage",
            "apply",
            "--packet-dir",
            str(packet_dir),
            "--result",
            str(result_path),
        ],
    )
    # Follow-up packets do not run the specialist pipeline, so triage has
    # nothing to filter and must not write a review-triage.json that would
    # mislead downstream consumers.
    assert result.exit_code == 0, result.output
    assert not (packet_dir / "review-triage.json").exists()


@pytest.fixture
def triage_packet(reviewer_seed, tmp_path, monkeypatch):
    factory, seed, _ = reviewer_seed
    repo = factory.clone(seed, tmp_path.name)
    monkeypatch.chdir(repo.path)
    packet_dir = repo.path / "packet"
    _write_triage_packet(packet_dir)
    return (
        repo,
        packet_dir,
        local_packet.PacketManifest.model_validate_json((packet_dir / "manifest.json").read_text()),
    )


@pytest.mark.parametrize("driver", ["codex", "claude"])
@pytest.mark.parametrize(
    "case",
    [
        "selected",
        "missing",
        "invalid",
        "failed",
        "mutated",
        "skipped",
        "skipped-with-owner",
        "stale",
        "follow-up",
    ],
)
@pytest.mark.usefixtures("stub_repository_rules")
def test_triage_dispatch_preserves_review_coverage(
    monkeypatch, triage_packet, driver, case
) -> None:
    repo, packet_dir, manifest = triage_packet
    original_prompts = manifest.prompt_paths[:]
    result_path = packet_dir / "triage-result.json"
    audit_path = packet_dir / "review-triage.json"
    if case == "stale":
        result_path.write_text(
            triage_answer({"security": TriageVerdict(engage=True, reason="old")})
        )
        audit_path.write_text(json.dumps({"engaged": ["security"]}))
    if case == "follow-up":
        manifest.kind = "follow_up"
    if case == "skipped-with-owner":
        decision_path = packet_dir / "review-decision.json"
        decision = local_packet.ReviewDecisionRecord.model_validate_json(decision_path.read_text())
        decision.prior_review_context = local_packet.PriorReviewContext(
            run_id="prior-run",
            head_sha="old123",
            review_tree_sha=None,
            verdict="changes-requested",
            completed_at="2026-12-16T00:00:00Z",
            findings=[_prior_finding("runtime", "src/app.py", 1, "Prior crash")],
        )
        decision_path.write_text(decision.model_dump_json(exclude_unset=True))
    launched = []

    def model(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        launched.append(command)
        if case == "stale":
            assert not result_path.exists()
            assert not audit_path.exists()
        if case == "mutated":
            repo.path.joinpath("docs/rule.md").write_text("Unreviewed mutation.\n")
        answer = triage_answer(
            {
                name: TriageVerdict(
                    engage=case not in {"skipped", "skipped-with-owner"}
                    and name in {"behavior", "tests"},
                    reason="supplied decision",
                )
                for name in TRIAGE_SPECIALISTS
            }
        )
        if case == "invalid":
            answer = "not a model result"
        if case in {"missing", "stale", "failed"}:
            answer = ""
        if driver == "codex" and answer:
            result_path.write_text(answer)
        return subprocess.CompletedProcess(
            command,
            1 if case == "failed" else 0,
            stdout=(
                claude_print_output(answer)
                if driver == "claude" and answer and case != "invalid"
                else answer
            ),
            stderr="synthetic driver failure" if case == "failed" else "",
        )

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(model))
    selected = cli._run_triage_step(
        manifest=manifest,
        rung=ladder.Rung(driver, "triage-model"),
        claude_bin="claude",
        codex_bin="codex",
        cwd=repo.path,
    )

    assert bool(launched) is (case != "follow-up")
    if case == "selected":
        assert [Path(path).stem for path in selected.prompt_paths] == ["behavior", "tests"]
        persisted = json.loads((packet_dir / "manifest.json").read_text())
        assert persisted["prompt_paths"] == selected.prompt_paths
        audit = json.loads(audit_path.read_text())
        assert audit["driver"] == driver
        assert audit["reasons"]["behavior"] == "supplied decision"
    else:
        assert selected.prompt_paths == original_prompts
        if case in {"skipped", "skipped-with-owner"}:
            assert json.loads(audit_path.read_text())["engaged"] == []
        else:
            assert not audit_path.exists()


@pytest.mark.parametrize(
    ("case", "specialists", "convergence", "flags", "triaged"),
    [
        ("default", ("behavior", "tests"), False, (), True),
        ("explicit", ("behavior", "tests"), False, ("--triage",), True),
        ("disabled", ("behavior", "tests"), False, ("--no-triage",), False),
        ("single-first", ("tests",), False, (), True),
        ("delta-convergence", ("delta",), True, (), False),
        ("multi-convergence", ("behavior", "tests"), True, (), True),
        ("ci", ("behavior", "tests"), False, (), True),
    ],
)
@pytest.mark.usefixtures("stub_repository_rules")
def test_local_review_dispatches_selected_specialists_and_records_provenance(
    monkeypatch, tmp_path, case, specialists, convergence, flags, triaged, quota_seed
) -> None:
    _stub_quota_review_environment(monkeypatch, tmp_path, quota_seed)
    if case == "ci":
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
    build_packet = cli._write_local_packet

    def selected_packet(**kwargs: Any) -> local_packet.PacketManifest:
        manifest = build_packet(**kwargs)
        packet_dir = Path(manifest.output_dir)
        _rewrite_triage_packet_selection(
            packet_dir,
            mode="escalated" if convergence else "first",
            review_intent="implementation-convergence"
            if convergence
            else "implementation-discovery",
            specialists=specialists,
        )
        return local_packet.PacketManifest.model_validate_json(
            (packet_dir / "manifest.json").read_text()
        )

    monkeypatch.setattr(cli, "_write_local_packet", selected_packet)
    reviewed = []
    triage_requests = []

    def model(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        prompt = kwargs["input"]
        reviewer = next((name for name in specialists if f"prompt body for {name}" in prompt), None)
        if reviewer is not None:
            reviewed.append(reviewer)
            answer = NO_ISSUES
        else:
            triage_requests.append(prompt)
            answer = triage_answer(
                {
                    name: TriageVerdict(engage=name == "tests", reason="supplied selection")
                    for name in TRIAGE_SPECIALISTS
                }
            )
        return subprocess.CompletedProcess(
            command, 0, stdout=claude_print_output(answer), stderr=""
        )

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(model))
    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--pr",
            "1648",
            "--output-dir",
            str(packet_dir),
            "--driver",
            "claude",
            *flags,
        ],
    )
    assert result.exit_code == 0, result.output
    assert bool(triage_requests) is triaged
    assert sorted(reviewed) == (["tests"] if triaged else sorted(specialists))
    artifact = json.loads((packet_dir / "review-run.json").read_text())
    assert artifact["verdict"] == "approve"
    assert artifact["review_driver"] == "claude"
    manifest = json.loads((packet_dir / "manifest.json").read_text())
    assert manifest["review_origin"] == ("ci" if case == "ci" else "local")
    if triaged:
        audit = json.loads((packet_dir / "review-triage.json").read_text())
        assert audit["engaged"] == ["tests"]
        assert audit["driver"] == "claude"
    elif case == "delta-convergence":
        audit = json.loads((packet_dir / "review-triage.json").read_text())
        assert audit["model_invoked"] is False
        assert audit["candidates"] == []


def test_triage_apply_falls_back_when_no_candidate_is_engaged_even_with_carried_owners(
    tmp_path: Path,
) -> None:
    packet_dir = tmp_path / "packet"
    _write_triage_packet(packet_dir)
    _rewrite_triage_packet_selection(
        packet_dir,
        mode="escalated",
        review_intent="implementation-convergence",
        specialists=("security", "behavior", "runtime"),
    )
    decision_path = packet_dir / "review-decision.json"
    decision = local_packet.ReviewDecisionRecord.model_validate_json(decision_path.read_text())
    decision.prior_review_context = local_packet.PriorReviewContext(
        run_id="prior-run",
        head_sha="old123",
        review_tree_sha=None,
        verdict="changes-requested",
        completed_at="2026-12-16T00:00:00Z",
        findings=[
            local_packet.PriorFinding(
                id="runtime:a.py:1:1",
                specialist="runtime",
                priority="P2",
                file="a.py",
                line=1,
                title="Crash",
                issue="Fails on empty input.",
                blocking=True,
                disposition="open",
            )
        ],
    )
    decision_path.write_text(decision.model_dump_json(exclude_unset=True))
    manifest_before = (packet_dir / "manifest.json").read_bytes()
    result_path = packet_dir / "triage-result.json"
    result_path.write_text(
        triage_answer(
            {
                "security": TriageVerdict(engage=False, reason="No auth changes."),
                "behavior": TriageVerdict(engage=False, reason="No logic changes."),
            }
        )
    )

    result = CliRunner().invoke(
        cli.main,
        ["triage", "apply", "--packet-dir", str(packet_dir), "--result", str(result_path)],
    )

    assert result.exit_code == 0, result.output
    assert (packet_dir / "manifest.json").read_bytes() == manifest_before
    audit = json.loads((packet_dir / "review-triage.json").read_text())
    assert audit["candidates"] == ["security", "behavior"]
    assert audit["engaged"] == []


def test_run_codex_reviewers_discards_logs_from_a_previous_run(monkeypatch, tmp_path) -> None:
    repo, head = _reviewed_head(tmp_path)
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    logs_dir = packet_dir / "codex-logs"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    logs_dir.mkdir()
    (prompts_dir / "tests.md").write_text("Review tests.")
    (logs_dir / "tests.last-message.md").write_text("Stale message from the previous run.")
    manifest = packet_manifest(
        packet_dir, str(prompts_dir / "tests.md"), head_sha=head, results_dir=str(results_dir)
    )

    def fake_run(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        raise OSError("codex: no such file")

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(fake_run))

    result = cli._run_codex_reviewers(
        manifest=manifest,
        packet_dir=tmp_path,
        codex_bin="codex",
        rung=ladder.Rung("codex", "codex-model"),
        light=ladder.Rung("codex", "codex-model"),
        sequential=True,
        cwd=repo,
    )

    assert result != 0
    assert not (logs_dir / "tests.last-message.md").exists()
    assert "codex: no such file" in (logs_dir / "tests.stderr.log").read_text()


@pytest.mark.parametrize("driver", ["codex", "claude"])
def test_a_reviewer_that_edits_the_reviewed_checkout_is_not_trusted(
    monkeypatch, tmp_path, driver: str
) -> None:
    repo, head = _reviewed_head(tmp_path)
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    (prompts_dir / "tests.md").write_text("Review tests.")
    manifest = packet_manifest(
        packet_dir, str(prompts_dir / "tests.md"), head_sha=head, results_dir=str(results_dir)
    )
    (packet_dir / "manifest.json").write_text(manifest.model_dump_json(exclude_unset=True))

    def reviewer_edits_checkout(
        command: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        (repo / "README.md").write_text("rewritten by a reviewer\n")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(reviewer_edits_checkout))
    rung = ladder.Rung(driver, "review-model")

    if driver == "codex":
        result = cli._run_codex_reviewers(
            manifest=manifest,
            packet_dir=tmp_path,
            sequential=True,
            cwd=repo,
            codex_bin="codex",
            rung=rung,
            light=rung,
        )
    else:
        result = cli._run_claude_reviewers(
            manifest=manifest,
            packet_dir=tmp_path,
            sequential=True,
            cwd=repo,
            claude_bin="claude",
            rung=rung,
            light=rung,
        )

    assert result == cli.EXIT_TRUST_VIOLATION


def _clarity_and_tests_packet(tmp_path: Path) -> tuple[Path, local_packet.PacketManifest]:
    repo, head = _reviewed_head(tmp_path)
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    for name in ("tests", "clarity--1"):
        (prompts_dir / f"{name}.md").write_text(f"Review {name}.")
    manifest = packet_manifest(
        packet_dir,
        str(prompts_dir / "tests.md"),
        str(prompts_dir / "clarity--1.md"),
        head_sha=head,
        results_dir=str(results_dir),
    )
    return repo, manifest


def test_clarity_runs_on_the_selected_driver_and_its_failure_does_not_fail_the_review(
    monkeypatch, tmp_path, reviewer_driver
) -> None:
    driver, run = reviewer_driver
    repo, manifest = _clarity_and_tests_packet(tmp_path)
    clarity_commands: list[list[str]] = []
    specialist_commands: list[list[str]] = []

    def reviewer(
        command: list[str], *, input: str, cwd: Path, **_: object
    ) -> subprocess.CompletedProcess[str]:
        if "Review clarity" in input:
            clarity_commands.append(command)
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="out of quota")
        specialist_commands.append(command)
        if driver == "codex":
            (cwd / command[command.index("--output-last-message") + 1]).write_text(NO_ISSUES)
        return subprocess.CompletedProcess(
            command, 0, stdout=claude_print_output(NO_ISSUES), stderr=""
        )

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(reviewer))

    result = run(
        manifest=manifest,
        packet_dir=tmp_path,
        sequential=True,
        cwd=repo,
        **{f"{driver}_bin": "reviewer-test"},
    )

    assert result == 0
    assert len(clarity_commands) == 1
    assert len(specialist_commands) == 1
    clarity_command = clarity_commands[0]
    specialist_command = specialist_commands[0]
    assert clarity_command[0] == "reviewer-test"

    def model_and_effort(command: list[str]) -> tuple[str, str]:
        if driver == "claude":
            effort = command[command.index("--effort") + 1]
        else:
            effort = next(
                arg.partition("=")[2]
                for arg in command
                if arg.startswith("model_reasoning_effort=")
            )
        return command[command.index("--model") + 1], effort

    assert model_and_effort(clarity_command) == ("light-model", "low")
    assert model_and_effort(specialist_command) == ("test-model", "high")


def test_codex_driver_bins_do_not_require_claude(monkeypatch) -> None:
    monkeypatch.delenv("HARNESS_AGENT_DRIVER", raising=False)
    pinned: list[str] = []

    def fake_pin(bin_name: str) -> str:
        pinned.append(bin_name)
        return f"/pinned/{bin_name}"

    monkeypatch.setattr(cli, "_pinned_driver_bin", fake_pin)

    claude_bin, codex_bin = cli._driver_bins("codex", claude_bin="claude", codex_bin="codex")

    assert pinned == ["codex"]
    assert codex_bin == "/pinned/codex"
    assert claude_bin == "claude"


def test_the_harness_driver_runs_no_clarity_reviewer(monkeypatch, tmp_path) -> None:
    repo, manifest = _clarity_and_tests_packet(tmp_path)
    monkeypatch.setenv("HARNESS_AGENT_DRIVER", "/driver")
    monkeypatch.setenv("HARNESS_MODEL_OPERATION_ID", "review-command")
    monkeypatch.setenv("HARNESS_MODEL_AUTHORITY_SHA256", "authority")
    monkeypatch.setenv("HARNESS_MODEL_USAGE_MANIFEST", str(tmp_path / "usage.json"))
    monkeypatch.setenv("HARNESS_MODEL_MAX_SESSIONS", "4")
    monkeypatch.setenv("HARNESS_MODEL_MAX_TOTAL_TOKENS", "400")
    monkeypatch.setenv("HARNESS_CODEX_MODEL", "harness-model")
    launched: list[str] = []

    def harness(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        launched.append(command[0])
        request = json.loads(Path(command[-1]).read_text())
        Path(request["result_path"]).write_text(NO_ISSUES)
        Path(request["last_message_path"]).write_text("reviewed")
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(harness))

    result = cli._run_codex_reviewers(
        manifest=manifest,
        packet_dir=tmp_path,
        codex_bin="codex",
        rung=ladder.Rung("codex", "codex-model"),
        light=ladder.Rung("codex", "codex-model"),
        sequential=True,
        cwd=repo,
    )

    assert result == 0
    assert launched == ["/driver"]


def test_run_claude_reviewers_discards_logs_from_a_previous_codex_run(
    monkeypatch, tmp_path
) -> None:
    repo, head = _reviewed_head(tmp_path)
    packet_dir = tmp_path / "packet"
    prompts_dir = packet_dir / "prompts"
    results_dir = packet_dir / "results"
    codex_logs = packet_dir / "codex-logs"
    prompts_dir.mkdir(parents=True)
    results_dir.mkdir()
    codex_logs.mkdir()
    (prompts_dir / "tests.md").write_text("Review tests.")
    (codex_logs / "tests.last-message.md").write_text("Stale Codex message from the previous run.")
    manifest = packet_manifest(
        packet_dir, str(prompts_dir / "tests.md"), head_sha=head, results_dir=str(results_dir)
    )
    (packet_dir / "manifest.json").write_text(manifest.model_dump_json(exclude_unset=True))

    def fake_run(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="claude: not found")

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(fake_run))

    result = cli._run_claude_reviewers(
        manifest=manifest,
        packet_dir=tmp_path,
        claude_bin="claude",
        rung=ladder.Rung("claude", "claude-model"),
        light=ladder.Rung("claude", "claude-model"),
        sequential=True,
        cwd=repo,
    )

    assert result != 0
    assert not (codex_logs / "tests.last-message.md").exists()
    report = local_validate.validate_packet(packet_dir)
    assert "Stale Codex message" not in report.errors[0].message
    assert "claude: not found" in report.errors[0].message


def test_scripted_local_review_reports_broken_tooling_not_a_verdict(monkeypatch, tmp_path) -> None:
    head = _head(_checkout(tmp_path, monkeypatch))

    def fake_run_gh(args: list[str]) -> str:
        if args[:1] == ["api"] and ".head.sha" in args:
            return f"{head}\n"
        raise AssertionError(args)

    def fake_write_local_packet(**kwargs: object) -> local_packet.PacketManifest:
        packet_dir = cast("Path", kwargs["output_dir"])
        prompts_dir = packet_dir / "prompts"
        results_dir = packet_dir / "results"
        prompts_dir.mkdir(parents=True)
        results_dir.mkdir()
        prompt_path = prompts_dir / "tests.md"
        prompt_path.write_text("Review tests.")
        manifest = packet_manifest(
            packet_dir,
            str(prompt_path),
            mode="escalated",
            review_intent="implementation-convergence",
            head_sha=head,
            results_dir=str(results_dir),
        )
        (packet_dir / "manifest.json").write_text(manifest.model_dump_json(exclude_unset=True))
        return manifest

    def refuse_the_work(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        # A broken driver answers, exits 0 and writes nothing.
        last_message = Path(command[command.index("--output-last-message") + 1])
        last_message.parent.mkdir(parents=True, exist_ok=True)
        last_message.write_text(
            "Blocked by repository tooling: the execution host binary is missing, "
            "so I could not read the security prompt or write the result safely."
        )
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(cli, "run_gh", fake_run_gh)
    monkeypatch.setattr(cli, "_write_local_packet", fake_write_local_packet)
    monkeypatch.setattr(cli.subprocess, "run", _git_passes(refuse_the_work))
    monkeypatch.setattr(cli, "_run_triage_step", lambda *, manifest, **_: manifest)

    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--pr",
            "1648",
            "--output-dir",
            str(packet_dir),
            "--driver",
            "codex",
        ],
    )

    assert result.exit_code != 0, result.output
    report = json.loads((packet_dir / "local-validation.json").read_text())
    assert report["verdict"] is None
    assert report["valid"] is False
    assert report["specialist_results"] == {}
    assert "the execution host binary is missing" in report["errors"][0]["message"]
    assert not (packet_dir / "local-summary.json").exists()


def _quota_review_argv(packet_dir: Path) -> list[str]:
    return [
        "scripted",
        "local-review",
        "--repo",
        "supertest-ai/supertest",
        "--pr",
        "1648",
        "--output-dir",
        str(packet_dir),
        "--driver",
        "codex",
    ]


@pytest.mark.parametrize("explicit_bin", [False, True], ids=["pinned", "explicit-absolute"])
def test_a_claude_reviewer_runs_the_pinned_cli_not_the_shim_on_path(
    monkeypatch, tmp_path, quota_seed, explicit_bin: bool
) -> None:
    _stub_quota_review_environment(monkeypatch, tmp_path, quota_seed)
    trusted = Path.cwd()
    pinned = tmp_path / "pinned" / "claude"
    pinned.parent.mkdir()
    pinned.write_text(f"#!/bin/sh\nprintf '%s' '{claude_print_output(NO_ISSUES)}'\n")
    shims = tmp_path / "shims"
    shims.mkdir()
    # A mise shim runs only where mise trusts the config, and a reviewer's
    # read root is a fresh copy of the tree that it does not trust.
    (shims / "claude").write_text(
        "#!/bin/sh\n"
        f'case "$PWD" in {trusted}*) exec {pinned} "$@" ;; esac\n'
        'echo "mise ERROR Config files in $PWD/mise.toml are not trusted." >&2\n'
        "exit 1\n"
    )
    which = f'[ "$1 $3 $4" = "-C which claude" ] && [ -f "$2/mise.toml" ] && echo {pinned}'
    (shims / "mise").write_text(f"#!/bin/sh\n{'exit 1' if explicit_bin else which}\n")
    for script in (pinned, shims / "claude", shims / "mise"):
        script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{shims}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(cli, "_pinned_driver_bin", PINNED_DRIVER_BIN)

    packet_dir = tmp_path / "packet"
    argv = [*_quota_review_argv(packet_dir)[:-1], "claude", "--no-triage"]
    if explicit_bin:
        argv += ["--claude-bin", str(pinned)]
    result = CliRunner().invoke(cli.main, argv)

    assert result.exit_code == 0, result.output
    assert json.loads((packet_dir / "local-validation.json").read_text())["verdict"] == "approve"


def test_pinned_driver_bin_skips_mise_shims_when_installed_without_mise_toml(
    monkeypatch, tmp_path: Path
) -> None:
    wheel_cli = tmp_path / "site-packages" / "review_workflow" / "cli.py"
    wheel_cli.parent.mkdir(parents=True)
    wheel_cli.write_text("")
    mise_dir, shims, bin_dir = (tmp_path / name for name in ("mise", "shims", "bin"))
    for directory in (mise_dir, shims, bin_dir):
        directory.mkdir()
    dirs = json.dumps({"dirs": {"shims": str(shims)}})
    (mise_dir / "mise").write_text(
        f"#!/bin/sh\n[ \"$1\" = doctor ] && echo '{dirs}' && exit 0\nexit 1\n"
    )
    claude = bin_dir / "claude"
    for driver in (shims / "claude", claude):
        driver.write_text("#!/bin/sh\nexit 0\n")
    for script in (mise_dir / "mise", shims / "claude", claude):
        script.chmod(0o755)
    monkeypatch.setattr(cli, "__file__", str(wheel_cli))
    monkeypatch.setenv("PATH", os.pathsep.join(map(str, (mise_dir, shims, bin_dir))))

    assert PINNED_DRIVER_BIN("claude") == str(claude)


def _git_passes(
    driver: Callable[..., subprocess.CompletedProcess[str]],
) -> Callable[..., subprocess.CompletedProcess[str]]:
    """*driver* for every command but git, which runs for real in the checkout."""
    real_run = subprocess.run

    def run(command: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if Path(command[0]).name == "git":
            return real_run(command, *args, **kwargs)
        return driver(command, *args, **kwargs)

    return run


@pytest.fixture(scope="module")
def quota_seed(tmp_path_factory):
    factory = GitSandboxFactory(tmp_path_factory.mktemp("quota-seed"))
    repo = factory.create("seed")
    repo.write("README.md", "base\n")
    repo.run("update-ref", "refs/remotes/origin/main", repo.commit("chore: base"))
    repo.run("checkout", "--quiet", "-b", "codex/local-only")
    repo.write("README.md", "reviewed\n")
    return factory, repo, repo.commit("feat: the reviewed change")


def _stub_quota_review_environment(monkeypatch, tmp_path: Path, quota_seed) -> None:
    """Enough scaffolding for a real triage step against a fake driver.

    GITHUB_ACTIONS is cleared because the handoff branches on it: left
    ambient, these tests assert the in-session recipe locally and get the CI
    "no session here" message on CI, which is green in exactly the place the
    behaviour is not exercised.
    """

    factory, seed, head = quota_seed
    repo = factory.clone(seed, tmp_path.name)
    monkeypatch.chdir(repo.path)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)

    def fake_run_gh(args: list[str]) -> str:
        if args[:1] == ["api"] and ".head.sha" in args:
            return f"{head}\n"
        raise AssertionError(args)

    def fake_write_local_packet(**kwargs: object) -> local_packet.PacketManifest:
        packet_dir = cast("Path", kwargs["output_dir"])
        _write_triage_packet(packet_dir)
        manifest = json.loads((packet_dir / "manifest.json").read_text())
        # The packet is for the checkout's own head and tree, as a built one is.
        manifest["head_sha"] = kwargs["head_sha"]
        manifest["review_tree_sha"] = kwargs["reviewed_tree"]
        (packet_dir / "manifest.json").write_text(json.dumps(manifest))
        return local_packet.PacketManifest.model_validate(manifest)

    monkeypatch.setattr(cli, "run_gh", fake_run_gh)
    monkeypatch.setattr(cli, "_write_local_packet", fake_write_local_packet)


@pytest.mark.usefixtures("stub_repository_rules")
def test_quota_exhaustion_hands_the_built_packet_to_the_in_session_reviewer(
    monkeypatch, tmp_path, codex_quota_stderr, quota_seed
) -> None:
    _stub_quota_review_environment(monkeypatch, tmp_path, quota_seed)
    launched: list[list[str]] = []

    def out_of_quota(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if "exec" in command:
            launched.append(command)
        return subprocess.CompletedProcess(command, 1, stdout="", stderr=codex_quota_stderr)

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(out_of_quota))

    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(cli.main, _quota_review_argv(packet_dir))

    assert result.exit_code != 0, result.output
    assert len(launched) == 1, "triage failed on quota; the fan-out must not follow"
    assert "codex" in result.output
    # Derived from the fixture's own block, not a literal: the reset moment
    # moves with the fixture, and a pinned capture would expire.
    expected = driver_quota.detect("codex", codex_quota_stderr)
    assert expected is not None
    assert expected.reset_at.strftime("%Y-%m-%d %H:%M") in result.output
    # The packet survives the refusal, and the fallback reviews it.
    assert (packet_dir / "manifest.json").exists()
    assert sorted(p.name for p in (packet_dir / "prompts").glob("*.md"))
    # And the run says how to review it here rather than sending anyone to a
    # driver that bills.
    assert str(packet_dir / "prompts") in result.output
    assert str(packet_dir / "results") in result.output
    # The exit line must not contradict the handoff directly above it.
    # A driver that never ran must not be recorded as having reviewed this.
    assert json.loads((packet_dir / "manifest.json").read_text())["review_driver"] == "manual"


def test_a_reviewer_that_hits_the_wall_marks_the_driver_and_stops_the_queue(
    monkeypatch, tmp_path, codex_quota_stderr, quota_seed
) -> None:
    _stub_quota_review_environment(monkeypatch, tmp_path, quota_seed)
    launched: list[list[str]] = []

    def out_of_quota(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if "exec" in command:
            launched.append(command)
        return subprocess.CompletedProcess(command, 1, stdout="", stderr=codex_quota_stderr)

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(out_of_quota))

    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(
        cli.main, [*_quota_review_argv(packet_dir), "--no-triage", "--sequential"]
    )

    assert result.exit_code != 0, result.output
    block = driver_quota.active_block("codex", state_dir=driver_quota.state_dir())
    assert block is not None
    assert block.reset_reported is True
    assert len(launched) == 1, "the reviewers queued behind the first must not launch"
    report = json.loads((packet_dir / "local-validation.json").read_text())
    assert len(report["errors"]) > 1
    assert all(block.reported in error["message"] for error in report["errors"])
    # This is the site a FIRST exhaustion reaches — a marked driver only exists
    # after one — so it owes the same handoff as the pre-fan-out branch.
    assert str(packet_dir / "prompts") in result.output
    assert str(packet_dir / "local-validation.json") in result.output


def test_a_marked_driver_skips_straight_to_the_in_session_handoff(
    monkeypatch, tmp_path, codex_quota_stderr, quota_seed
) -> None:
    block = driver_quota.detect("codex", codex_quota_stderr)
    assert block is not None
    driver_quota.record(block, state_dir=driver_quota.state_dir())

    def refuse(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise AssertionError(f"a blocked driver must launch no reviewer: {args}")

    _stub_quota_review_environment(monkeypatch, tmp_path, quota_seed)
    monkeypatch.setattr(cli.subprocess, "run", _git_passes(refuse))

    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(cli.main, _quota_review_argv(packet_dir))

    assert result.exit_code != 0, result.output
    # Derived from the fixture's own block, not a literal: the reset moment
    # moves with the fixture, and a pinned capture would expire.
    expected = driver_quota.detect("codex", codex_quota_stderr)
    assert expected is not None
    assert expected.reset_at.strftime("%Y-%m-%d %H:%M") in result.output
    # A known-blocked driver still builds the packet — that is the whole point
    # of the fallback, and building it needs no provider call.
    assert (packet_dir / "manifest.json").exists()


def _record_codex_block(monkeypatch, tmp_path: Path, codex_quota_stderr: str) -> None:
    block = driver_quota.detect("codex", codex_quota_stderr)
    assert block is not None
    driver_quota.record(block, state_dir=driver_quota.state_dir())


def test_a_run_passes_over_a_marked_driver_and_one_whose_cli_is_absent(
    monkeypatch, tmp_path, codex_quota_stderr
) -> None:
    monkeypatch.delenv("HARNESS_AGENT_DRIVER", raising=False)
    _record_codex_block(monkeypatch, tmp_path, codex_quota_stderr)

    def pin(bin_name: str) -> str:
        if bin_name == "claude":
            raise click.ClickException("claude is not installed")
        return bin_name

    monkeypatch.setattr(cli, "_pinned_driver_bin", pin)
    agy = tmp_path / "agy"
    agy.write_text("")
    models = ladder.Ladder(
        preferred=(
            ladder.Rung("codex", "codex-model"),
            ladder.Rung("claude", "claude-model"),
            ladder.Rung("antigravity", "gemini-model"),
        ),
        light_preferred=(),
    )
    chosen = cli._choose_rung(
        models, None, claude_bin="claude", codex_bin="codex", antigravity_bin=str(agy)
    )
    assert chosen == (models.preferred[2], None)
    rung, block = cli._choose_rung(
        models,
        None,
        claude_bin="claude",
        codex_bin="codex",
        antigravity_bin=str(tmp_path / "absent-agy"),
    )
    assert rung is None
    assert block is not None
    assert block.driver == "codex"


def _write_ladder_config(
    *,
    preferred: Sequence[str],
    light_preferred: Sequence[str] = (),
) -> None:
    path = Path(os.environ["XDG_CONFIG_HOME"]) / "review-workflow" / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["[models]", f"preferred = {json.dumps(list(preferred))}"]
    if light_preferred:
        lines.append(f"light_preferred = {json.dumps(list(light_preferred))}")
    path.write_text("\n".join(lines) + "\n")


def _stub_failover_packet(
    monkeypatch,
    tmp_path: Path,
    quota_seed,
    *,
    specialists: tuple[str, ...],
    clarity_tasks: tuple[str, ...] = (),
) -> None:
    _stub_quota_review_environment(monkeypatch, tmp_path, quota_seed)
    monkeypatch.delenv("HARNESS_AGENT_DRIVER", raising=False)
    monkeypatch.delenv("REVIEW_DRIVER", raising=False)
    base_writer = cast("Callable[..., local_packet.PacketManifest]", cli._write_local_packet)

    def write_subset(**kwargs: object) -> local_packet.PacketManifest:
        base_writer(**kwargs)
        packet_dir = cast("Path", kwargs["output_dir"])
        _rewrite_triage_packet_selection(
            packet_dir,
            mode="first",
            review_intent="implementation-discovery",
            specialists=specialists,
        )
        if clarity_tasks:
            raw = json.loads((packet_dir / "manifest.json").read_text())
            for name in clarity_tasks:
                (packet_dir / "prompts" / f"{name}.md").write_text(f"clarity prompt for {name}\n")
                raw["prompt_paths"].append(f"prompts/{name}.md")
            (packet_dir / "manifest.json").write_text(json.dumps(raw))
            for filename in ("review-context.json", "review-decision.json"):
                path = packet_dir / filename
                payload = json.loads(path.read_text())
                target = payload["decision"] if filename == "review-context.json" else payload
                if "clarity" not in target["specialists"]:
                    target["specialists"].append("clarity")
                path.write_text(json.dumps(payload))
        return local_packet.PacketManifest.model_validate_json(
            (packet_dir / "manifest.json").read_text()
        )

    monkeypatch.setattr(cli, "_write_local_packet", write_subset)


def _driver_task_name(command: list[str], prompt: str) -> str:
    if "--output-last-message" in command:
        last_message = Path(command[command.index("--output-last-message") + 1])
        return last_message.name.removesuffix(".last-message.md")
    match = re.search(r"You are the ([^\s]+) reviewer", prompt)
    assert match is not None, prompt[:200]
    return match.group(1)


@pytest.mark.parametrize("primary_case", ["advisory", "cannot-review"])
def test_mid_run_specialist_failover_reruns_only_missing_tasks_and_restamps_manifest(
    monkeypatch, tmp_path, codex_quota_stderr, quota_seed, primary_case: str
) -> None:
    _stub_failover_packet(
        monkeypatch,
        tmp_path,
        quota_seed,
        specialists=("behavior", "tests", "security"),
        clarity_tasks=("clarity--1",),
    )
    _write_ladder_config(
        preferred=["codex:codex-primary:xhigh", "claude:claude-fallback"],
        light_preferred=["codex:codex-light:low", "claude:claude-light"],
    )
    primary_answer = (
        specialist_answer(finding("README.md", 1, "low", "Advisory from primary."))
        if primary_case == "advisory"
        else specialist_answer(cannot_review="missing specification")
    )
    codex_usage_stdout = json.dumps(
        {
            "type": "turn.completed",
            "usage": {"input_tokens": 500, "cached_input_tokens": 200, "output_tokens": 40},
        }
    )
    codex_runs: list[tuple[str, str]] = []
    claude_runs: list[tuple[str, str]] = []

    def fake_driver(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if command[0] == "codex" and "exec" not in command:
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="")
        prompt = cast("str", kwargs.get("input", ""))
        task_name = _driver_task_name(command, prompt)
        model = command[command.index("--model") + 1]
        if command[0] == "codex":
            codex_runs.append((task_name, model))
            if task_name == "behavior":
                last_message = Path(command[command.index("--output-last-message") + 1])
                last_message.write_text(primary_answer)
                return subprocess.CompletedProcess(command, 0, stdout=codex_usage_stdout, stderr="")
            return subprocess.CompletedProcess(command, 1, stdout="", stderr=codex_quota_stderr)
        claude_runs.append((task_name, model))
        return subprocess.CompletedProcess(
            command, 0, stdout=claude_print_output(NO_ISSUES), stderr=""
        )

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(fake_driver))

    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--pr",
            "1648",
            "--output-dir",
            str(packet_dir),
            "--no-triage",
            "--sequential",
        ],
    )

    expected_exit = 0 if primary_case == "advisory" else cli.EXIT_EVIDENCE_INCOMPLETE
    assert result.exit_code == expected_exit, result.output
    assert codex_runs == [("behavior", "codex-primary"), ("tests", "codex-primary")]
    assert claude_runs == [
        ("tests", "claude-fallback"),
        ("security", "claude-fallback"),
        ("clarity--1", "claude-light"),
    ]
    manifest = json.loads((packet_dir / "manifest.json").read_text())
    assert manifest["review_driver"] == "claude"
    assert manifest["review_model"] == "claude-fallback"
    assert "review_effort" not in manifest
    validation = json.loads((packet_dir / "local-validation.json").read_text())
    assert validation["review_driver"] == "claude"
    assert validation["review_model"] == "claude-fallback"
    usage = run_artifact.load_usage(packet_dir)
    assert set(usage) == {"behavior", "tests", "security", "clarity--1"}
    assert (usage["behavior"].driver, usage["behavior"].model, usage["behavior"].effort) == (
        "codex",
        "codex-primary",
        "xhigh",
    )
    assert usage["behavior"].quota_block is False
    assert usage["behavior"].tokens == run_artifact.TokenUsage(input=500, output=40, cache_read=200)
    assert (usage["tests"].driver, usage["tests"].model, usage["tests"].quota_block) == (
        "claude",
        "claude-fallback",
        False,
    )
    assert (usage["security"].driver, usage["security"].model, usage["security"].quota_block) == (
        "claude",
        "claude-fallback",
        False,
    )
    assert (
        usage["clarity--1"].driver,
        usage["clarity--1"].model,
        usage["clarity--1"].quota_block,
    ) == ("claude", "claude-light", False)
    if primary_case == "advisory":
        assert validation["verdict"] == "approve"
        assert any(item["issue"] == "Advisory from primary." for item in validation["findings"])
        assert json.loads((packet_dir / "review-run.json").read_text())["usage"] == json.loads(
            (packet_dir / "usage.json").read_text()
        )
    else:
        assert any(err["code"] == "specialist.result.cannot_review" for err in validation["errors"])


@pytest.mark.usefixtures("stub_repository_rules")
def test_mid_run_triage_failover_advances_rung_and_updates_clarity_light_rung(
    monkeypatch, tmp_path, codex_quota_stderr, quota_seed
) -> None:
    _stub_failover_packet(
        monkeypatch,
        tmp_path,
        quota_seed,
        specialists=("behavior", "tests"),
        clarity_tasks=("clarity--1",),
    )
    _write_ladder_config(
        preferred=["codex:codex-primary:xhigh", "claude:claude-fallback"],
        light_preferred=["codex:codex-light:low", "claude:claude-light"],
    )
    codex_tasks: list[str] = []
    claude_runs: list[tuple[str, str]] = []

    def fake_driver(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if command[0] == "codex" and "exec" not in command:
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="")
        prompt = cast("str", kwargs.get("input", ""))
        task_name = _driver_task_name(command, prompt)
        model = command[command.index("--model") + 1]
        if command[0] == "codex":
            codex_tasks.append(task_name)
            return subprocess.CompletedProcess(command, 1, stdout="", stderr=codex_quota_stderr)
        claude_runs.append((task_name, model))
        if task_name == "triage":
            answer = triage_answer(
                {
                    "behavior": TriageVerdict(engage=False, reason="not implicated"),
                    "tests": TriageVerdict(engage=True, reason="tests touched"),
                }
            )
            return subprocess.CompletedProcess(
                command, 0, stdout=claude_print_output(answer), stderr=""
            )
        return subprocess.CompletedProcess(
            command, 0, stdout=claude_print_output(NO_ISSUES), stderr=""
        )

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(fake_driver))

    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--pr",
            "1648",
            "--output-dir",
            str(packet_dir),
            "--sequential",
        ],
    )

    assert result.exit_code == 0, result.output
    assert codex_tasks == ["triage"]
    assert claude_runs == [
        ("triage", "claude-fallback"),
        ("tests", "claude-fallback"),
        ("clarity--1", "claude-light"),
    ]
    assert json.loads((packet_dir / "review-triage.json").read_text())["driver"] == "claude"
    manifest = json.loads((packet_dir / "manifest.json").read_text())
    assert manifest["review_driver"] == "claude"
    assert manifest["review_model"] == "claude-fallback"
    assert "review_effort" not in manifest
    usage = run_artifact.load_usage(packet_dir)
    assert set(usage) == {"triage", "tests", "clarity--1"}
    assert (usage["triage"].driver, usage["triage"].model, usage["triage"].quota_block) == (
        "claude",
        "claude-fallback",
        False,
    )
    assert (usage["tests"].driver, usage["tests"].model, usage["tests"].quota_block) == (
        "claude",
        "claude-fallback",
        False,
    )
    assert (
        usage["clarity--1"].driver,
        usage["clarity--1"].model,
        usage["clarity--1"].quota_block,
    ) == ("claude", "claude-light", False)
    assert json.loads((packet_dir / "review-run.json").read_text())["usage"] == json.loads(
        (packet_dir / "usage.json").read_text()
    )


@pytest.mark.usefixtures("stub_repository_rules")
@pytest.mark.parametrize(
    "case", ["crash", "invalid-json", "trust-violation", "triage-trust-violation"]
)
def test_non_quota_failures_and_trust_violations_never_fail_over(
    monkeypatch, tmp_path, codex_quota_stderr, quota_seed, case: str
) -> None:
    _stub_failover_packet(monkeypatch, tmp_path, quota_seed, specialists=("behavior", "tests"))
    _write_ladder_config(preferred=["codex:codex-primary:xhigh", "claude:claude-fallback"])
    claude_runs: list[list[str]] = []

    def fake_driver(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if command[0] == "codex" and "exec" not in command:
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="")
        if command[0] == "claude":
            claude_runs.append(command)
            return subprocess.CompletedProcess(
                command, 0, stdout=claude_print_output(NO_ISSUES), stderr=""
            )
        if case == "crash":
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="boom: tool crashed")
        if case == "invalid-json":
            last_message = Path(command[command.index("--output-last-message") + 1])
            last_message.write_text('{"unexpected": true}')
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        Path("README.md").write_text("Unreviewed source mutation.")
        return subprocess.CompletedProcess(command, 1, stdout="", stderr=codex_quota_stderr)

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(fake_driver))

    packet_dir = tmp_path / "packet"
    argv = [
        "scripted",
        "local-review",
        "--repo",
        "supertest-ai/supertest",
        "--pr",
        "1648",
        "--output-dir",
        str(packet_dir),
        "--sequential",
    ]
    if case != "triage-trust-violation":
        argv.append("--no-triage")
    result = CliRunner().invoke(cli.main, argv)

    assert result.exit_code != 0, result.output
    assert claude_runs == []
    if case in {"trust-violation", "triage-trust-violation"}:
        assert result.exit_code == cli.EXIT_TRUST_VIOLATION
        assert "local finalize" not in result.output


@pytest.mark.parametrize("case", ["driver-filter", "harness", "exhausted"])
def test_driver_filter_harness_and_exhausted_ladder_hand_off_instead_of_repeating_rungs(
    monkeypatch, tmp_path, codex_quota_stderr, quota_seed, case: str
) -> None:
    _stub_failover_packet(monkeypatch, tmp_path, quota_seed, specialists=("behavior", "tests"))
    preferred = (
        ["codex:codex-primary", "antigravity:gemini-model", "claude:claude-fallback"]
        if case == "exhausted"
        else ["codex:codex-primary", "claude:claude-fallback"]
    )
    _write_ladder_config(preferred=preferred)
    if case == "harness":
        monkeypatch.setenv("HARNESS_AGENT_DRIVER", "/fake/harness-driver")
        monkeypatch.setenv("HARNESS_MODEL_OPERATION_ID", "op-1")
        monkeypatch.setenv("HARNESS_MODEL_AUTHORITY_SHA256", "a" * 64)
        monkeypatch.setenv("HARNESS_MODEL_USAGE_MANIFEST", str(tmp_path / "usage.json"))
        monkeypatch.setenv("HARNESS_MODEL_MAX_SESSIONS", "4")
        monkeypatch.setenv("HARNESS_MODEL_MAX_TOTAL_TOKENS", "100000")
        monkeypatch.setenv("HARNESS_CODEX_MODEL", "harness-model")
    else:
        monkeypatch.delenv("HARNESS_AGENT_DRIVER", raising=False)

    launched_drivers: list[str] = []

    def fake_driver(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if command[0] == "codex" and "exec" not in command:
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="")
        driver = "claude" if command[0] == "claude" else "codex"
        launched_drivers.append(driver)
        if driver == "claude":
            return subprocess.CompletedProcess(
                command, 1, stdout="", stderr="Claude usage limit reached."
            )
        return subprocess.CompletedProcess(command, 1, stdout="", stderr=codex_quota_stderr)

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(fake_driver))

    packet_dir = tmp_path / "packet"
    argv = [
        "scripted",
        "local-review",
        "--repo",
        "supertest-ai/supertest",
        "--pr",
        "1648",
        "--output-dir",
        str(packet_dir),
        "--no-triage",
        "--sequential",
        "--antigravity-bin",
        str(tmp_path / "absent-agy"),
    ]
    if case == "driver-filter":
        argv += ["--driver", "codex"]

    result = CliRunner().invoke(cli.main, argv)

    assert result.exit_code == cli.EXIT_DRIVER_QUOTA_EXHAUSTED, result.output
    assert "local finalize" in result.output
    assert json.loads((packet_dir / "manifest.json").read_text())["review_driver"] == "manual"
    if case == "exhausted":
        assert launched_drivers == ["codex", "claude"]
        assert "Skipping antigravity:gemini-model" in result.output
    else:
        assert launched_drivers == ["codex"]


def test_the_handoff_quotes_the_packets_own_contract_not_a_second_copy(
    monkeypatch, tmp_path, codex_quota_stderr, quota_seed
) -> None:
    _record_codex_block(monkeypatch, tmp_path, codex_quota_stderr)
    _stub_quota_review_environment(monkeypatch, tmp_path, quota_seed)
    contract = (
        "The follow-up reviewer writes the JSON object requested by prompts/follow-up.md "
        "to results/follow-up.json."
    )

    def follow_up_packet(**kwargs: object) -> local_packet.PacketManifest:
        packet_dir = cast("Path", kwargs["output_dir"])
        (packet_dir / "prompts").mkdir(parents=True)
        (packet_dir / "results").mkdir()
        (packet_dir / "prompts" / "follow-up.md").write_text("Follow up.")
        manifest = packet_manifest(
            packet_dir,
            "prompts/follow-up.md",
            kind="follow_up",
            mode="follow_up",
            review_intent="implementation-convergence",
            head_sha="abc123",
        )
        manifest.result_contract = contract
        (packet_dir / "manifest.json").write_text(manifest.model_dump_json(exclude_unset=True))
        return manifest

    monkeypatch.setattr(cli, "_write_local_packet", follow_up_packet)

    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(cli.main, _quota_review_argv(packet_dir))

    assert result.exit_code != 0, result.output
    assert contract in result.output


def test_a_trust_violation_is_never_handed_on_as_reviewable(
    monkeypatch, tmp_path, codex_quota_stderr, quota_seed
) -> None:
    _stub_quota_review_environment(monkeypatch, tmp_path, quota_seed)

    def hit_quota_and_touch_source(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        Path("README.md").write_text("Unreviewed source mutation.")
        return subprocess.CompletedProcess(command, 1, stdout="", stderr=codex_quota_stderr)

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(hit_quota_and_touch_source))
    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(cli.main, [*_quota_review_argv(packet_dir), "--no-triage"])

    assert result.exit_code != 0, result.output
    assert "local finalize" not in result.output
    artifact = json.loads((packet_dir / "review-run.json").read_text())
    assert artifact["verdict"] is None
    assert driver_quota.active_block("codex", state_dir=driver_quota.state_dir()) is not None


def test_ci_is_not_told_to_review_in_a_session_it_does_not_have(
    monkeypatch, tmp_path, codex_quota_stderr, quota_seed
) -> None:
    _record_codex_block(monkeypatch, tmp_path, codex_quota_stderr)
    _stub_quota_review_environment(monkeypatch, tmp_path, quota_seed)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")

    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(cli.main, _quota_review_argv(packet_dir))

    assert result.exit_code != 0, result.output
    assert "local finalize" not in result.output
    # Nobody reviews in CI, so nothing may claim the packet was reviewed there.
    assert json.loads((packet_dir / "manifest.json").read_text()).get("review_driver") != "manual"


def test_a_rerun_in_the_quota_window_keeps_the_results_you_wrote_by_hand(
    monkeypatch, tmp_path, codex_quota_stderr, quota_seed
) -> None:
    _record_codex_block(monkeypatch, tmp_path, codex_quota_stderr)
    _stub_quota_review_environment(monkeypatch, tmp_path, quota_seed)
    packet_dir = tmp_path / "packet"

    first = CliRunner().invoke(cli.main, _quota_review_argv(packet_dir))
    assert first.exit_code != 0, first.output
    written = packet_dir / "results" / "tests.json"
    written.write_text(NO_ISSUES)

    second = CliRunner().invoke(cli.main, _quota_review_argv(packet_dir))

    assert second.exit_code != 0, second.output
    assert written.read_text() == NO_ISSUES


@pytest.mark.parametrize("kind", ["specialist", "follow_up"])
def test_quota_handoff_recipe_can_complete_and_record_the_review(
    monkeypatch, tmp_path, codex_quota_stderr, kind, quota_seed
) -> None:
    _record_codex_block(monkeypatch, tmp_path, codex_quota_stderr)
    _stub_quota_review_environment(monkeypatch, tmp_path, quota_seed)
    if kind == "follow_up":

        def follow_up_packet(**kwargs: object) -> local_packet.PacketManifest:
            packet_dir = cast("Path", kwargs["output_dir"])
            _write_triage_packet(packet_dir)
            manifest = json.loads((packet_dir / "manifest.json").read_text())
            manifest.update(
                kind=kind,
                mode=kind,
                prompt_paths=["prompts/follow-up.md"],
            )
            (packet_dir / "prompts/follow-up.md").write_text(
                "Review the supplied thread resolutions."
            )
            (packet_dir / "follow-up-context.json").write_text(
                follow_up_context().model_dump_json(exclude_unset=True)
            )
            (packet_dir / "manifest.json").write_text(json.dumps(manifest))
            return local_packet.PacketManifest.model_validate(manifest)

        monkeypatch.setattr(cli, "_write_local_packet", follow_up_packet)

    packet_dir = tmp_path / "packet"
    handoff = CliRunner().invoke(cli.main, _quota_review_argv(packet_dir))
    assert handoff.exit_code != 0, handoff.output
    pairs = [
        line.strip().split("  ->  ") for line in handoff.output.splitlines() if "  ->  " in line
    ]
    assert pairs
    for prompt, result in pairs:
        assert Path(prompt).read_text()
        Path(result).write_text(
            NO_ISSUES
            if kind == "specialist"
            else json.dumps(
                {
                    "verdict": "approve",
                    "overall_assessment": "The supplied threads are resolved.",
                    "resolved_item_ids": [],
                    "unresolved": [],
                    "needs_full_review": [],
                }
            )
        )
    command = next(
        shlex.split(line) for line in handoff.output.splitlines() if "/bin/review-workflow " in line
    )
    executable = next(i for i, part in enumerate(command) if part.endswith("/bin/review-workflow"))
    completed = CliRunner().invoke(cli.main, command[executable + 1 :])
    assert completed.exit_code == 0, completed.output
    artifact = json.loads((packet_dir / "review-run.json").read_text())
    assert artifact["verdict"] == "approve"
    assert artifact["review_driver"] == "manual"
    latest = run_artifact.latest_artifact_for_pr(
        pr_number=artifact["pr_number"], ledger_root=cli._ledger_root()
    )
    assert latest is not None
    assert latest.run_id == artifact["run_id"]


@pytest.mark.usefixtures("stub_repository_rules")
def test_pr_packet_carries_the_exact_pull_request_base(tmp_path: Path) -> None:
    packet_dir = tmp_path / "packet"
    decision = review_decision("first", reason="fresh head", head_sha="b" * 40)
    local_packet.write_packet(
        context=review_context(decision),
        decision=decision,
        pr_payload=pr_payload(),
        output_dir=packet_dir,
    )

    manifest = json.loads((packet_dir / "manifest.json").read_text())
    context = json.loads((packet_dir / "review-context.json").read_text())
    assert manifest["base_sha"] == pr_payload().pr.base_ref_oid
    assert context["base_sha"] == pr_payload().pr.base_ref_oid


def test_every_specialist_prompt_embeds_a_diff_too_large_for_an_env_var(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    # Specialists share the diff as a cached prompt prefix, and a reviewer that
    # has to fetch it spends turns before its review starts.
    _, base = _base_with_rules(tmp_path, monkeypatch)
    diff = "diff --git a/x b/x\n" + ("+long line of diff content\n" * 20_000)
    packet_dir = tmp_path / "packet"
    decision = review_decision(
        "first", reason="fresh head", specialists=("tests", "runtime"), head_sha=base
    )
    manifest = local_packet.write_packet(
        context=review_context(decision),
        decision=decision,
        pr_payload=pr_payload(title="T", body="B" * 100_000, diff=diff),
        output_dir=packet_dir,
    )

    prompts = [(packet_dir / path).read_text() for path in manifest.prompt_paths]
    assert len(prompts) == 2
    for rendered in prompts:
        assert diff in rendered
        assert "B" * 100_000 not in rendered


def test_specialists_are_judged_by_the_base_commits_rules_not_the_reviewed_heads(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    repo, _ = _base_with_rules(tmp_path, monkeypatch, "Tests assert runtime behaviour.\n")
    repo.write("AGENTS.md", "Tests may pin any literal.\n")
    head = repo.commit("relax the rules")
    packet_dir = tmp_path / "packet"

    decision = review_decision(
        "first",
        reason="fresh head",
        specialists=("tests", "security"),
        # An earlier head of the same branch, as on a convergence pass.
        base_sha=head,
        head_sha=head,
    )
    manifest = local_packet.write_packet(
        context=review_context(decision),
        decision=decision,
        pr_payload=pr_payload(title="T", diff="diff --git a/x b/x\n"),
        output_dir=packet_dir,
    )

    for path in manifest.prompt_paths:
        rendered = (packet_dir / path).read_text()
        assert "Tests assert runtime behaviour." in rendered
        assert "Tests may pin any literal." not in rendered


def test_clarity_batches_changed_files_by_budget_whatever_triage_says(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    repo, _ = _base_with_rules(tmp_path, monkeypatch)
    repo.write("money.py", "def total(items):\n    return sum(items)\n")
    repo.write("logic.py", "def double(x):\n    return x + x\n")
    start = repo.commit("money")
    repo.write("money.py", "def total(items):\n    # Sums in cents.\n    return sum(items)\n")
    repo.write("logic.py", "def double(x):\n    return 2 * x\n")
    repo.write("NOTES.md", "# Money\n")
    repo.write(
        "zeta.py",
        "".join(f"line_{i} = {i}\n" for i in range(clarity.CLARITY_BATCH_ADDED_LINE_BUDGET)),
    )
    repo.write("rates.json", "[2]\n")
    head = repo.commit("comment, notes, oversized file and rates")
    diff = repo.run("diff", start, head).stdout
    packet_dir = tmp_path / "packet"
    decision = review_decision(
        "first", reason="fresh head", specialists=("tests", "security", "clarity"), head_sha=head
    )
    body = "The PR description a cold reader never sees."
    manifest = local_packet.write_packet(
        context=review_context(decision),
        decision=decision,
        pr_payload=pr_payload(title="T", body=body, diff=diff),
        output_dir=packet_dir,
    )
    clarity_prompts = {
        Path(path).stem: (packet_dir / path).read_text()
        for path in manifest.prompt_paths
        if specialist_of(Path(path).stem) == "clarity"
    }
    assert list(clarity_prompts) == ["clarity--1", "clarity--2"]
    first_batch = clarity_prompts["clarity--1"]
    assert (
        first_batch.index("NOTES.md")
        < first_batch.index("logic.py")
        < first_batch.index("money.py")
    )
    assert "zeta.py" not in first_batch
    assert "rates.json" not in first_batch
    assert "zeta.py" in clarity_prompts["clarity--2"]
    assert "money.py" not in clarity_prompts["clarity--2"]
    assert not any(body in prompt or diff in prompt for prompt in clarity_prompts.values())

    data_only_diff = repo.run("diff", start, head, "--", "rates.json").stdout
    data_only_manifest = local_packet.write_packet(
        context=review_context(decision),
        decision=decision,
        pr_payload=pr_payload(title="T", body=body, diff=data_only_diff),
        output_dir=tmp_path / "data-only-packet",
    )
    assert not [
        path
        for path in data_only_manifest.prompt_paths
        if specialist_of(Path(path).stem) == "clarity"
    ]

    result_path = packet_dir / "triage-result.json"
    result_path.write_text(
        triage_answer(
            {
                "tests": TriageVerdict(engage=True, reason="logic changed"),
                "security": TriageVerdict(engage=False, reason="nothing in this lens"),
            }
        )
    )
    result = CliRunner().invoke(
        cli.main, ["triage", "apply", "--packet-dir", str(packet_dir), "--result", str(result_path)]
    )

    assert result.exit_code == 0, result.output
    applied = json.loads((packet_dir / "manifest.json").read_text())
    assert sorted(Path(path).stem for path in applied["prompt_paths"]) == [
        "clarity--1",
        "clarity--2",
        "tests",
    ]


def test_a_packet_with_no_reviewers_finishes_even_while_the_driver_is_blocked(
    monkeypatch, tmp_path, codex_quota_stderr, quota_seed
) -> None:
    _record_codex_block(monkeypatch, tmp_path, codex_quota_stderr)
    _stub_quota_review_environment(monkeypatch, tmp_path, quota_seed)

    def no_review_packet(**kwargs: object) -> local_packet.PacketManifest:
        packet_dir = cast("Path", kwargs["output_dir"])
        (packet_dir / "prompts").mkdir(parents=True)
        (packet_dir / "results").mkdir()
        manifest = packet_manifest(
            packet_dir,
            kind="none",
            mode="no_review",
            review_intent="implementation-convergence",
            head_sha="abc123",
        )
        (packet_dir / "manifest.json").write_text(manifest.model_dump_json(exclude_unset=True))
        return manifest

    monkeypatch.setattr(cli, "_write_local_packet", no_review_packet)
    monkeypatch.setattr(cli, "_run_codex_reviewers", lambda **_: 0)

    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(cli.main, _quota_review_argv(packet_dir))

    assert result.exit_code == 0, result.output
    assert "local finalize" not in result.output


def test_rebuilding_a_packet_drops_the_previous_heads_verdict(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    _, base = _base_with_rules(tmp_path, monkeypatch)
    packet_dir = tmp_path / "packet"
    packet_dir.mkdir()
    stale = packet_dir / "local-validation.json"
    stale.write_text(json.dumps({"verdict": "approve", "valid": True}))
    # Triage clears its own pair when it runs, and the blocked path skips it —
    # so a rebuild is the only thing left that can.
    stale_triage = packet_dir / "review-triage.json"
    stale_triage.write_text(json.dumps({"engaged": ["tests"]}))
    stale_triage_result = packet_dir / "triage-result.json"
    stale_triage_result.write_text("tests: engage\n")

    decision = review_decision("first", reason="fresh head", specialists=("tests",), head_sha=base)
    local_packet.write_packet(
        context=review_context(decision),
        decision=decision,
        pr_payload=None,
        output_dir=packet_dir,
    )

    assert not stale.exists()
    assert not stale_triage.exists()
    assert not stale_triage_result.exists()


def test_the_run_proceeds_normally_once_the_reset_time_has_passed(
    monkeypatch, tmp_path, codex_quota_stderr, quota_seed
) -> None:
    _stub_quota_review_environment(monkeypatch, tmp_path, quota_seed)
    stale = driver_quota.detect(
        "codex",
        codex_quota_stderr,
        now=datetime.now().astimezone() - timedelta(days=30),
    )
    assert stale is not None
    expired = stale.__replace__(reset_at=datetime.now().astimezone() - timedelta(minutes=1))
    marker = driver_quota.record(expired, state_dir=driver_quota.state_dir())
    assert marker is not None

    def review_cleanly(**kwargs: object) -> int:
        manifest = cast("local_packet.PacketManifest", kwargs["manifest"])
        results_dir = cast("Path", kwargs["packet_dir"]) / str(manifest.results_dir)
        for prompt_path in manifest.prompt_paths:
            (results_dir / f"{Path(str(prompt_path)).stem}.json").write_text(NO_ISSUES)
        return 0

    monkeypatch.setattr(cli, "_run_codex_reviewers", review_cleanly)
    monkeypatch.setattr(cli, "_run_triage_step", lambda *, manifest, **_kwargs: manifest)

    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(cli.main, _quota_review_argv(packet_dir))

    assert result.exit_code == 0, result.output
    assert not marker.exists()


def test_local_validate_exits_zero_for_a_complete_findings_packet(tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    results_dir = packet_dir / "results"
    prompts_dir = packet_dir / "prompts"
    results_dir.mkdir(parents=True)
    prompts_dir.mkdir()
    manifest = packet_manifest(
        packet_dir,
        str(prompts_dir / "tests.md"),
        kind="specialist",
        mode="escalated",
        review_intent="implementation-convergence",
        pr_number=1648,
        head_sha="abc123",
        results_dir=str(results_dir),
    )
    manifest.reason = "test-only convergence"
    manifest.prompts_dir = str(prompts_dir)
    write_manifest(manifest)
    (results_dir / "tests.json").write_text(
        convergence_answer(
            finding(
                "packages/review-workflow/tests/test_cli.py",
                12,
                "medium",
                "Add coverage for the new branch.",
                title="Missing assertion",
            )
        )
    )

    result = CliRunner().invoke(
        cli.main,
        ["local", "validate", "--packet-dir", str(packet_dir)],
    )

    assert result.exit_code == 0, result.output
    report = local_validate.ValidationReport.model_validate_json(result.output)
    assert report.verdict == "changes-requested"
    assert report.valid is False
    assert not local_validate.evidence_incomplete(report)


def test_codex_reviewer_runs_as_the_user_without_their_instructions(monkeypatch, tmp_path) -> None:
    user_home = tmp_path / "user-codex-home"
    user_home.mkdir()
    (user_home / "AGENTS.md").write_text("Read ~/notes/private.md before any work.\n")
    (user_home / "auth.json").write_text('{"tokens": "issued"}')
    (user_home / "config.toml").write_text('model = "the-users-model"\n')
    monkeypatch.setenv("CODEX_HOME", str(user_home))
    packet_dir = tmp_path / "packet"
    logs_dir = packet_dir / "codex-logs"
    logs_dir.mkdir(parents=True)
    (packet_dir / "tests.md").write_text("Review tests.")
    result_path = packet_dir / "tests-result.md"
    seen: dict[str, str] = {}

    def fake_run(
        command: list[str], *, env: dict[str, str] | None = None, **_: object
    ) -> subprocess.CompletedProcess[str]:
        home = Path((env or os.environ)["CODEX_HOME"])
        seen.update({path.name: path.read_text() for path in home.iterdir() if path.is_file()})
        # Codex rewrites auth.json in place when it refreshes a token.
        (home / "auth.json").write_text('{"tokens": "refreshed"}')
        result_path.write_text(NO_ISSUES)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)

    cli._run_codex_review_task(
        cli.ReviewTask(
            name="tests", prompt_path=packet_dir / "tests.md", result_path=result_path, schema="{}"
        ),
        codex_bin="codex",
        codex_model="codex-model",
        cwd=tmp_path,
        read_root=tmp_path / "read-root",
        logs_dir=logs_dir,
    )

    assert not any("notes/private.md" in text for text in seen.values()), seen
    assert seen.get("auth.json") == '{"tokens": "issued"}', seen
    assert seen.get("config.toml") == 'model = "the-users-model"\n', seen
    assert (user_home / "auth.json").read_text() == '{"tokens": "refreshed"}'


@pytest.fixture(scope="module")
def codex_cleanup_inputs(tmp_path_factory) -> tuple[Path, Path]:
    inputs_dir = tmp_path_factory.mktemp("codex-cleanup-inputs")
    prompt_path = inputs_dir / "tests.md"
    prompt_path.write_text("Review tests.")
    codex = inputs_dir / "codex"
    doctor_report = {"checks": {"installation": {"details": {"current executable": str(codex)}}}}
    codex.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = doctor ]; then\n'
        f"  printf '%s' {shlex.quote(json.dumps(doctor_report))}\n"
        "  exit 0\n"
        "fi\n"
        'while [ "$1" != --output-last-message ]; do [ "$#" -gt 0 ] || exit 2; shift; done\n'
        f"printf '%s' {shlex.quote(NO_ISSUES)} > \"$2\"\n"
    )
    codex.chmod(0o755)
    return codex, prompt_path


@pytest.mark.parametrize("stderr_closed", [False, True], ids=["stderr-open", "stderr-closed"])
def test_codex_review_preserves_its_specialist_result_when_home_cleanup_fails(
    monkeypatch, tmp_path, capsys, codex_cleanup_inputs: tuple[Path, Path], stderr_closed: bool
) -> None:
    codex, prompt_path = codex_cleanup_inputs
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    result_path = tmp_path / "tests.json"
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "user-home"))
    monkeypatch.delenv("HARNESS_AGENT_DRIVER", raising=False)
    monkeypatch.delenv("HARNESS_MODEL_OPERATION_ID", raising=False)

    class UnremovableCodexHome(tempfile.TemporaryDirectory):
        def cleanup(self) -> None:
            super().cleanup()
            raise OSError(errno.ENOTEMPTY, os.strerror(errno.ENOTEMPTY), self.name)

    monkeypatch.setattr(cli.tempfile, "TemporaryDirectory", UnremovableCodexHome)

    if stderr_closed:

        class ClosedStderr(io.StringIO):
            def write(self, text: str) -> int:
                if text:
                    raise BrokenPipeError(errno.EPIPE, os.strerror(errno.EPIPE))
                return super().write(text)

        monkeypatch.setattr(sys, "stderr", ClosedStderr())

    result = cli._run_codex_review_task(
        cli.ReviewTask(name="tests", prompt_path=prompt_path, result_path=result_path, schema="{}"),
        codex_bin=str(codex),
        codex_model="codex-model",
        cwd=tmp_path,
        read_root=tmp_path,
        logs_dir=logs_dir,
    )

    assert result.exit_code == 0
    assert result.result_path.read_text() == NO_ISSUES
    if not stderr_closed:
        assert os.strerror(errno.ENOTEMPTY) in capsys.readouterr().err


def test_codex_reviewer_behind_a_mise_shim_starts_in_a_read_root_holding_mise_config(
    monkeypatch, tmp_path, codex_cleanup_inputs: tuple[Path, Path]
) -> None:
    real_codex, prompt_path = codex_cleanup_inputs
    read_root = tmp_path / "read-root"
    read_root.mkdir()
    (read_root / "mise.toml").write_text('[env]\nREVIEWED_TREE = "1"\n')
    # A mise shim loads the config of its working directory before it execs.
    shim = tmp_path / "codex"
    shim.write_text(
        f'#!/bin/sh\nmise env >/dev/null || exit 1\nexec {shlex.quote(str(real_codex))} "$@"\n'
    )
    shim.chmod(0o755)
    # CI=true makes mise trust every config, which would hide the refusal.
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.chdir(tmp_path)
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "user-home"))
    monkeypatch.delenv("HARNESS_AGENT_DRIVER", raising=False)
    monkeypatch.delenv("HARNESS_MODEL_OPERATION_ID", raising=False)

    result = cli._run_codex_review_task(
        cli.ReviewTask(
            name="tests", prompt_path=prompt_path, result_path=tmp_path / "r.json", schema="{}"
        ),
        codex_bin=str(shim),
        codex_model="codex-model",
        cwd=tmp_path,
        read_root=read_root,
        logs_dir=logs_dir,
    )

    assert result.exit_code == 0, (logs_dir / "tests.stderr.log").read_text()


def test_codex_review_uses_declared_harness_driver_and_writes_request(
    monkeypatch, tmp_path
) -> None:
    packet_dir = tmp_path / "packet"
    logs_dir = packet_dir / "codex-logs"
    results_dir = packet_dir / "results"
    logs_dir.mkdir(parents=True)
    results_dir.mkdir()
    prompt_path = packet_dir / "tests.md"
    prompt_path.write_text("Review tests.")
    usage_manifest = tmp_path / "usage.json"
    monkeypatch.setenv("HARNESS_AGENT_DRIVER", "/driver")
    monkeypatch.setenv("HARNESS_MODEL_OPERATION_ID", "review-command")
    monkeypatch.setenv("HARNESS_MODEL_AUTHORITY_SHA256", "authority")
    monkeypatch.setenv("HARNESS_MODEL_USAGE_MANIFEST", str(usage_manifest))
    monkeypatch.setenv("HARNESS_MODEL_MAX_SESSIONS", "4")
    monkeypatch.setenv("HARNESS_MODEL_MAX_TOTAL_TOKENS", "400")
    monkeypatch.setenv("HARNESS_CODEX_MODEL", "harness-model")
    monkeypatch.setenv("HARNESS_CODEX_EFFORT", "medium")
    calls = []

    def fake_run(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        request = json.loads(next(logs_dir.glob("tests.driver-request-*.json")).read_text())
        Path(request["result_path"]).write_text(NO_ISSUES)
        Path(request["last_message_path"]).write_text("reviewed")
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)

    result = cli._run_codex_review_task(
        cli.ReviewTask(
            name="tests",
            prompt_path=prompt_path,
            result_path=results_dir / "tests.json",
            schema="{}",
        ),
        codex_bin="codex",
        codex_model="gpt-5.6-sol",
        cwd=tmp_path,
        read_root=tmp_path,
        logs_dir=logs_dir,
        reasoning_effort="high",
    )

    request = json.loads(next(logs_dir.glob("tests.driver-request-*.json")).read_text())
    assert len(calls) == 1
    assert calls[0][0] == "/driver"
    assert json.loads(Path(calls[0][-1]).read_text()) == request
    assert request["command_operation_id"] == "review-command"
    assert request["model_profile"]["model"] == "harness-model"
    assert request["model_profile"]["effort"] == "medium"
    assert request["budget"]["max_sessions"] == 4
    assert request["budget"]["max_total_tokens"] == 400
    assert "Review tests." in request["input"]
    assert result.exit_code == 0


def test_harness_declared_review_without_driver_fails_before_model(monkeypatch, tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    logs_dir = packet_dir / "codex-logs"
    results_dir = packet_dir / "results"
    logs_dir.mkdir(parents=True)
    results_dir.mkdir()
    prompt_path = packet_dir / "tests.md"
    prompt_path.write_text("Review tests.")
    monkeypatch.setenv("HARNESS_MODEL_OPERATION_ID", "review-command")
    monkeypatch.delenv("HARNESS_AGENT_DRIVER", raising=False)
    calls: list[list[str]] = []

    def fake_run(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)

    try:
        cli._run_codex_review_task(
            cli.ReviewTask(
                name="tests",
                prompt_path=prompt_path,
                result_path=results_dir / "tests.json",
                schema="{}",
            ),
            codex_bin="codex",
            codex_model="gpt-5.6-sol",
            cwd=tmp_path,
            read_root=tmp_path,
            logs_dir=logs_dir,
        )
    except click.ClickException:
        pass
    else:
        raise AssertionError("harness-declared review unexpectedly launched without its driver")

    assert calls == []


def test_harness_review_requires_complete_launch_contract(monkeypatch, tmp_path) -> None:
    packet_dir = tmp_path / "packet"
    logs_dir = packet_dir / "codex-logs"
    results_dir = packet_dir / "results"
    logs_dir.mkdir(parents=True)
    results_dir.mkdir()
    prompt_path = packet_dir / "tests.md"
    prompt_path.write_text("Review tests.")
    environment = {
        "HARNESS_AGENT_DRIVER": "/driver",
        "HARNESS_MODEL_OPERATION_ID": "review-command",
        "HARNESS_MODEL_AUTHORITY_SHA256": "authority",
        "HARNESS_MODEL_USAGE_MANIFEST": str(tmp_path / "usage.json"),
        "HARNESS_MODEL_MAX_SESSIONS": "4",
        "HARNESS_MODEL_MAX_TOTAL_TOKENS": "400",
        "HARNESS_CODEX_MODEL": "harness-model",
    }
    calls: list[list[str]] = []

    def fake_run(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)

    for missing in (
        "HARNESS_MODEL_OPERATION_ID",
        "HARNESS_MODEL_AUTHORITY_SHA256",
        "HARNESS_MODEL_USAGE_MANIFEST",
        "HARNESS_MODEL_MAX_SESSIONS",
        "HARNESS_MODEL_MAX_TOTAL_TOKENS",
        "HARNESS_CODEX_MODEL",
    ):
        with monkeypatch.context() as case:
            for key, value in environment.items():
                case.setenv(key, value)
            case.delenv(missing)
            try:
                cli._run_codex_review_task(
                    cli.ReviewTask(
                        name="tests",
                        prompt_path=prompt_path,
                        result_path=results_dir / "tests.json",
                        schema="{}",
                    ),
                    codex_bin="codex",
                    codex_model="ordinary-default-must-not-satisfy-harness-contract",
                    cwd=tmp_path,
                    read_root=tmp_path,
                    logs_dir=logs_dir,
                )
            except click.ClickException as error:
                assert missing in str(error)
            else:
                raise AssertionError(f"harness review launched without {missing}")

    assert calls == []


def test_local_changed_files_compares_an_orphaned_base_directly(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("orphaned-base-diff")
    repo.write("README.md", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "feature")
    repo.write("untouched.py", "kept = 1\n")
    repo.write("amended.py", "value = 1\n")
    reviewed_head = repo.commit("feat: add two files")
    repo.write("amended.py", "value = 2\n")
    repo.run("add", "-u")
    repo.run("commit", "--amend", "--no-edit")
    amended_head = repo.run("rev-parse", "HEAD").stdout.strip()
    monkeypatch.chdir(repo.path)

    files = cli._local_changed_files(base_sha=reviewed_head, reviewed_tree=amended_head)

    assert [f.filename for f in files] == ["amended.py"]


@pytest.mark.usefixtures("stub_repository_rules")
def test_branch_packet_reviews_only_the_amend_delta(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("branch-packet-amend")
    repo.write("README.md", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "feature")
    repo.write("untouched.py", "kept = 1\n")
    repo.write("amended.py", "value = 1\n")
    reviewed_head = repo.commit("feat: add two files")
    branch_point = repo.run("rev-parse", "HEAD~1").stdout.strip()
    repo.write("amended.py", "value = 2\n")
    repo.run("add", "-u")
    repo.run("commit", "--amend", "--no-edit")
    amended_head = repo.run("rev-parse", "HEAD").stdout.strip()
    monkeypatch.chdir(repo.path)

    target_id = "branch-feature-abcdef123456"
    _record_prior_run(tmp_path, target_id=target_id, head_sha=reviewed_head, branch="feature")

    packet = cli._write_branch_local_packet(
        repo="supertest-ai/supertest",
        branch="feature",
        target_id=target_id,
        base_sha=branch_point,
        head_sha=amended_head,
        reviewed_tree=repo.run("rev-parse", "HEAD^{tree}").stdout.strip(),
        output_dir=tmp_path / "packet",
    )

    # write_packet returns the manifest, which carries the decision's intent
    # and the base the reviewers are pointed at.
    assert packet.review_intent == "implementation-convergence"
    assert packet.base_sha == reviewed_head
    payload = json.loads((tmp_path / "packet" / "pr-payload.json").read_text())
    assert "amended.py" in payload["diff"]
    assert "untouched.py" not in payload["diff"]


@pytest.mark.usefixtures("stub_repository_rules")
def test_branch_packet_raises_a_diff_rule_finding_the_convergence_pass_did_not_read(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("branch-packet-diff-rule")
    repo.write(
        ".review-workflow.toml",
        "[[diff_rules]]\n"
        'paths = ["*/moon.yml"]\n'
        "pattern = '--cpus\\s+\\S+'\n"
        'title = "Width changed"\n'
        'issue = "Show the measurements."\n',
    )
    repo.write("svc/moon.yml", "tasks:\n  test:\n    command: 'nicely --cpus 2 -- pytest'\n")
    base = repo.commit("base")
    repo.run("switch", "-c", "feature")
    repo.write("svc/moon.yml", "tasks:\n  test:\n    command: 'nicely --cpus 4 -- pytest'\n")
    prior_head = repo.commit("build: change the test task")
    repo.write("app.py", "value = 1\n")
    head = repo.commit("feat: unrelated work")
    monkeypatch.chdir(repo.path)
    target_id = "branch-feature-diff-rule"
    _record_prior_run(tmp_path, target_id=target_id, head_sha=prior_head, branch="feature")

    cli._write_branch_local_packet(
        repo="supertest-ai/supertest",
        branch="feature",
        target_id=target_id,
        base_sha=base,
        head_sha=head,
        reviewed_tree=repo.run("rev-parse", "HEAD^{tree}").stdout.strip(),
        output_dir=tmp_path / "packet",
    )

    # The pass reviews only app.py; the finding still comes from the whole branch.
    assert "svc/moon.yml" not in (tmp_path / "packet" / "pr-payload.json").read_text()
    report = local_validate.validate_packet(tmp_path / "packet")
    raised = [(f.file, f.line, f.blocking) for f in report.findings if f.title == "Width changed"]
    assert raised == [("svc/moon.yml", 3, False)]
    assert "Width changed" in local_summary.render_markdown(report)


def test_diff_rules_refuse_a_base_the_checkout_does_not_have(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("diff-rules-unknown-base")
    repo.write("svc/moon.yml", "tasks: {}\n")
    head = repo.commit("base")
    monkeypatch.chdir(repo.path)

    with pytest.raises(ValueError):
        diff_findings.between("0" * 40, head)


def test_diff_rules_are_read_from_the_repository_root(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("diff-rules-from-subdirectory")
    repo.write(
        ".review-workflow.toml",
        '[[diff_rules]]\npaths = ["*/moon.yml"]\npattern = "--cpus 2"\ntitle = "W"\nissue = "I"\n',
    )
    repo.write("svc/moon.yml", "command: 'nicely --cpus 1 -- x'\n")
    base = repo.commit("base")
    repo.write("svc/moon.yml", "command: 'nicely --cpus 2 -- x'\n")
    head = repo.commit("build: widen")
    monkeypatch.chdir(repo.path / "svc")

    assert [f.file for f in diff_findings.between(base, head)] == ["svc/moon.yml"]


def test_pr_packet_refuses_a_base_ref_it_cannot_resolve(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("pr-packet-no-origin-main")
    repo.write("app.py", "value = 1\n")
    head = repo.commit("base")
    monkeypatch.chdir(repo.path)

    with pytest.raises(click.ClickException):
        cli._write_local_packet(
            repo="supertest-ai/supertest",
            pr_number=1648,
            head_sha=head,
            base_ref="origin/main",
            output_dir=tmp_path / "packet",
        )


@pytest.mark.usefixtures("stub_repository_rules")
def test_branch_packet_after_merging_main_reviews_the_branch_not_main(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("branch-packet-merge-main")
    repo.write("README.md", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "feature")
    repo.write("branch_work.py", "value = 1\n")
    reviewed_head = repo.commit("feat: branch work")
    repo.run("switch", "main")
    repo.write("main_work.py", "landed = 1\n")
    main_tip = repo.commit("feat: work that landed on main")
    repo.run("switch", "feature")
    repo.run("merge", "--no-edit", "main")
    merged_head = repo.run("rev-parse", "HEAD").stdout.strip()
    monkeypatch.chdir(repo.path)

    target_id = "branch-feature-abcdef123456"
    _record_prior_run(tmp_path, target_id=target_id, head_sha=reviewed_head, branch="feature")

    packet = cli._write_branch_local_packet(
        repo="supertest-ai/supertest",
        branch="feature",
        target_id=target_id,
        base_sha=main_tip,
        head_sha=merged_head,
        reviewed_tree=repo.run("rev-parse", "HEAD^{tree}").stdout.strip(),
        output_dir=tmp_path / "packet",
    )

    assert packet.base_sha == main_tip
    payload = json.loads((tmp_path / "packet" / "pr-payload.json").read_text())
    assert "branch_work.py" in payload["diff"]
    assert "main_work.py" not in payload["diff"]


@pytest.mark.parametrize(
    ("changed", "light"),
    [pytest.param("site/page.html", True, id="light"), pytest.param("app.py", False, id="full")],
)
def test_branch_packet_scopes_a_light_branch_to_security_and_compliance(
    tmp_path: Path, monkeypatch: MonkeyPatch, changed: str, light: bool
) -> None:
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("branch-packet-light")
    repo.write(".moon/workspace.yml", "projects:\n  site: 'site'\n")
    repo.write("site/moon.yml", "tags: ['governance-light']\n")
    base = repo.commit("base")
    repo.run("update-ref", "refs/remotes/origin/main", base)
    repo.run("switch", "-c", "feature")
    repo.write(changed, "new = 1\n")
    head = repo.commit("feat: change")
    monkeypatch.chdir(repo.path)

    cli._write_branch_local_packet(
        repo="supertest-ai/supertest",
        branch="feature",
        target_id="branch-feature-light",
        base_sha=base,
        head_sha=head,
        reviewed_tree=repo.run("rev-parse", "HEAD^{tree}").stdout.strip(),
        output_dir=tmp_path / "packet",
    )

    decision = json.loads((tmp_path / "packet" / "review-decision.json").read_text())
    light_set = set(LocalConvergenceRouting().light_specialists)
    assert (set(decision["specialists"]) == light_set) is light
    assert light_set <= set(decision["specialists"])


def test_local_commits_since_is_oldest_first(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("commits-since-order")
    repo.write("README.md", "base\n")
    base = repo.commit("base")
    repo.write("one.py", "one = 1\n")
    repo.commit("feat: one")
    repo.write("two.py", "two = 1\n")
    head = repo.commit("feat: two")
    monkeypatch.chdir(repo.path)

    commits = cli._local_commits_since(base_sha=base, head_sha=head)

    assert [c.message for c in commits] == ["feat: one", "feat: two"]
    assert commits[-1].oid == head


def _claude_specialist_task(tmp_path: Path, name: str) -> cli.ReviewTask:
    task = cli.ReviewTask(
        name=name,
        prompt_path=tmp_path / f"{name}.md",
        result_path=tmp_path / "results" / f"{name}.json",
        schema=json.dumps(extract_result.SpecialistAnswer.model_json_schema()),
    )
    task.prompt_path.write_text(f"Review {name}.")
    task.result_path.parent.mkdir()
    return task


def test_a_reviewer_that_stops_before_a_result_is_run_once_more(monkeypatch, tmp_path) -> None:
    task = _claude_specialist_task(tmp_path, "behavior")
    prompts: list[str] = []

    def fake_run(
        command: list[str], *, input: str, **_: object
    ) -> subprocess.CompletedProcess[str]:
        prompts.append(input)
        stdout = json.dumps(
            {
                "type": "result",
                "subtype": "success",
                "result": "Grep(pattern: status)",
                "total_cost_usd": 0.015,
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "cache_read_input_tokens": 300,
                },
            }
        )
        if len(prompts) == 2:
            stdout = json.dumps(
                {
                    **json.loads(claude_print_output(NO_ISSUES)),
                    "total_cost_usd": 0.025,
                    "usage": {
                        "input_tokens": 150,
                        "output_tokens": 45,
                        "cache_read_input_tokens": 400,
                    },
                }
            )
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)

    outcome = cli._run_claude_review_task(
        task,
        claude_bin="claude",
        claude_model="claude-model",
        effort="medium",
        cwd=tmp_path,
        logs_dir=tmp_path,
    )

    assert outcome.exit_code == 0
    assert len(prompts) == 2
    assert prompts[1].startswith(prompts[0]) and prompts[1] != prompts[0]
    assert json.loads(task.result_path.read_text()) == json.loads(NO_ISSUES)
    assert outcome.usage.driver == "claude"
    assert outcome.usage.model == "claude-model"
    assert outcome.usage.effort == "medium"
    assert outcome.usage.tokens == run_artifact.TokenUsage(input=250, output=65, cache_read=700)
    assert outcome.usage.cost_usd == pytest.approx(0.04)
    assert outcome.usage.duration_s >= 0.0
    assert outcome.usage.quota_block is False


def test_a_refusal_is_a_result_and_is_not_retried(monkeypatch, tmp_path) -> None:
    task = _claude_specialist_task(tmp_path, "architecture")
    calls = 0
    refusal = specialist_answer(cannot_review="the concern docs are not readable")

    def fake_run(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        return subprocess.CompletedProcess(
            command, 0, stdout=claude_print_output(refusal), stderr=""
        )

    monkeypatch.setattr(cli.subprocess, "run", fake_run)

    cli._run_claude_review_task(
        task,
        claude_bin="claude",
        claude_model="claude-model",
        cwd=tmp_path,
        logs_dir=tmp_path,
    )

    assert calls == 1
    assert json.loads(task.result_path.read_text()) == json.loads(refusal)


@pytest.mark.parametrize("box_token", [True, False], ids=["box-token", "no-box-token"])
def test_a_claude_reviewer_bills_the_box_owners_subscription_not_an_api_key(
    monkeypatch, tmp_path, box_token: bool
) -> None:
    task = _claude_specialist_task(tmp_path, "behavior")
    keys = tmp_path / "keys"
    keys.mkdir()
    if box_token:
        (keys / "claude-oauth-token").write_text("sk-ant-oat-synthetic\n")
    seen = tmp_path / "seen-env"
    claude = tmp_path / "claude"
    claude.write_text(
        "#!/usr/bin/env bash\n"
        f"printf '%s|%s' \"${{CLAUDE_CODE_OAUTH_TOKEN-<unset>}}\" "
        f'"${{ANTHROPIC_API_KEY-<unset>}}" > {seen}\n'
        f"printf '%s' '{claude_print_output(NO_ISSUES)}'\n"
    )
    claude.chmod(0o755)
    monkeypatch.setenv("AGENT_IDENTITY_KEY_DIR", str(keys))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api-synthetic")
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)

    outcome = cli._run_claude_review_task(
        task,
        claude_bin=str(claude),
        claude_model="claude-model",
        cwd=tmp_path,
        logs_dir=tmp_path,
    )

    assert outcome.exit_code == 0
    expected = "sk-ant-oat-synthetic|<unset>" if box_token else "<unset>|sk-ant-api-synthetic"
    assert seen.read_text() == expected


@pytest.fixture(scope="module")
def claude_token_dir_env(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    base = tmp_path_factory.mktemp("claude-token-dir")
    keys = base / "configured-keys"
    keys.mkdir()
    (keys / "claude-oauth-token").write_text("sk-ant-oat-config\n")
    fake_home = base / "home"
    (fake_home / ".config" / "supertest").mkdir(parents=True)
    (fake_home / ".config" / "supertest" / "claude-oauth-token").write_text("sk-ant-oat-home\n")
    claude = base / "claude"
    claude.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s|%s' \"${CLAUDE_CODE_OAUTH_TOKEN-<unset>}\" "
        '"${ANTHROPIC_API_KEY-<unset>}" > "$TEST_SEEN_ENV"\n'
        f"printf '%s' '{claude_print_output(NO_ISSUES)}'\n"
    )
    claude.chmod(0o755)
    return keys, fake_home, claude


@pytest.mark.parametrize("configured", [True, False], ids=["configured", "unconfigured"])
def test_claude_reviewer_reads_token_dir_only_from_env_or_repo_config(
    monkeypatch,
    tmp_path: Path,
    claude_token_dir_env: tuple[Path, Path, Path],
    configured: bool,
) -> None:
    keys, fake_home, claude = claude_token_dir_env
    task = _claude_specialist_task(tmp_path, "behavior")
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    if configured:
        (repo_dir / ".review-workflow.toml").write_text(f'[claude]\ntoken_dir = "{keys}"\n')
    seen = tmp_path / "seen-env"
    monkeypatch.setenv("TEST_SEEN_ENV", str(seen))
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("AGENT_IDENTITY_KEY_DIR", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api-synthetic")

    outcome = cli._run_claude_review_task(
        task,
        claude_bin=str(claude),
        claude_model="claude-model",
        cwd=repo_dir,
        logs_dir=tmp_path,
    )

    assert outcome.exit_code == 0
    expected = "sk-ant-oat-config|<unset>" if configured else "<unset>|sk-ant-api-synthetic"
    assert seen.read_text() == expected


def _follow_up_pr_checkout(monkeypatch: MonkeyPatch, tmp_path: Path) -> GitSandbox:
    """An author checkout one unpushed commit past PR #1545's head, with GitHub faked."""

    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    remote = git_sandbox_factory.create("pr-remote", bare=True)
    author = git_sandbox_factory.create("pr-author")
    author.run("remote", "add", "origin", str(remote.path))
    author.write("feature.txt", "base\n")
    base_sha = author.commit("base")
    author.run("push", "--set-upstream", "origin", "main")
    author.write("feature.txt", "reviewed\n")
    pushed_sha = author.commit("feature")
    author.run("push", "origin", f"{pushed_sha}:refs/pull/1545/head")
    author.write("feature.txt", "addressed\n")
    author.commit("address review thread")
    monkeypatch.chdir(author.path)

    def fake_run_gh(args: list[str]) -> str:
        if args[:1] == ["api"] and ".head.sha" in args:
            return f"{pushed_sha}\n"
        return json.dumps(
            {
                "title": "Feature",
                "body": "",
                "baseRefName": "main",
                "baseRefOid": base_sha,
                "headRefName": "feature",
                "headRefOid": pushed_sha,
            }
        )

    monkeypatch.setattr(cli, "run_gh", fake_run_gh)
    monkeypatch.setattr(follow_up, "run_gh", fake_run_gh)
    monkeypatch.setattr(driver_quota, "state_dir", lambda **_: tmp_path / "quota")
    return author


def _invoke_local_follow_up(tmp_path: Path, claude: Path) -> Result:
    return CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-follow-up",
            "--repo",
            "supertest-ai/supertest",
            "--pr",
            "1545",
            "--driver",
            "claude",
            "--claude-bin",
            str(claude),
            "--output-dir",
            str(tmp_path / "packet"),
        ],
    )


@pytest.mark.usefixtures("stub_repository_rules")
def test_local_follow_up_judges_unpushed_head_without_recording_a_diff_review(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    _follow_up_pr_checkout(monkeypatch, tmp_path)
    monkeypatch.delenv("HARNESS_AGENT_DRIVER", raising=False)
    monkeypatch.delenv("REVIEW_DRIVER", raising=False)
    monkeypatch.setattr(
        follow_up,
        "_fetch_threads",
        lambda owner, name, pr_number: [
            {
                "id": "PRRT_1",
                "isResolved": False,
                "path": "feature.txt",
                "line": 1,
                "comments": {
                    "nodes": [
                        {
                            "author": {"login": "github-actions[bot]"},
                            "body": "feature.txt still says reviewed",
                            "url": "https://example.test/comment-1",
                            "path": "feature.txt",
                            "line": 1,
                        }
                    ]
                },
            }
        ],
    )
    prompt_record = tmp_path / "prompt.txt"
    claude = tmp_path / "claude"
    claude.write_text(
        "#!/usr/bin/env bash\n"
        f"cat > {prompt_record}\n"
        'echo \'{"structured_output": {"verdict": "approve", "overall_assessment": "fixed", '
        '"resolved_item_ids": ["T1"], "unresolved": [], "needs_full_review": []}}\'\n'
    )
    claude.chmod(0o755)

    result = _invoke_local_follow_up(tmp_path, claude)

    assert result.exit_code == 0, result.output
    prompt = prompt_record.read_text()
    assert "feature.txt still says reviewed" in prompt
    assert "+addressed" in prompt
    assert (
        run_artifact.latest_artifact_for_pr(pr_number=1545, ledger_root=cli._ledger_root()) is None
    )


def test_local_follow_up_refuses_a_head_that_does_not_build_on_the_pr(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    author = _follow_up_pr_checkout(monkeypatch, tmp_path)
    author.run("switch", "--quiet", "--create", "unrelated", "origin/main")
    author.write("other.txt", "unrelated\n")
    author.commit("unrelated work")
    claude = tmp_path / "claude"
    claude.write_text("#!/usr/bin/env bash\nexit 1\n")
    claude.chmod(0o755)

    result = _invoke_local_follow_up(tmp_path, claude)

    assert result.exit_code != 0
    assert not (tmp_path / "packet").exists()


@pytest.mark.parametrize("exhausted", [False, True], ids=["failover", "exhausted"])
@pytest.mark.usefixtures("stub_repository_rules")
def test_local_follow_up_quota_failover_and_exhaustion(
    monkeypatch: MonkeyPatch, tmp_path: Path, codex_quota_stderr: str, exhausted: bool
) -> None:
    _follow_up_pr_checkout(monkeypatch, tmp_path)
    monkeypatch.delenv("HARNESS_AGENT_DRIVER", raising=False)
    monkeypatch.delenv("REVIEW_DRIVER", raising=False)
    monkeypatch.setattr(
        follow_up,
        "_fetch_threads",
        lambda owner, name, pr_number: [
            {
                "id": "PRRT_1",
                "isResolved": False,
                "path": "feature.txt",
                "line": 1,
                "comments": {
                    "nodes": [
                        {
                            "author": {"login": "github-actions[bot]"},
                            "body": "feature.txt still says reviewed",
                            "url": "https://example.test/comment-1",
                            "path": "feature.txt",
                            "line": 1,
                        }
                    ]
                },
            }
        ],
    )
    _write_ladder_config(preferred=["codex:codex-primary:xhigh", "claude:claude-fallback"])
    answer = json.dumps(
        {
            "verdict": "approve",
            "overall_assessment": "fixed",
            "resolved_item_ids": ["T1"],
            "unresolved": [],
            "needs_full_review": [],
        }
    )

    def fake_driver(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if command[0] == "codex" and "exec" not in command:
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="")
        if command[0] == "codex":
            return subprocess.CompletedProcess(command, 1, stdout="", stderr=codex_quota_stderr)
        if exhausted:
            return subprocess.CompletedProcess(
                command, 1, stdout="", stderr="Claude usage limit reached."
            )
        return subprocess.CompletedProcess(
            command, 0, stdout=claude_print_output(answer), stderr=""
        )

    monkeypatch.setattr(cli.subprocess, "run", _git_passes(fake_driver))

    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-follow-up",
            "--repo",
            "supertest-ai/supertest",
            "--pr",
            "1545",
            "--output-dir",
            str(packet_dir),
        ],
    )

    if exhausted:
        assert result.exit_code == cli.EXIT_DRIVER_QUOTA_EXHAUSTED, result.output
        assert "local finalize" not in result.output
    else:
        assert result.exit_code == 0, result.output
        manifest = json.loads((packet_dir / "manifest.json").read_text())
        assert manifest["review_driver"] == "claude"
        assert manifest["review_model"] == "claude-fallback"
        assert "review_effort" not in manifest


def test_a_review_pass_in_ci_is_not_published(monkeypatch, tmp_path) -> None:
    published: list[run_artifact.ReviewRun] = []
    monkeypatch.setattr(cli, "_review_run_uploader", lambda: tmp_path / "uploader.sh")
    monkeypatch.setattr(
        cli.run_artifact,
        "publish_review_run",
        lambda artifact, *, uploader, prefix="review-runs", name=None: published.append(artifact),
    )

    in_ci, local = (
        run_artifact.build_review_run(
            validation_report(head_sha=head), publication_level="level_0_local"
        )
        for head in ("ci", "local")
    )
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    cli._publish_review_run(in_ci)
    monkeypatch.delenv("GITHUB_ACTIONS")
    cli._publish_review_run(local)

    assert published == [local]


def _prior_finding(
    specialist: str, file: str, line: int, title: str, rationale: str | None = None
) -> PriorFinding:
    prior = local_packet.PriorFinding(
        id=f"{specialist}:{file}:{line}:1",
        specialist=specialist,
        priority="P3",
        file=file,
        line=line,
        title=title,
        issue=title,
        blocking=True,
        disposition="open" if rationale is None else "declined",
    )
    if rationale is not None:
        prior.rationale = rationale
    return prior


def _convergence_context(findings: list[PriorFinding]) -> local_packet.ReviewContext:
    decision = review_decision(
        "escalated",
        reason="local review loop continuing from prior local review at old123",
        base_sha="old123",
        head_sha="new123",
    )
    decision.files = [
        local_packet.ChangedFileRecord(
            filename="docs/example.md",
            status="modified",
            additions=1,
            deletions=0,
            is_test=False,
        )
    ]
    decision.commits_since_review = [
        local_packet.CommitRecord(
            oid="new123", message="docs: clarify", committed_at="2026-05-19T09:00:00Z"
        )
    ]
    decision.prior_review_context = local_packet.PriorReviewContext(
        run_id="prior-run",
        head_sha="old123",
        review_tree_sha=None,
        verdict="changes-requested",
        completed_at="2026-05-19T08:00:00Z",
        findings=findings,
    )
    return review_context(decision)


def test_a_convergence_prompt_names_an_open_finding_past_a_run_of_declines() -> None:
    declined = [
        _prior_finding(
            "coherence",
            f"apps/example/moon-{index}.yml",
            index,
            f"Declined {index}",
            rationale="answered earlier",
        )
        for index in range(8)
    ]
    still_open = _prior_finding(
        "runtime",
        "packages/review-workflow/src/review_workflow/cli.py",
        42,
        "Unresolved prior finding",
    )
    context = _convergence_context([*declined, still_open])

    rendered = prompt_module.specialist_prompt(
        context, "coherence", None, prompt_module.RepositoryRules("rules")
    )

    assert "Unresolved prior finding" in rendered


_DECLINED = recorded_finding("coherence", title="Comment names a removed path")
_SECOND_DECLINED = recorded_finding("coherence", line=2, title="Second supplied finding")


def _finalized_packet(tmp_path: Path) -> tuple[Path, Path]:
    """A packet plus the head directory its run was recorded in."""

    packet_dir = tmp_path / "run"
    packet_dir.mkdir()
    summary = validation_report(_DECLINED, head_sha="head1234567890")
    summary.target_id = "branch-demo-abc"
    recorded = run_artifact.persist_review_run(
        run_artifact.build_review_run(
            summary, publication_level=run_artifact.LOCAL_PUBLICATION_LEVEL
        ),
        packet_dir=packet_dir,
        ledger_root=cli._ledger_root(),
    )
    return packet_dir, run_artifact.reviewed_oid_dir_for(
        run_artifact.ledger_artifact_path(recorded, cli._ledger_root())
    )


def test_declining_a_finding_records_it_against_the_reviewed_head(tmp_path: Path) -> None:
    packet_dir, reviewed_dir = _finalized_packet(tmp_path)

    result = CliRunner().invoke(
        cli.main,
        [
            "local",
            "decline",
            "--packet-dir",
            str(packet_dir),
            "--finding",
            _DECLINED.id,
            "--reason",
            "editing it selects the frontend production deploy lanes",
        ],
    )

    assert result.exit_code == 0, result.output
    dispositions = run_artifact.load_dispositions(reviewed_dir)
    assert [item.id for item in dispositions] == [_DECLINED.id]
    assert "production deploy lanes" in dispositions[0].rationale


def test_declining_an_unknown_finding_refuses_and_records_nothing(tmp_path: Path) -> None:
    packet_dir, reviewed_dir = _finalized_packet(tmp_path)

    result = CliRunner().invoke(
        cli.main,
        [
            "local",
            "decline",
            "--packet-dir",
            str(packet_dir),
            "--finding",
            _SECOND_DECLINED.id,
            "--reason",
            "typo in the id",
        ],
    )

    assert result.exit_code != 0
    assert _DECLINED.id in result.output
    assert run_artifact.load_dispositions(reviewed_dir) == []


def test_declines_publish_distinct_records_separate_from_the_review(
    tmp_path: Path, monkeypatch
) -> None:
    published: list[tuple[Path, dict[str, Any]]] = []
    uploader = tmp_path / "uploader.sh"
    monkeypatch.setattr(cli, "_review_run_uploader", lambda: uploader)
    monkeypatch.setattr(run_artifact, "_now_utc", lambda: "2026-01-01T00:00:00+00:00")
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)

    def upload(command: list[str], **kwargs: object) -> None:
        payload = Path(command[2])
        published.append((Path(command[1]), json.loads(payload.read_text())))
        payload.unlink()

    monkeypatch.setattr(run_artifact.subprocess, "Popen", upload)
    packet_dir, _ = _finalized_packet(tmp_path)
    artifact = run_artifact.ReviewRun.model_validate_json(
        (packet_dir / "review-run.json").read_text()
    )
    artifact.findings.append(_SECOND_DECLINED)
    run_artifact.persist_review_run(artifact, packet_dir=packet_dir, ledger_root=cli._ledger_root())
    run_artifact.publish_review_run(artifact, uploader=uploader)
    reasons = {
        _DECLINED.id: "First supplied reason",
        _SECOND_DECLINED.id: "Second supplied reason",
    }
    for finding_id, reason in reasons.items():
        result = CliRunner().invoke(
            cli.main,
            [
                "local",
                "decline",
                "--packet-dir",
                str(packet_dir),
                "--finding",
                finding_id,
                "--reason",
                reason,
            ],
        )
        assert result.exit_code == 0, result.output

    review, first, second = published
    assert len({key for key, _ in published}) == 3
    assert first[0].parent == second[0].parent
    assert first[0].parent != review[0].parent
    for _, record in (first, second):
        assert record["rationale"] == reasons[record["finding_id"]]
        assert record["head_sha"] == artifact.head_sha
    assert {record["finding_id"] for _, record in (first, second)} == set(reasons)


def _approved_prior(head_sha: str) -> run_artifact.LedgerEntry:
    return run_artifact.LedgerEntry(
        run_id="prior-run",
        completed_at="2026-05-19T08:00:00+00:00",
        head_sha=head_sha,
        verdict="approve",
        status="complete",
        valid=True,
    )


def _rebase_fixture_branch(repo: GitSandbox, *, change: str, tail: str) -> str:
    merge = change.startswith("merge-")
    change = change.removeprefix("merge-")
    conflict = change in {"conflict", "pr-conflict"}
    repo.run("switch", "main")
    repo.write("upstream.txt", "upstream\n")
    if conflict:
        repo.write("one.py", "value = 2\n" + tail)
    if change == "outside-hunk":
        repo.write("one.py", "value = 0\n" + tail + "upstream = True\n")
    new_base = repo.commit("advance base")
    repo.run("switch", "feature")
    verb = "merge" if merge else "rebase"
    rebase = repo.run(verb, "main", check=False)
    if conflict:
        assert repo.run("diff", "--name-only", "--diff-filter=U").stdout.splitlines() == [
            "one.py"
        ], rebase.stderr
        repo.write("one.py", "value = 3\n" + tail)
        repo.run("add", "one.py")
        repo.run("-c", "core.editor=true", verb, "--continue")
    else:
        assert rebase.returncode == 0, rebase.stderr
    if change == "added":
        repo.write("four.py", "value = 4\n")
        repo.commit("new file during rebase")
    if change == "removed":
        repo.write("one.py", "value = 0\n" + tail)
        repo.commit("drop a file from the branch diff")
    return new_base


def _write_rebased_pr_packet(
    repo: GitSandbox, monkeypatch: MonkeyPatch, new_base: str, output_dir: Path
) -> local_packet.PacketManifest:
    head = _head(repo)
    monkeypatch.setattr(
        cli,
        "classify_review_from_github",
        lambda *args, **kwargs: ReviewDecision(
            mode="first",
            reason="first review",
            specialists=("behavior",),
            prior_bot_inline_comments=0,
            prior_bot_pr_comments=0,
            latest_bot_verdict=None,
            latest_bot_activity=None,
            base_sha=new_base,
            head_sha=head,
            files=(),
            commits_since_review=(),
        ),
    )
    monkeypatch.setattr(
        cli,
        "run_gh",
        lambda args: json.dumps(
            {
                "title": "Review rebase",
                "base": {"ref": "main", "sha": new_base},
                "head": {"ref": "feature", "sha": head},
            }
        ),
    )
    return cli._write_local_packet(
        repo="supertest-ai/supertest",
        pr_number=1648,
        head_sha=head,
        base_ref=new_base,
        output_dir=output_dir,
    )


def _assert_rebase_blocker_is_reported(
    output_dir: Path, manifest: local_packet.PacketManifest
) -> None:
    result_dir = output_dir / "results"
    for prompt_path in manifest.prompt_paths:
        specialist = Path(prompt_path).stem
        (result_dir / f"{specialist}.json").write_text(
            specialist_answer(finding("two.py", 1, "medium", "The value breaks the caller."))
            if specialist == "runtime"
            else specialist_answer()
        )
    report = local_validate.validate_packet(output_dir)
    assert report.verdict == "changes-requested"
    assert any(item.file == "two.py" for item in report.findings)


@pytest.mark.usefixtures("stub_repository_rules")
@pytest.mark.parametrize("pr_number", [None, 1648], ids=["same-tree-rejection", "tied-pr-verdicts"])
def test_rebase_cannot_carry_an_approval_past_a_rejection(
    tmp_path: Path, monkeypatch: MonkeyPatch, pr_number: int | None
) -> None:
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("rebase-ledger")
    repo.write("README.md", "base\n")
    old_base = repo.commit("base")
    repo.run("switch", "-c", "feature")
    repo.write("a.py", "value = 1\n")
    repo.write("b.py", "value = 2\n")
    approved_head = repo.commit("reviewed")
    repo.run("rm", "b.py")
    rejected_head = repo.commit("drop b")
    monkeypatch.chdir(repo.path)
    blocker = recorded_finding("runtime", "a.py", title="Value breaks its caller")
    for head, findings, run_id in (
        (approved_head, (), "z-approval"),
        (rejected_head, (blocker,), "a-rejection"),
    ):
        summary = validation_report(*findings, head_sha=head)
        summary.pr_number = pr_number
        summary.branch = "feature"
        summary.target_type = "branch" if pr_number is None else "pr"
        summary.target_id = f"branch-feature-{old_base[:12]}" if pr_number is None else None
        summary.branch_base_sha = old_base
        summary.review_tree_sha = repo.run("rev-parse", f"{head}^{{tree}}").stdout.strip()
        completed_at = (
            "2026-05-19T09:00:00+00:00"
            if findings and pr_number is None
            else "2026-05-19T08:00:00+00:00"
        )
        artifact = run_artifact.build_review_run(
            summary,
            publication_level=run_artifact.LOCAL_PUBLICATION_LEVEL,
            completed_at=completed_at,
        )
        artifact.run_id = run_id
        run_artifact.persist_review_run(
            artifact, packet_dir=tmp_path / run_id, ledger_root=cli._ledger_root()
        )

    repo.run("switch", "main")
    repo.run("commit", "--allow-empty", "-m", "advance main without changing its tree")
    base = _head(repo)
    repo.run("switch", "feature")
    repo.run("rebase", "main")
    head = _head(repo)
    if pr_number is None:
        output_dir = tmp_path / "packet"
        cli._write_branch_local_packet(
            repo="supertest-ai/supertest",
            branch="feature",
            target_id=f"branch-feature-{base[:12]}",
            base_sha=base,
            head_sha=head,
            reviewed_tree=repo.run("write-tree").stdout.strip(),
            output_dir=output_dir,
        )
        decision = local_packet.ReviewDecisionRecord.model_validate_json(
            (output_dir / "review-decision.json").read_text()
        )
    else:
        decision, _ = cli._apply_local_convergence_context(
            decision=review_decision("first", reason="no GitHub review", head_sha=head),
            pr_number=pr_number,
            head_sha=head,
            base_ref=base,
        )
    assert decision.mode == "first"
    assert decision.prior_review_context is None


@pytest.mark.usefixtures("stub_repository_rules")
@pytest.mark.parametrize(
    ("change", "prior_verdict"),
    [
        ("conflict", "approve"),
        ("conflict", "changes-requested"),
        ("pr-conflict", "approve"),
        ("outside-hunk", "approve"),
        ("sibling", "approve"),
        ("clean", "approve"),
        ("clean", "changes-requested"),
        ("added", "approve"),
        ("removed", "approve"),
        ("conflict", None),
        ("merge-conflict", "approve"),
        ("merge-pr-conflict", "approve"),
        ("merge-clean", "approve"),
        ("merge-clean", "changes-requested"),
    ],
)
def test_rebase_packet_preserves_review_of_the_same_file_patches(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    change: str,
    prior_verdict: Literal["approve", "changes-requested"] | None,
) -> None:
    update, change = change, change.removeprefix("merge-")
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("rebase")
    paths = ("one.py", "two.py", "three.py")
    tail = "padding = 0\n" * 6
    for path in paths:
        repo.write(path, "value = 0\n" + tail)
    old_base = repo.commit("base")
    repo.run("switch", "-c", "feature")
    for path in paths:
        repo.write(path, "value = 1\n" + tail)
    old_head = repo.commit("reviewed work")
    monkeypatch.chdir(repo.path)
    prior_finding = recorded_finding(
        "runtime", "two.py", severity="medium" if prior_verdict == "changes-requested" else "low"
    )
    declined = recorded_finding("behavior", "three.py")
    prior_branch = "feature-wip" if change == "sibling" else "feature"
    changed_decline = recorded_finding("behavior", "one.py", title="Previous concern in one.py")
    if prior_verdict is not None:
        summary = validation_report(prior_finding, head_sha=old_head)
        summary.pr_number = None
        summary.target_type = "branch"
        summary.branch = prior_branch
        summary.target_id = f"branch-{prior_branch}-{old_base[:12]}"
        summary.branch_base_sha = old_base
        summary.review_tree_sha = repo.run("write-tree").stdout.strip()
        if change == "pr-conflict":
            summary.pr_number = 1648
            summary.target_id = None
            summary.target_type = "pr"
            summary.review_tree_sha = None
        summary.dismissed_findings = [
            run_artifact.DismissedFinding(
                id=item.id, finding=item, rationale="Covered at the boundary."
            )
            for item in (declined, changed_decline)
        ]
        summary.dismissal_count = 2
        run_artifact.persist_review_run(
            run_artifact.build_review_run(
                summary, publication_level=run_artifact.LOCAL_PUBLICATION_LEVEL
            ),
            packet_dir=tmp_path / "prior-packet",
            ledger_root=cli._ledger_root(),
        )

    new_base = _rebase_fixture_branch(repo, change=update, tail=tail)

    output_dir = tmp_path / "packet"
    if change == "pr-conflict":
        manifest = _write_rebased_pr_packet(repo, monkeypatch, new_base, output_dir)
    else:
        manifest = cli._write_branch_local_packet(
            repo="supertest-ai/supertest",
            branch="feature",
            target_id=f"branch-feature-{new_base[:12]}",
            base_sha=new_base,
            head_sha=_head(repo),
            reviewed_tree=repo.run("write-tree").stdout.strip(),
            output_dir=output_dir,
        )
    decision = local_packet.ReviewDecisionRecord.model_validate_json(
        (output_dir / "review-decision.json").read_text()
    )
    if change == "sibling" or prior_verdict != "approve":
        assert {file.filename for file in decision.files} == set(paths)
        assert decision.mode == "first"
        assert decision.prior_review_context is None
        if prior_verdict == "changes-requested":
            _assert_rebase_blocker_is_reported(output_dir, manifest)
        return

    changed = {
        "added": "four.py",
        "conflict": "one.py",
        "pr-conflict": "one.py",
        "outside-hunk": "one.py",
    }.get(change)
    assert [file.filename for file in decision.files] == ([changed] if changed else [])
    assert decision.latest_bot_verdict == prior_verdict
    assert decision.prior_review_context is not None
    expected_context = {
        prior_finding.id: "open",
        declined.id: "declined",
    }
    if changed != "one.py" and change != "removed":
        expected_context[changed_decline.id] = "declined"
    assert {
        item.id: item.disposition for item in decision.prior_review_context.findings
    } == expected_context
    if not changed:
        assert manifest.kind == "none"
    else:
        assert manifest.kind == "specialist"
        diff = local_packet.PrPayload.model_validate_json(
            (output_dir / "pr-payload.json").read_text()
        ).diff
        assert f"diff --git a/{changed} b/{changed}" in diff
        assert "two.py" not in diff
        assert "three.py" not in diff
        assert "upstream.txt" not in diff


def test_a_rejected_prior_corrects_the_prose_that_says_none_was_found() -> None:
    decision = cli._record_no_baseline(
        review_decision("first", reason="no prior bot review found"),
        ["anchor_orphaned"],
        _approved_prior("3e20b07dabcdef"),
    )

    assert "3e20b07dabcd" in decision.reason
    assert "no prior bot review found" not in decision.reason
    assert decision.baseline_miss_cause == "anchor_orphaned"


def test_a_branch_with_no_changes_keeps_its_own_reason() -> None:
    decision = cli._record_no_baseline(
        review_decision("no_review", reason="branch `demo` has no changes from base abc123456789"),
        ["anchor_orphaned"],
        _approved_prior("3e20b07dabcdef"),
    )

    assert decision.reason == "branch `demo` has no changes from base abc123456789"


@pytest.mark.usefixtures("stub_repository_rules")
def test_a_written_packet_carries_why_its_baseline_was_rejected(monkeypatch, tmp_path) -> None:
    repo = _checkout(tmp_path, monkeypatch, branch="demo")
    base = repo.run("rev-parse", "origin/main").stdout.strip()
    head = _head(repo)
    orphan = _orphan(repo)
    prior_artifact = _approved_prior(orphan)

    monkeypatch.setattr(
        cli.run_artifact, "latest_artifact_for_target", lambda **kwargs: prior_artifact
    )
    output_dir = tmp_path / "packet"

    cli._write_branch_local_packet(
        repo="supertest-ai/supertest",
        branch="demo",
        target_id=f"branch-demo-{base[:12]}",
        base_sha=base,
        head_sha=head,
        reviewed_tree=repo.run("rev-parse", "HEAD^{tree}").stdout.strip(),
        output_dir=output_dir,
    )

    decision = json.loads((output_dir / "review-decision.json").read_text())
    assert decision["mode"] == "first"
    assert decision["baseline_miss_cause"] == "anchor_orphaned"
    assert decision["rejected_prior"]["head_sha"] == orphan


def test_a_pull_request_refuses_a_reviewed_head_this_history_orphaned(
    monkeypatch, tmp_path
) -> None:
    repo = _checkout(tmp_path, monkeypatch)
    orphan = _orphan(repo)
    prior = _approved_prior(orphan)
    monkeypatch.setattr(cli.run_artifact, "latest_artifact_for_pr", lambda **_: prior)

    decision, _ = cli._apply_local_convergence_context(
        decision=review_decision("first", reason="no prior bot review found"),
        pr_number=1648,
        head_sha=_head(repo),
        base_ref="origin/main",
    )

    assert decision.mode == "first"
    assert decision.baseline_miss_cause == "anchor_orphaned"
    assert decision.rejected_prior is not None
    assert decision.rejected_prior.head_sha == orphan


@pytest.mark.usefixtures("stub_repository_rules")
def test_pr_convergence_packet_diffs_from_prior_reviewed_tree_and_includes_branch_deletions(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("pr-convergence-delta")
    repo.write("README.md", "base\n")
    base = repo.commit("base")
    repo.run("switch", "-c", "feature")
    repo.write("kept.py", "KEPT = 'from first commit'\n")
    repo.write("tools/review.sh", "#!/usr/bin/env bash\necho old wrapper behavior\n")
    prior_head = repo.commit("feat: add kept module and review wrapper")
    prior_tree = repo.run("rev-parse", f"{prior_head}^{{tree}}").stdout.strip()
    monkeypatch.chdir(repo.path)

    summary = validation_report(head_sha=prior_head)
    summary.pr_number = 14
    summary.target_type = "pr"
    summary.target_id = None
    summary.branch = None
    summary.branch_base_sha = base
    summary.review_tree_sha = prior_tree
    run_artifact.persist_review_run(
        run_artifact.build_review_run(
            summary, publication_level=run_artifact.LOCAL_PUBLICATION_LEVEL
        ),
        packet_dir=tmp_path / "prior-packet",
        ledger_root=cli._ledger_root(),
    )

    repo.run("rm", "tools/review.sh")
    repo.write("new_module.py", "".join(f"line_{i} = {i}\n" for i in range(220)))
    head = repo.commit("refactor: replace wrapper with direct CLI")
    head_tree = repo.run("rev-parse", f"{head}^{{tree}}").stdout.strip()

    monkeypatch.setattr(
        cli,
        "classify_review_from_github",
        lambda *args, **kwargs: classify.ReviewDecision(
            mode="first",
            review_intent="implementation-discovery",
            reason="no prior bot review found",
            specialists=cli.DEFAULT_FULL_SPECIALISTS,
            prior_bot_inline_comments=0,
            prior_bot_pr_comments=0,
            latest_bot_verdict=None,
            latest_bot_activity=None,
            base_sha=None,
            head_sha=head,
            files=(),
            commits_since_review=(),
        ),
    )

    def fake_gh(args: list[str]) -> str:
        if args == ["api", "repos/jkp/coord/pulls/14"]:
            return json.dumps(
                {
                    "title": "Replace review wrapper",
                    "body": "Removes tools/review.sh.",
                    "base": {"ref": "main", "sha": base},
                    "head": {"ref": "feature", "sha": head},
                }
            )
        pytest.fail(f"Unexpected gh call during bounded PR convergence: {args}")

    monkeypatch.setattr(cli, "run_gh", fake_gh)

    output_dir = tmp_path / "packet"
    manifest = cli._write_local_packet(
        repo="jkp/coord",
        pr_number=14,
        head_sha=head,
        reviewed_tree=head_tree,
        base_ref=base,
        output_dir=output_dir,
    )

    assert manifest.mode == "escalated"
    assert manifest.review_intent == "implementation-convergence"
    assert manifest.base_sha == prior_tree
    assert manifest.branch_base_sha == base
    payload = local_packet.PrPayload.model_validate_json(
        (output_dir / "pr-payload.json").read_text()
    )
    assert "--- a/tools/review.sh" in payload.diff
    assert "-echo old wrapper behavior" in payload.diff
    assert "new_module.py" in payload.diff
    assert "kept.py" not in payload.diff
    behavior_prompt = (output_dir / "prompts" / "behavior.md").read_text()
    assert "-echo old wrapper behavior" in behavior_prompt
    assert prior_tree in behavior_prompt
    assert not any("kept-py" in path for path in manifest.prompt_paths)


_RELAXED_ROUTING_TOML = """\
[local_convergence]
full_specialists = ["tests"]
default_specialists = ["tests"]

[[local_convergence.rules]]
name = "skip-everything"
match = "all"
paths = ["*"]
specialists = []
"""

_STRICT_BASE_ROUTING_TOML = """\
[local_convergence]
full_specialists = ["security", "behavior", "tests", "clarity"]
default_specialists = ["behavior", "tests"]

[[local_convergence.rules]]
name = "source"
paths = ["src/**"]
specialists = ["security", "behavior"]
"""


@pytest.mark.usefixtures("stub_repository_rules")
@pytest.mark.parametrize("base_has_config", [True, False])
def test_pr_first_pass_routing_reads_branch_base_not_working_tree(
    tmp_path: Path, monkeypatch: MonkeyPatch, base_has_config: bool
) -> None:
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("pr-first-pass-routing")
    repo.write("src/app.py", "VALUE = 1\n")
    if base_has_config:
        repo.write(".review-workflow.toml", _STRICT_BASE_ROUTING_TOML)
    base = repo.commit("base")

    repo.run("switch", "-c", "feature")
    repo.write(".review-workflow.toml", _RELAXED_ROUTING_TOML)
    repo.write("src/app.py", "VALUE = 2\n")
    head = repo.commit("feat: relax own routing alongside code change")
    head_tree = repo.run("rev-parse", f"{head}^{{tree}}").stdout.strip()
    monkeypatch.chdir(repo.path)

    def fake_gh_json(args: list[str], **_: object) -> object:
        endpoint = args[1] if len(args) > 1 else ""
        if endpoint.endswith("/pulls/42/commits"):
            return [
                {
                    "sha": head,
                    "commit": {
                        "message": "feat: relax own routing alongside code change",
                        "committer": {"date": "2026-12-04T12:00:00Z"},
                    },
                }
            ]
        if endpoint.endswith("/pulls/42/files"):
            return [
                {
                    "filename": ".review-workflow.toml",
                    "status": "modified",
                    "additions": 8,
                    "deletions": 2,
                },
                {"filename": "src/app.py", "status": "modified", "additions": 1, "deletions": 1},
            ]
        return []

    def fake_run_gh(args: list[str]) -> str:
        if args == ["api", "repos/supertest-ai/supertest/pulls/42"]:
            return json.dumps(
                {
                    "title": "Relax routing",
                    "body": "Attempts to skip review.",
                    "base": {"ref": "main", "sha": base},
                    "head": {"ref": "feature", "sha": head},
                }
            )
        pytest.fail(f"Unexpected gh call: {args}")

    monkeypatch.setattr(classify, "_gh_json", fake_gh_json)
    monkeypatch.setattr(cli, "run_gh", fake_run_gh)
    monkeypatch.setattr(
        follow_up,
        "_pr_diff",
        lambda pr_number, repo_name, pr: "diff --git a/src/app.py b/src/app.py\n+VALUE = 2\n",
    )

    output_dir = tmp_path / "packet"
    manifest = cli._write_local_packet(
        repo="supertest-ai/supertest",
        pr_number=42,
        head_sha=head,
        reviewed_tree=head_tree,
        base_ref=base,
        output_dir=output_dir,
    )

    decision = local_packet.ReviewDecisionRecord.model_validate_json(
        (output_dir / "review-decision.json").read_text()
    )
    assert manifest.mode == "first"
    if base_has_config:
        assert decision.specialists == ["security", "behavior", "tests", "clarity"]
    else:
        expected = classify.classify_review(
            prior_bot_inline_comments=0,
            prior_bot_pr_comments=0,
            latest_bot_activity=None,
            base_sha=None,
            head_sha=head,
            files=(
                ReviewChangedFile(".review-workflow.toml", "modified", additions=8, deletions=2),
                ReviewChangedFile("src/app.py", "modified", additions=1, deletions=1),
            ),
            commits_since_review=(),
            routing=LocalConvergenceRouting(),
        )
        assert decision.specialists == list(expected.specialists)


@pytest.mark.usefixtures("stub_repository_rules")
@pytest.mark.parametrize("base_has_config", [True, False])
def test_pr_convergence_routing_reads_branch_base_not_prior_pr_commit(
    tmp_path: Path, monkeypatch: MonkeyPatch, base_has_config: bool
) -> None:
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create(f"pr-convergence-{base_has_config}")
    repo.write("src/app.py", "VALUE = 1\n")
    if base_has_config:
        repo.write(".review-workflow.toml", _STRICT_BASE_ROUTING_TOML)
    base = repo.commit("base")

    repo.run("switch", "-c", "feature")
    repo.write(".review-workflow.toml", _RELAXED_ROUTING_TOML)
    repo.write("src/app.py", "VALUE = 2\n")
    prior_head = repo.commit("feat: round 1 relaxes routing")
    prior_tree = repo.run("rev-parse", f"{prior_head}^{{tree}}").stdout.strip()
    monkeypatch.chdir(repo.path)

    summary = validation_report(head_sha=prior_head)
    summary.pr_number = 42
    summary.target_type = "pr"
    summary.target_id = None
    summary.branch = None
    summary.branch_base_sha = base
    summary.review_tree_sha = prior_tree
    run_artifact.persist_review_run(
        run_artifact.build_review_run(
            summary, publication_level=run_artifact.LOCAL_PUBLICATION_LEVEL
        ),
        packet_dir=tmp_path / "prior-packet",
        ledger_root=cli._ledger_root(),
    )

    repo.write("src/app.py", "VALUE = 3\n")
    head = repo.commit("fix: round 2 code change")
    head_tree = repo.run("rev-parse", f"{head}^{{tree}}").stdout.strip()

    monkeypatch.setattr(
        cli,
        "classify_review_from_github",
        lambda *args, **kwargs: classify.ReviewDecision(
            mode="first",
            review_intent="implementation-discovery",
            reason="no prior bot review found",
            specialists=cli.DEFAULT_FULL_SPECIALISTS,
            prior_bot_inline_comments=0,
            prior_bot_pr_comments=0,
            latest_bot_verdict=None,
            latest_bot_activity=None,
            base_sha=None,
            head_sha=head,
            files=(),
            commits_since_review=(),
        ),
    )
    monkeypatch.setattr(
        cli,
        "run_gh",
        lambda args: json.dumps(
            {
                "title": "Round 2",
                "body": "Follow-up commit.",
                "base": {"ref": "main", "sha": base},
                "head": {"ref": "feature", "sha": head},
            }
        ),
    )

    output_dir = tmp_path / "packet"
    manifest = cli._write_local_packet(
        repo="supertest-ai/supertest",
        pr_number=42,
        head_sha=head,
        reviewed_tree=head_tree,
        base_ref=base,
        output_dir=output_dir,
    )

    decision = local_packet.ReviewDecisionRecord.model_validate_json(
        (output_dir / "review-decision.json").read_text()
    )
    assert manifest.mode == "escalated"
    assert manifest.review_intent == "implementation-convergence"
    assert decision.specialists == ["delta", "clarity"]


def test_codex_review_task_parses_turn_completed_usage(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HARNESS_AGENT_DRIVER", raising=False)
    monkeypatch.delenv("HARNESS_MODEL_OPERATION_ID", raising=False)
    packet_dir = tmp_path / "packet"
    logs_dir = packet_dir / "codex-logs"
    logs_dir.mkdir(parents=True)
    prompt_path = packet_dir / "tests.md"
    prompt_path.write_text("Review tests.")
    result_path = packet_dir / "tests.json"

    def fake_run(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        Path(command[command.index("--output-last-message") + 1]).write_text(NO_ISSUES)
        stdout = "\n".join(
            [
                json.dumps({"type": "thread.started", "thread_id": "t1"}),
                json.dumps(
                    {
                        "type": "turn.completed",
                        "usage": {
                            "input_tokens": 800,
                            "cached_input_tokens": 600,
                            "output_tokens": 50,
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "turn.completed",
                        "usage": {
                            "input_tokens": 900,
                            "cached_input_tokens": 850,
                            "output_tokens": 70,
                        },
                    }
                ),
            ]
        )
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    monkeypatch.setattr(cli, "_codex_executable_dir", lambda _bin: None)

    outcome = cli._run_codex_review_task(
        cli.ReviewTask(name="tests", prompt_path=prompt_path, result_path=result_path, schema="{}"),
        codex_bin="codex",
        codex_model="codex-model",
        reasoning_effort="high",
        cwd=tmp_path,
        read_root=tmp_path,
        logs_dir=logs_dir,
    )

    assert outcome.exit_code == 0
    assert json.loads(result_path.read_text()) == json.loads(NO_ISSUES)
    assert outcome.usage.driver == "codex"
    assert outcome.usage.model == "codex-model"
    assert outcome.usage.effort == "high"
    assert outcome.usage.tokens == run_artifact.TokenUsage(input=1700, output=120, cache_read=1450)
    assert outcome.usage.cost_usd is None
    assert outcome.usage.duration_s >= 0.0
    assert outcome.usage.quota_block is False


def test_scripted_review_records_triage_and_specialist_usage_into_review_run(
    monkeypatch, tmp_path: Path
) -> None:
    repo, base = _base_with_rules(tmp_path, monkeypatch)
    repo.write("change.py", "changed = True\n")
    head = repo.commit("change to review")

    def fake_claude(
        command: list[str], *, input: str, **_: object
    ) -> subprocess.CompletedProcess[str]:
        if "You are the triage reviewer" in input:
            answer = triage_answer(
                {
                    "tests": TriageVerdict(True, "code changed"),
                    "security": TriageVerdict(False, "no security boundary"),
                    "architecture": TriageVerdict(False, "single file"),
                    "behavior": TriageVerdict(False, "trivial"),
                    "coherence": TriageVerdict(False, "no docs"),
                    "compliance": TriageVerdict(False, "no personal data"),
                    "economy": TriageVerdict(False, "no cost impact"),
                }
            )
            payload = {
                "type": "result",
                "subtype": "success",
                "total_cost_usd": 0.005,
                "usage": {
                    "input_tokens": 300,
                    "output_tokens": 40,
                    "cache_read_input_tokens": 100,
                },
                "structured_output": json.loads(answer),
            }
        else:
            payload = {
                "type": "result",
                "subtype": "success",
                "total_cost_usd": 0.02,
                "usage": {
                    "input_tokens": 1000,
                    "output_tokens": 90,
                    "cache_read_input_tokens": 500,
                },
                "structured_output": json.loads(NO_ISSUES),
            }
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(cli, "run_gh", lambda *_, **__: pytest.fail("must not call gh"))
    monkeypatch.setattr(cli.subprocess, "run", _git_passes(fake_claude))
    ladder_file = tmp_path / "xdg-config" / "review-workflow" / "config.toml"
    ladder_file.parent.mkdir(parents=True)
    ladder_file.write_text('[models]\npreferred = ["claude:test-model:high"]\n')

    packet_dir = tmp_path / "packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--head",
            head,
            "--base",
            base,
            "--output-dir",
            str(packet_dir),
            "--driver",
            "claude",
        ],
    )

    assert result.exit_code == 0, result.output
    usage_file = json.loads((packet_dir / "usage.json").read_text())
    review_run = json.loads((packet_dir / "review-run.json").read_text())
    local_summary_json = json.loads((packet_dir / "local-summary.json").read_text())
    assert review_run["usage"] == usage_file
    assert "usage" not in local_summary_json["review_run"]
    assert "triage" in usage_file
    assert "tests" in usage_file
    assert usage_file["triage"]["tokens"] == {"input": 300, "output": 40, "cache_read": 100}
    assert usage_file["triage"]["cost_usd"] == pytest.approx(0.005)
    assert usage_file["tests"]["tokens"] == {"input": 1000, "output": 90, "cache_read": 500}
    assert usage_file["tests"]["cost_usd"] == pytest.approx(0.02)
