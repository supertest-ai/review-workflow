from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner
from conftest import (
    NO_ISSUES,
    TriageVerdict,
    claude_print_output,
    finding,
    follow_up_context,
    follow_up_result,
    packet_manifest,
    review_context,
    review_decision,
    specialist_answer,
    triage_answer,
    write_manifest,
)
from pytest_git_guard import GitSandbox, GitSandboxFactory
from review_workflow import (
    cli,
    driver_quota,
    follow_up,
    ladder,
    local_packet,
    local_summary,
    local_validate,
    run_artifact,
)
from review_workflow.follow_up import FollowUpAnswer

if TYPE_CHECKING:
    from pathlib import Path

    from _pytest.monkeypatch import MonkeyPatch
    from review_workflow.classify import ReviewMode


@pytest.fixture(autouse=True)
def _clear_ambient_runner_env(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("HARNESS_AGENT_DRIVER", raising=False)


def _repo_with_command(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    script_body: str,
    *,
    paths: tuple[str, ...] = ("docs/SYSTEM-MAP.html", "src/**"),
    name: str = "system-map",
) -> tuple[GitSandbox, str]:
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create(f"cmd-{name}")
    repo.write("AGENTS.md", "Tests assert runtime behaviour.\n")
    repo.write(
        ".review-workflow.toml",
        f"""
[local_convergence]
default_specialists = ["tests"]

[[command_specialists]]
name = {json.dumps(name)}
paths = {json.dumps(list(paths))}
command = [{json.dumps(sys.executable)}, "tools/gate.py"]
""",
    )
    repo.write("tools/gate.py", script_body)
    repo.write("src/app.py", "def value() -> int:\n    return 1\n")
    repo.write("README.md", "# Repo\n")
    base = repo.commit("base")
    monkeypatch.chdir(repo.path)
    return repo, base


def _fake_claude_bin(tmp_path: Path, *, answer: str = NO_ISSUES) -> Path:
    script = tmp_path / "fake-claude"
    script.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint({claude_print_output(answer)!r})\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


@pytest.mark.usefixtures("stub_repository_rules")
def test_command_specialist_selection_merge_base_rereview_triage_and_non_specialist_packets(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    repo, base = _repo_with_command(
        tmp_path, monkeypatch, 'import sys\nprint(\'{"cannot_review": null, "findings": []}\')\n'
    )
    # A PR that adds a new command specialist on the branch is NOT gated by it until merged.
    repo.write(
        ".review-workflow.toml",
        """
[local_convergence]
default_specialists = ["tests"]

[[command_specialists]]
name = "system-map"
paths = ["docs/SYSTEM-MAP.html", "src/**"]
command = ["python3", "tools/gate.py"]

[[command_specialists]]
name = "branch-only-gate"
paths = ["src/**"]
command = ["python3", "tools/gate.py"]
""",
    )
    repo.write("src/app.py", "def value() -> int:\n    return 2\n")
    first_head = repo.commit("feat: change src")
    first_tree = repo.run("rev-parse", f"{first_head}^{{tree}}").stdout.strip()

    first_packet = tmp_path / "packet-first"
    manifest = cli._write_branch_local_packet(
        repo="supertest-ai/supertest",
        branch="feature",
        target_id="branch-feature",
        base_sha=base,
        head_sha=first_head,
        reviewed_tree=first_tree,
        output_dir=first_packet,
    )
    assert manifest.command_specialists == ["system-map"]
    assert all("system-map" not in path for path in manifest.prompt_paths)
    assert (
        "system-map"
        not in json.loads((first_packet / "review-decision.json").read_text())["specialists"]
    )

    # Triage cannot remove command specialists.
    triage_file = first_packet / "triage-result.json"
    decision = local_packet.ReviewDecisionRecord.model_validate_json(
        (first_packet / "review-decision.json").read_text()
    )
    triage_file.write_text(
        triage_answer(
            {
                name: TriageVerdict(engage=(name == "tests"), reason="checked")
                for name in decision.specialists
                if name != "clarity"
            }
        )
    )
    triaged = CliRunner().invoke(
        cli.main,
        ["triage", "apply", "--packet-dir", str(first_packet), "--result", str(triage_file)],
    )
    assert triaged.exit_code == 0, triaged.output
    assert json.loads((first_packet / "manifest.json").read_text())["command_specialists"] == [
        "system-map"
    ]

    # Finalize first round so the next commit enters convergence re-review.
    for path in json.loads((first_packet / "manifest.json").read_text())["prompt_paths"]:
        stem = (first_packet / path).stem
        (first_packet / "results" / f"{stem}.json").write_text(NO_ISSUES)
    (first_packet / "results" / "system-map.json").write_text(NO_ISSUES)
    finalized = CliRunner().invoke(
        cli.main, ["local", "finalize", "--packet-dir", str(first_packet)]
    )
    assert finalized.exit_code == 0, finalized.output

    # Commit 2 touches ONLY a non-matching file (README.md); command specialist stays selected.
    repo.write("README.md", "# Repo\n\nUpdated docs.\n")
    second_head = repo.commit("docs: update readme")
    second_tree = repo.run("rev-parse", f"{second_head}^{{tree}}").stdout.strip()
    second_packet = tmp_path / "packet-rereview"
    rereview = cli._write_branch_local_packet(
        repo="supertest-ai/supertest",
        branch="feature",
        target_id="branch-feature",
        base_sha=base,
        head_sha=second_head,
        reviewed_tree=second_tree,
        output_dir=second_packet,
    )
    assert rereview.review_intent == "implementation-convergence"
    assert rereview.command_specialists == ["system-map"]
    assert "src/app.py" not in (second_packet / "pr-payload.json").read_text()

    # Manual packets execute command specialists via `local run-commands`.
    run_cmd = CliRunner().invoke(
        cli.main,
        ["local", "run-commands", "--packet-dir", str(second_packet)],
    )
    assert run_cmd.exit_code == 0, run_cmd.output
    assert (second_packet / "results" / "system-map.json").exists()

    # A no_review pass that read no change since the last review lists no command specialists.
    no_review_decision = review_decision("no_review", head_sha=second_head)
    no_review_ctx = review_context(no_review_decision).model_copy(
        update={"branch_base_sha": base, "review_tree_sha": second_tree}
    )
    no_review_manifest = local_packet.write_packet(
        context=no_review_ctx,
        decision=no_review_decision,
        pr_payload=None,
        output_dir=tmp_path / "packet-none",
    )
    assert no_review_manifest.command_specialists == []
    # The summary still says why the gate did not run.
    no_review_report = local_validate.validate_packet(tmp_path / "packet-none")
    assert "system-map" in local_summary.render_markdown(no_review_report)


@pytest.mark.parametrize("mode", ["follow_up", "no_review"])
@pytest.mark.usefixtures("stub_repository_rules")
def test_follow_up_or_no_review_pass_still_runs_and_honours_matching_command_specialist(
    tmp_path: Path, monkeypatch: MonkeyPatch, mode: ReviewMode
) -> None:
    drifted = specialist_answer(finding("src/app.py", 2, "medium", "Update the system map."))
    repo, base = _repo_with_command(tmp_path, monkeypatch, f"print({drifted!r})\n")
    repo.write("src/app.py", "def value() -> int:\n    return 2\n")
    head = repo.commit("fix: tweak value")
    tree = repo.run("rev-parse", f"{head}^{{tree}}").stdout.strip()
    monkeypatch.setattr(
        follow_up,
        "prepare_context",
        lambda _context, output: output.write_text(follow_up_context().model_dump_json()),
    )

    decision = review_decision(mode, reason="tiny change since approval", head_sha=head)
    decision.files = [
        local_packet.ChangedFileRecord(
            filename="src/app.py", status="modified", additions=1, deletions=1, is_test=False
        )
    ]
    context = review_context(decision).model_copy(
        update={"branch_base_sha": base, "review_tree_sha": tree}
    )
    packet_dir = tmp_path / "packet"
    local_packet.write_packet(
        context=context, decision=decision, pr_payload=None, output_dir=packet_dir
    )
    ran = CliRunner().invoke(cli.main, ["local", "run-commands", "--packet-dir", str(packet_dir)])
    assert ran.exit_code == 0, ran.output
    if mode == "follow_up":
        (packet_dir / "results" / "follow-up.json").write_text(
            follow_up_result(
                FollowUpAnswer(
                    verdict="approve",
                    overall_assessment="Fixed.",
                    resolved_item_ids=[],
                    unresolved=[],
                    needs_full_review=[],
                )
            )
        )

    report = local_validate.validate_packet(packet_dir)

    assert report.verdict == "changes-requested"
    assert [item.issue for item in report.findings] == ["Update the system map."]


@pytest.mark.usefixtures("stub_repository_rules")
def test_command_specialist_runs_in_isolated_extract_with_exact_env_and_full_branch_diff(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    record_file = tmp_path / "observed.json"
    repo, base = _repo_with_command(
        tmp_path,
        monkeypatch,
        f"""
import json, os
from pathlib import Path

cwd = Path.cwd().resolve()
(cwd / "scratch-from-command.txt").write_text("isolated", encoding="utf-8")
diff_path = Path(os.environ["REVIEW_DIFF_PATH"])
payload = {{
    "cwd": str(cwd),
    "has_git": (cwd / ".git").exists(),
    "has_untracked_secret": (cwd / ".env").exists(),
    "app_text": (cwd / "src/app.py").read_text(encoding="utf-8"),
    "env_keys": sorted(os.environ.keys()),
    "env": dict(os.environ),
    "diff_inside_cwd": diff_path.resolve().is_relative_to(cwd),
    "diff_text": diff_path.read_text(encoding="utf-8"),
}}
Path({str(record_file)!r}).write_text(json.dumps(payload), encoding="utf-8")
print(json.dumps({{
    "cannot_review": None,
    "findings": [
        {{
            "file": "src/app.py",
            "line": 2,
            "severity": "medium",
            "tier": None,
            "rule": None,
            "title": "System map drifted",
            "issue": "Update docs/SYSTEM-MAP.html for value().",
        }}
    ],
}}))
""",
    )
    monkeypatch.setenv("GITHUB_TOKEN", "ghs_must_not_leak")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-must-not-leak")
    # A gate that calls claude authenticates the way the built-in reviewer does.
    key_dir = tmp_path / "agent-identity"
    key_dir.mkdir()
    (key_dir / "claude-oauth-token").write_text("oauth-from-key-dir\n")
    monkeypatch.setenv("AGENT_IDENTITY_KEY_DIR", str(key_dir))
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)

    # Mark codex out of quota so REVIEW_PREFERRED / REVIEW_LIGHT_PREFERRED omit codex
    # while keeping comma-separated usable rungs for claude and antigravity.
    future = datetime.now().astimezone() + timedelta(hours=3)
    driver_quota.record(
        driver_quota.QuotaBlock(
            driver="codex",
            reset_at=future,
            reset_reported=True,
            reported="out of quota",
        ),
        state_dir=driver_quota.state_dir(),
    )
    monkeypatch.setattr(cli.antigravity, "resolve_bin", lambda bin_name: bin_name)

    repo.write("src/app.py", "def value() -> int:\n    return 2\n")
    first_head = repo.commit("feat: bump value")
    first_tree = repo.run("rev-parse", f"{first_head}^{{tree}}").stdout.strip()

    # Seed a prior approved review on first_head so commit 2 is a convergence re-review.
    prior_packet = tmp_path / "prior-packet"
    cli._write_branch_local_packet(
        repo="supertest-ai/supertest",
        branch="main",
        target_id="branch-main",
        base_sha=base,
        head_sha=first_head,
        reviewed_tree=first_tree,
        output_dir=prior_packet,
    )
    prior_manifest = json.loads((prior_packet / "manifest.json").read_text())
    for path in prior_manifest["prompt_paths"]:
        (prior_packet / "results" / f"{(prior_packet / path).stem}.json").write_text(NO_ISSUES)
    (prior_packet / "results" / "system-map.json").write_text(NO_ISSUES)
    assert (
        CliRunner()
        .invoke(cli.main, ["local", "finalize", "--packet-dir", str(prior_packet)])
        .exit_code
        == 0
    )

    repo.write("README.md", "# Repo\n\nSecond commit.\n")
    second_head = repo.commit("docs: second commit")
    second_tree = repo.run("rev-parse", f"{second_head}^{{tree}}").stdout.strip()
    # Untracked secret in checkout must never appear in the extracted working directory.
    (repo.path / ".env").write_text("SECRET=do-not-leak\n", encoding="utf-8")

    fake_claude = _fake_claude_bin(tmp_path)
    packet_dir = tmp_path / "run-packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--base",
            base,
            "--tree",
            second_tree,
            "--output-dir",
            str(packet_dir),
            "--no-triage",
            "--claude-bin",
            str(fake_claude),
        ],
    )

    assert result.exit_code == 0, result.output
    observed = json.loads(record_file.read_text(encoding="utf-8"))
    assert observed["has_git"] is False
    assert observed["has_untracked_secret"] is False
    assert not (repo.path / "scratch-from-command.txt").exists()
    assert "return 2" in observed["app_text"]
    assert observed["diff_inside_cwd"] is False
    # Whole-branch diff includes BOTH commit 1 (src/app.py) and commit 2 (README.md).
    assert "src/app.py" in observed["diff_text"]
    assert "README.md" in observed["diff_text"]
    expected_env_keys = {
        "CLAUDE_CODE_OAUTH_TOKEN",
        "HOME",
        "PATH",
        "REVIEW_BASE_SHA",
        "REVIEW_DIFF_PATH",
        "REVIEW_LIGHT_PREFERRED",
        "REVIEW_PREFERRED",
        "REVIEW_TREE_SHA",
    }
    assert expected_env_keys.issubset(observed["env"])
    assert set(observed["env"]) - expected_env_keys <= {"LC_CTYPE", "__CF_USER_TEXT_ENCODING"}
    assert "GITHUB_TOKEN" not in observed["env"]
    assert "ANTHROPIC_API_KEY" not in observed["env"]
    assert observed["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == "oauth-from-key-dir"
    assert observed["env"]["REVIEW_BASE_SHA"] == base
    assert observed["env"]["REVIEW_TREE_SHA"] == second_tree
    assert observed["env"]["REVIEW_PREFERRED"] == ",".join(
        str(rung) for rung in ladder.BUILT_IN.preferred if rung.driver != "codex"
    )
    assert observed["env"]["REVIEW_LIGHT_PREFERRED"] == ",".join(
        str(rung) for rung in ladder.BUILT_IN.light_preferred if rung.driver != "codex"
    )

    # Result file written, validated, and rendered into summary and run artifact.
    assert (packet_dir / "results" / "system-map.json").exists()
    summary = json.loads((packet_dir / "local-summary.json").read_text())
    assert summary["verdict"] == "changes-requested"
    assert "system-map" in summary["specialists"]
    assert "System map drifted" in (packet_dir / "local-summary.md").read_text()
    run_data = json.loads((packet_dir / run_artifact.PACKET_ARTIFACT_NAME).read_text())
    assert any(item["name"] == "system-map" for item in run_data["specialists"])


@pytest.mark.usefixtures("stub_repository_rules")
def test_command_specialist_runs_before_quota_handoff(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    repo, base = _repo_with_command(
        tmp_path,
        monkeypatch,
        'print(\'{"cannot_review": null, "findings": []}\')\n',
    )
    repo.write("src/app.py", "def value() -> int:\n    return 2\n")
    head = repo.commit("feat: change src")
    tree = repo.run("rev-parse", f"{head}^{{tree}}").stdout.strip()

    # Mark every driver out of quota so scripted local-review hands off to in-session review.
    future = datetime.now().astimezone() + timedelta(hours=4)
    for driver_name in ladder.DRIVERS:
        driver_quota.record(
            driver_quota.QuotaBlock(
                driver=driver_name,
                reset_at=future,
                reset_reported=True,
                reported="out of quota",
            ),
            state_dir=driver_quota.state_dir(),
        )

    packet_dir = tmp_path / "handoff-packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--base",
            base,
            "--tree",
            tree,
            "--output-dir",
            str(packet_dir),
        ],
    )
    assert result.exit_code == cli.EXIT_DRIVER_QUOTA_EXHAUSTED, result.output
    # Command result was already produced before the handoff.
    assert (packet_dir / "results" / "system-map.json").exists()
    # The in-session recipe only asks for model prompts, and finalize succeeds once those are written.
    manifest = json.loads((packet_dir / "manifest.json").read_text())
    for prompt_rel in manifest["prompt_paths"]:
        stem = (packet_dir / prompt_rel).stem
        (packet_dir / "results" / f"{stem}.json").write_text(NO_ISSUES)
    finalized = CliRunner().invoke(cli.main, ["local", "finalize", "--packet-dir", str(packet_dir)])
    assert finalized.exit_code == 0, finalized.output
    assert json.loads((packet_dir / "local-summary.json").read_text())["verdict"] == "approve"
    # A gate that passed still leaves a trace in the summary.
    assert "system-map" in (packet_dir / "local-summary.md").read_text()


@pytest.mark.usefixtures("stub_repository_rules")
def test_ci_cache_miss_fails_before_triage_or_reviewers_and_never_executes_command(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    marker = tmp_path / "command-ran"
    repo, base = _repo_with_command(
        tmp_path,
        monkeypatch,
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\nprint('{NO_ISSUES}')\n",
    )
    repo.write("src/app.py", "def value() -> int:\n    return 2\n")
    head = repo.commit("feat: change src")
    tree = repo.run("rev-parse", f"{head}^{{tree}}").stdout.strip()

    triage_called = False
    reviewers_called = False

    def fail_triage(**_kwargs: object) -> local_packet.PacketManifest:
        nonlocal triage_called
        triage_called = True
        raise AssertionError("triage must not run on CI when command specialists are required")

    def fail_reviewers(**_kwargs: object) -> int:
        nonlocal reviewers_called
        reviewers_called = True
        raise AssertionError(
            "model reviewers must not run on CI when command specialists are required"
        )

    monkeypatch.setattr(cli, "_run_triage_step", fail_triage)
    monkeypatch.setattr(cli, "_run_scripted_reviewers", fail_reviewers)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")

    packet_dir = tmp_path / "ci-miss-packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--base",
            base,
            "--tree",
            tree,
            "--output-dir",
            str(packet_dir),
            "--driver",
            "claude",
        ],
    )

    assert result.exit_code != 0
    assert not marker.exists()
    assert not triage_called
    assert not reviewers_called
    report = json.loads((packet_dir / "local-validation.json").read_text())
    assert report["verdict"] is None
    assert report["status"] == "incomplete"
    assert any("system-map.json" in item for item in report["missing_results"])

    # A packet restored from cache on CI already holds results/system-map.json and validates cleanly.
    manifest = json.loads((packet_dir / "manifest.json").read_text())
    for prompt_rel in manifest["prompt_paths"]:
        (packet_dir / "results" / f"{(packet_dir / prompt_rel).stem}.json").write_text(NO_ISSUES)
    (packet_dir / "results" / "system-map.json").write_text(NO_ISSUES)
    cached_report = local_validate.validate_packet(packet_dir)
    assert cached_report.verdict == "approve"
    assert cached_report.valid is True


@pytest.mark.parametrize(
    ("script_body", "expected_diagnostic"),
    [
        pytest.param(
            "import sys\nsys.stderr.write('gate crashed\\n')\nsys.exit(2)\n",
            "gate crashed",
            id="nonzero-exit",
        ),
        pytest.param(
            "print('not json')\n",
            "SpecialistAnswer",
            id="invalid-stdout",
        ),
    ],
)
@pytest.mark.usefixtures("stub_repository_rules")
def test_command_specialist_failure_conditions_block_fail_closed(
    tmp_path: Path, monkeypatch: MonkeyPatch, script_body: str, expected_diagnostic: str
) -> None:
    repo, base = _repo_with_command(tmp_path, monkeypatch, script_body)
    repo.write("src/app.py", "def value() -> int:\n    return 2\n")
    head = repo.commit("feat: change src")
    tree = repo.run("rev-parse", f"{head}^{{tree}}").stdout.strip()

    packet_dir = tmp_path / "failed-packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--base",
            base,
            "--tree",
            tree,
            "--output-dir",
            str(packet_dir),
            "--no-triage",
            "--driver",
            "claude",
        ],
    )

    assert result.exit_code == cli.EXIT_SUBPROCESS_FAILURE
    assert not (packet_dir / "results" / "system-map.json").exists()
    report = json.loads((packet_dir / "local-validation.json").read_text())
    assert report["verdict"] is None
    assert report["status"] == "incomplete"
    assert any("system-map.json" in item for item in report["missing_results"])
    assert any(expected_diagnostic in error["message"] for error in report["errors"])


@pytest.mark.usefixtures("stub_repository_rules")
def test_command_specialist_timeout_blocks_fail_closed(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    repo, base = _repo_with_command(tmp_path, monkeypatch, "import time\ntime.sleep(30)\n")
    repo.write("src/app.py", "def value() -> int:\n    return 2\n")
    head = repo.commit("feat: change src")
    tree = repo.run("rev-parse", f"{head}^{{tree}}").stdout.strip()
    monkeypatch.setattr(cli, "COMMAND_SPECIALIST_TIMEOUT_SECONDS", 0.2)

    packet_dir = tmp_path / "timeout-packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--base",
            base,
            "--tree",
            tree,
            "--output-dir",
            str(packet_dir),
            "--no-triage",
            "--driver",
            "claude",
        ],
    )

    assert result.exit_code == cli.EXIT_SUBPROCESS_FAILURE
    assert not (packet_dir / "results" / "system-map.json").exists()
    report = json.loads((packet_dir / "local-validation.json").read_text())
    assert report["verdict"] is None
    assert report["status"] == "incomplete"
    assert any("timed out" in error["message"] for error in report["errors"])


def test_command_specialist_without_branch_base_sha_is_missing_not_skipped(
    tmp_path: Path,
) -> None:
    packet_dir = tmp_path / "no-base-packet"
    manifest = packet_manifest(packet_dir, "prompts/tests.md", kind="specialist", mode="first")
    manifest.branch_base_sha = None
    manifest.command_specialists = ["system-map"]
    write_manifest(manifest)

    exit_code = cli._run_command_specialists(
        manifest=manifest,
        packet_dir=packet_dir,
        cwd=tmp_path,
        models=ladder.BUILT_IN,
        driver=None,
        claude_bin="claude",
        codex_bin="codex",
        antigravity_bin="agy",
    )

    assert exit_code == cli.EXIT_SUBPROCESS_FAILURE
    assert not (packet_dir / "results" / "system-map.json").exists()
    (packet_dir / "results" / "tests.json").write_text(NO_ISSUES)
    report = local_validate.validate_packet(packet_dir)
    assert report.verdict is None
    assert report.status == "incomplete"
    assert any("branch_base_sha" in error.message for error in report.errors)


@pytest.mark.usefixtures("stub_repository_rules")
def test_command_specialist_modifying_tracked_checkout_is_trust_violation(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    # Build repo first, then update gate.py to mutate the checkout's tracked file.
    repo, _ = _repo_with_command(tmp_path, monkeypatch, "pass\n")
    repo.write(
        "tools/gate.py",
        f"""
from pathlib import Path
Path({str(repo.path / "src/app.py")!r}).write_text('mutated = True\\n', encoding='utf-8')
print({NO_ISSUES!r})
""",
    )
    base = repo.commit("base with mutating gate")
    repo.write("src/app.py", "def value() -> int:\n    return 2\n")
    head = repo.commit("feat: change src")
    tree = repo.run("rev-parse", f"{head}^{{tree}}").stdout.strip()

    packet_dir = tmp_path / "trust-packet"
    result = CliRunner().invoke(
        cli.main,
        [
            "scripted",
            "local-review",
            "--repo",
            "supertest-ai/supertest",
            "--base",
            base,
            "--tree",
            tree,
            "--output-dir",
            str(packet_dir),
            "--no-triage",
            "--driver",
            "claude",
        ],
    )

    assert result.exit_code == cli.EXIT_TRUST_VIOLATION
    assert not (packet_dir / "results" / "system-map.json").exists()
