from __future__ import annotations

import fcntl
import json
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner
from conftest import packet_manifest, write_manifest
from pytest_git_guard import GitSandbox, GitSandboxFactory
from review_workflow import cli, local_run

if TYPE_CHECKING:
    from pathlib import Path


def _clone_with_origin(tmp_path: Path, name: str) -> tuple[GitSandbox, GitSandbox, str, str]:
    factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    origin = factory.create(f"{name}-origin")
    origin.write("README.md", "base\n")
    base_sha = origin.commit("base")
    clone = factory.clone(origin, name)
    clone.run("checkout", "-b", "feature")
    clone.write("app.py", "value = 1\n")
    head_sha = clone.commit("feature work")
    return origin, clone, base_sha, head_sha


def test_resolve_driver_precedence_and_env_local_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("REVIEW_DRIVER", raising=False)
    monkeypatch.delenv("REVIEW_DRIVER_PREFERENCE", raising=False)

    (tmp_path / ".env.local").write_text(
        "# REVIEW_DRIVER_PREFERENCE=claude\n"
        "OTHER_SECRET=should-not-matter\n"
        'export REVIEW_DRIVER_PREFERENCE="codex" # cross-model\n'
    )
    assert local_run.resolve_driver("auto", repo_root=tmp_path) == "codex"

    monkeypatch.setenv("REVIEW_DRIVER_PREFERENCE", "claude")
    assert local_run.resolve_driver("auto", repo_root=tmp_path) == "claude"

    monkeypatch.setenv("REVIEW_DRIVER", "codex")
    assert local_run.resolve_driver("auto", repo_root=tmp_path) == "codex"

    assert local_run.resolve_driver("claude", repo_root=tmp_path) == "claude"


def test_local_run_refuses_unstaged_tracked_changes_before_gh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _origin, repo, _base_sha, _head_sha = _clone_with_origin(tmp_path, "dirty")
    repo.write("app.py", "value = 2\n")
    monkeypatch.chdir(repo.path)
    monkeypatch.delenv("REVIEW_DRIVER", raising=False)
    monkeypatch.delenv("REVIEW_DRIVER_PREFERENCE", raising=False)

    gh_called = False

    def fail_gh(*_args: object, **_kwargs: object) -> str:
        nonlocal gh_called
        gh_called = True
        raise AssertionError("gh must not be called when tracked files are unstaged")

    monkeypatch.setattr(local_run, "run_gh", fail_gh)

    result = CliRunner().invoke(cli.main, ["local", "run", "--pr", "42"])

    assert result.exit_code != 0
    assert not gh_called
    assert "app.py" in result.output


def test_local_run_auto_resolves_non_main_pr_base_and_fetches_remote_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin, repo, _main_base, _ = _clone_with_origin(tmp_path, "pr-base")
    origin.run("checkout", "-b", "release/v2")
    origin.write("release.txt", "v2\n")
    release_base = origin.commit("release base")

    repo.run("fetch", "origin", f"{release_base}:refs/heads/local-release-seed")
    repo.run("checkout", "-b", "pr-branch", "local-release-seed")
    repo.write("fix.py", "fixed = True\n")
    pr_head = repo.commit("fix on release/v2")
    pr_tree = repo.run("rev-parse", f"{pr_head}^{{tree}}").stdout.strip()
    monkeypatch.chdir(repo.path)
    monkeypatch.setenv("REVIEW_DRIVER", "codex")

    def fake_run_gh(args: list[str], **_kwargs: object) -> str:
        if args[:2] == ["api", "repos/{owner}/{repo}/pulls/77"]:
            return f"{pr_head} release/v2 {release_base}\n"
        raise AssertionError(f"Unexpected gh call: {args}")

    monkeypatch.setattr(local_run, "run_gh", fake_run_gh)

    captured: dict[str, object] = {}

    def fake_execute(**kwargs: object) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(cli, "_execute_scripted_local_review", fake_execute)

    result = CliRunner().invoke(cli.main, ["local", "run", "--pr", "77", "--no-triage"])

    assert result.exit_code == 0, result.output
    assert captured["pr_number"] == 77
    assert captured["base_ref"] == release_base
    assert captured["head_sha_arg"] == pr_head
    assert captured["tree_sha_arg"] == pr_tree
    assert captured["review_driver"] == "codex"
    assert captured["triage_enabled"] is False


def test_ensure_remote_branch_rejects_stale_ref_when_fetch_cannot_reach_expected_ancestor(
    tmp_path: Path,
) -> None:
    _origin, repo, _base_sha, _head_sha = _clone_with_origin(tmp_path, "stale-base")
    repo.run("remote", "set-url", "origin", str(tmp_path / "missing-remote"))

    with pytest.raises(ValueError):
        local_run.ensure_remote_branch(repo.path, "main", expected_ancestor="deadbeef" * 5)


def test_local_resolve_outputs_json_and_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _origin, repo, base_sha, head_sha = _clone_with_origin(tmp_path, "resolve")
    tree_sha = repo.run("rev-parse", f"{head_sha}^{{tree}}").stdout.strip()
    monkeypatch.chdir(repo.path)
    monkeypatch.delenv("REVIEW_DRIVER", raising=False)
    monkeypatch.setenv("REVIEW_DRIVER_PREFERENCE", "codex")

    json_res = CliRunner().invoke(cli.main, ["local", "resolve", "--no-triage"])
    assert json_res.exit_code == 0, json_res.output
    payload = json.loads(json_res.output)
    assert payload["driver"] == "codex"
    assert payload["base_sha"] == base_sha
    assert payload["head_sha"] == head_sha
    assert payload["tree_sha"] == tree_sha
    assert payload["no_triage"] is True

    shell_res = CliRunner().invoke(cli.main, ["local", "resolve", "--format", "shell"])
    assert shell_res.exit_code == 0, shell_res.output
    assert f"RESOLVED_BASE={base_sha}" in shell_res.output
    assert f"RESOLVED_TREE={tree_sha}" in shell_res.output


def test_local_run_and_local_post_share_default_directory_and_reject_stale_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _origin, repo, _base_sha, head_sha = _clone_with_origin(tmp_path, "post-defaults")
    tree_sha = repo.run("rev-parse", f"{head_sha}^{{tree}}").stdout.strip()
    monkeypatch.chdir(repo.path)

    def fake_execute(*, output_dir: Path, **_kwargs: object) -> None:
        manifest = packet_manifest(
            output_dir,
            kind="none",
            mode="no_review",
            pr_number=None,
            head_sha="0" * 40,
            results_dir=str(output_dir / "results"),
        )
        manifest.review_tree_sha = tree_sha
        manifest.repo = "example/repo"
        write_manifest(manifest)

    monkeypatch.setattr(cli, "_execute_scripted_local_review", fake_execute)
    run_res = CliRunner().invoke(cli.main, ["local", "run"])
    assert run_res.exit_code == 0, run_res.output

    calls: list[list[str]] = []

    def fake_run_gh(args: list[str], **_kwargs: object) -> str:
        calls.append(args)
        if args[:3] == ["api", "--paginate", "--slurp"]:
            return "[[]]"
        return ""

    monkeypatch.setattr(cli.local_summary.github_pr.contract, "run_gh", fake_run_gh)

    ok = CliRunner().invoke(cli.main, ["local", "post", "--pr", "88"])
    assert ok.exit_code == 0, ok.output
    assert head_sha in ok.output
    assert any(call[:3] == ["pr", "comment", "88"] for call in calls)

    repo.write("app.py", "value = 999\n")
    new_head = repo.commit("unreviewed commit")
    assert new_head != head_sha

    calls_before = len(calls)
    stale = CliRunner().invoke(cli.main, ["local", "post", "--pr", "88"])
    assert stale.exit_code != 0
    assert len(calls) == calls_before


def test_local_post_preserves_recorded_head_for_head_only_packets_and_rejects_unreviewed_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _origin, repo, _base_sha, reviewed_head = _clone_with_origin(tmp_path, "head-only-post")
    repo.write("app.py", "value = 2\n")
    unreviewed_head = repo.commit("unreviewed")
    monkeypatch.chdir(repo.path)

    packet_dir = tmp_path / "head-only-packet"
    manifest = packet_manifest(
        packet_dir,
        kind="none",
        mode="no_review",
        pr_number=55,
        head_sha=reviewed_head,
        results_dir=str(packet_dir / "results"),
    )
    manifest.review_tree_sha = None
    manifest.repo = "example/repo"
    write_manifest(manifest)

    calls: list[list[str]] = []

    def fake_run_gh(args: list[str], **_kwargs: object) -> str:
        calls.append(args)
        if args[:3] == ["api", "--paginate", "--slurp"]:
            return "[[]]"
        return ""

    monkeypatch.setattr(cli.local_summary.github_pr.contract, "run_gh", fake_run_gh)

    preserved = CliRunner().invoke(cli.main, ["local", "post", "--packet-dir", str(packet_dir)])
    assert preserved.exit_code == 0, preserved.output
    assert reviewed_head in preserved.output
    assert unreviewed_head not in preserved.output

    calls_before = len(calls)
    rejected = CliRunner().invoke(
        cli.main,
        ["local", "post", "--packet-dir", str(packet_dir), "--head", unreviewed_head],
    )
    assert rejected.exit_code != 0
    assert len(calls) == calls_before


def test_local_run_refuses_concurrent_access_to_locked_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _origin, repo, _base_sha, _head_sha = _clone_with_origin(tmp_path, "locked-run")
    monkeypatch.chdir(repo.path)
    out_dir = tmp_path / "shared-run"
    lock_file = out_dir.parent / f"{out_dir.name}.lock"

    ran = False

    def fake_execute(**_kwargs: object) -> None:
        nonlocal ran
        ran = True

    monkeypatch.setattr(cli, "_execute_scripted_local_review", fake_execute)

    with lock_file.open("a+") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            blocked = CliRunner().invoke(cli.main, ["local", "run", "--output-dir", str(out_dir)])
            assert blocked.exit_code != 0
            assert not ran
        finally:
            fcntl.flock(held.fileno(), fcntl.LOCK_UN)
