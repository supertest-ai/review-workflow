from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from pytest_git_guard import GitSandbox
from review_workflow import contract

if TYPE_CHECKING:
    from pathlib import Path

GH_STUB = """#!/usr/bin/env bash
set -euo pipefail
payload='[[{"id": 1}]]'
if [[ -n "${CLICOLOR_FORCE:-}" && "${CLICOLOR_FORCE}" != "0" ]]; then
  printf '\\033[1;37m%s\\033[m\\n' "$payload"
else
  printf '%s\\n' "$payload"
fi
"""


@pytest.fixture
def forced_color_gh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("AGENT_IDENTITY_KEY_DIR", str(tmp_path / "keys"))
    for name in (
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "CLAUDECODE",
        "CODEX_THREAD_ID",
        "AI_AGENT",
        "ANTIGRAVITY_AGENT",
    ):
        monkeypatch.delenv(name, raising=False)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "gh"
    stub.write_text(GH_STUB)
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("CLICOLOR_FORCE", "3")
    return bin_dir


def test_list_reviews_parses_under_forced_color(forced_color_gh: Path) -> None:
    assert contract.list_reviews("supertest-ai/supertest", "1") == [{"id": 1}]


def _stub(path: Path, script: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/usr/bin/env bash\n{script}\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def path_gh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A `gh` on PATH that records each call in the returned file."""
    calls = tmp_path / "path-gh-calls"
    _stub(tmp_path / "bin/gh", f'echo "path-gh $*" | tee -a {calls}')
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    return calls


def _reviewed_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remote: str) -> GitSandbox:
    repo = GitSandbox.create(tmp_path / "git-sandbox")
    repo.run("remote", "add", "origin", remote)
    monkeypatch.chdir(repo.path)
    return repo


def test_a_repository_that_ships_the_wrapper_is_always_called_through_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path_gh: Path
) -> None:
    repo = _reviewed_repo(tmp_path, monkeypatch, "https://github.com/example/project.git")
    _stub(repo.path / "scripts/gh.sh", 'echo "wrapper $*"')

    assert contract.run_gh(["api", "user"]) == "wrapper api user\n"
    assert not path_gh.exists()


def test_repository_requiring_gh_wrapper_without_one_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path_gh: Path
) -> None:
    repo = _reviewed_repo(tmp_path, monkeypatch, "https://github.com/example/project.git")
    repo.write(".review-workflow.toml", "[gh]\nrequire_wrapper = true\n")

    with pytest.raises(RuntimeError, match=r"scripts/gh\.sh"):
        contract.run_gh(["api", "user"])
    assert not path_gh.exists()


def test_another_repository_without_a_wrapper_uses_gh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path_gh: Path
) -> None:
    _reviewed_repo(tmp_path, monkeypatch, "https://github.com/example/project.git")

    assert contract.run_gh(["api", "user"]) == "path-gh api user\n"


def test_review_gh_receives_home_without_application_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path_gh: Path
) -> None:
    _reviewed_repo(tmp_path, monkeypatch, "https://github.com/example/project.git")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BUILDBUDDY_API_KEY", f"dummy-{uuid4().hex}")
    _stub(
        path_gh.parent / "bin/gh",
        """printf '%s\\n' "${HOME-}" "${BUILDBUDDY_API_KEY+x}" """,
    )

    home, secret_present = contract.run_gh(["api", "user"]).splitlines()
    assert home == str(tmp_path)
    assert not secret_present


def test_review_gh_output_stays_plain_for_a_tool_that_colours_on_any_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path_gh: Path
) -> None:
    """Moon colours whenever CLICOLOR_FORCE is set, even to 0, so gh's env must not carry it."""
    _reviewed_repo(tmp_path, monkeypatch, "https://github.com/example/project.git")
    monkeypatch.setenv("CLICOLOR_FORCE", "3")
    _stub(
        path_gh.parent / "bin/gh",
        """if [[ -n "${CLICOLOR_FORCE+x}" ]]; then printf '\\033[1m[]\\033[m\\n'; else echo '[]'; fi""",
    )

    assert contract.run_gh(["api", "user"]) == "[]\n"


def test_review_gh_output_stays_plain_when_the_caller_forces_a_tty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path_gh: Path
) -> None:
    _reviewed_repo(tmp_path, monkeypatch, "https://github.com/example/project.git")
    monkeypatch.setenv("GH_FORCE_TTY", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)
    _stub(
        path_gh.parent / "bin/gh",
        """if [[ -n "${GH_FORCE_TTY:-}" && -z "${NO_COLOR:-}" ]]; then printf '\\033[1m[]\\033[m\\n'; else echo '[]'; fi""",
    )

    assert contract.run_gh(["api", "user"]) == "[]\n"


def test_run_gh_forwards_stdin_input_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path_gh: Path
) -> None:
    _reviewed_repo(tmp_path, monkeypatch, "https://github.com/example/project.git")
    _stub(path_gh.parent / "bin/gh", "cat")

    assert (
        contract.run_gh(
            ["api", "--method", "POST", "repos/example/project/pulls/1/reviews", "--input", "-"],
            input_text='{"event":"COMMENT"}',
        )
        == '{"event":"COMMENT"}'
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://github.com/supertest-ai/review-workflow.git", "supertest-ai/review-workflow"),
        ("https://github.com/supertest-ai/review-workflow", "supertest-ai/review-workflow"),
        ("https://github.com/supertest-ai/review-workflow/", "supertest-ai/review-workflow"),
        ("https://x-access-token:tok@github.com/org/my.repo.git", "org/my.repo"),
        ("git@github.com:supertest-ai/nicely.git", "supertest-ai/nicely"),
        ("ssh://git@github.com/supertest-ai/nicely.git", "supertest-ai/nicely"),
        ("/tmp/git-sandboxes/origin", None),
        ("file:///tmp/git-sandboxes/origin", None),
        ("https://github.com/only-owner", None),
        ("https://github.com/a/b/c", None),
        ("", None),
    ],
)
def test_parse_git_remote_repo_extracts_owner_and_name(url: str, expected: str | None) -> None:
    assert contract.parse_git_remote_repo(url) == expected


@pytest.mark.parametrize(
    ("gh_repo", "expected"),
    [
        ("acme/widget", "acme/widget"),
        ("github.com/acme/widget", "acme/widget"),
        ("https://github.com/acme/widget.git", "acme/widget"),
    ],
)
def test_resolve_repository_normalizes_gh_repo_before_origin(
    monkeypatch: pytest.MonkeyPatch, gh_repo: str, expected: str
) -> None:
    monkeypatch.setenv("GH_REPO", gh_repo)
    assert contract.resolve_repository() == expected


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["exit", "launch", "timeout"])
def test_failed_review_gh_call_keeps_secrets_out_of_long_traceback(
    tmp_path: Path, failure: str
) -> None:
    gh_token = f"dummy-gh-{uuid4().hex}"
    buildbuddy_key = f"dummy-buildbuddy-{uuid4().hex}"
    repo = GitSandbox.create(tmp_path / "git-sandbox")
    gh_path = tmp_path / "bin/gh"
    _stub(
        gh_path,
        "printf 'request failed: %s\\n' \"${GH_TOKEN-}\" >&2\nexit 23",
    )
    for name in ("git", "bash"):
        executable = shutil.which(name)
        assert executable
        (gh_path.parent / name).symlink_to(executable)
    call = "        current_repository()\n"
    if failure == "launch":
        gh_path.write_text("#!/nonexistent-review-workflow-interpreter\n")
    elif failure == "timeout":
        os.mkfifo(repo.path / "wait-for-input")
        _stub(gh_path, "read -r input < wait-for-input")
        call = "        run_gh(['api', 'user'], timeout_seconds=0.2)\n"
    test = tmp_path / "test_failing_gh.py"
    test.write_text(
        "import sys\n"
        "from review_workflow.contract import current_repository, run_gh\n"
        f"\ndef test_failing_gh():\n    try:\n{call}"
        "    except Exception as error:\n"
        "        print(error, file=sys.stderr)\n"
        "        raise\n"
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--tb=long", "-s", str(test)],
        cwd=repo.path,
        env={
            "PATH": str(gh_path.parent),
            "HOME": str(tmp_path),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "GH_TOKEN": gh_token,
            "BUILDBUDDY_API_KEY": buildbuddy_key,
        },
        capture_output=True,
        text=True,
        check=False,
        # Constraint: a starved CI host can stall a nested interpreter for minutes, so only a hang may trip this timeout.
        timeout=600,
    )

    assert result.returncode == pytest.ExitCode.TESTS_FAILED
    output = result.stdout + result.stderr
    assert (gh_token in output, buildbuddy_key in output) == (False, False)
