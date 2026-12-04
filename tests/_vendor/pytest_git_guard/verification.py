"""Run a command through the hook boundary with hostile temporary Git exports."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

from pytest_git_guard.fingerprint import CheckoutFingerprint
from pytest_git_guard.sandbox import HostileGitEnvironment


def verify_command(repo_root: Path, command: list[str]) -> int:
    """Run *command* and prove neither sentinel nor checkout config changed."""
    repo_root = repo_root.resolve()
    if not command:
        raise ValueError("verification command must not be empty")
    fingerprint = CheckoutFingerprint.capture(repo_root)
    if fingerprint is None:
        raise ValueError(f"verification root is not a Git worktree: {repo_root}")
    wrapper = repo_root / ".githooks/run-without-git-env.sh"
    if not wrapper.is_file():
        raise ValueError(f"hook environment wrapper not found: {wrapper}")

    with ExitStack() as stack:
        temporary = stack.enter_context(tempfile.TemporaryDirectory(prefix="pytest-git-guard-"))
        hostile = HostileGitEnvironment.create(Path(temporary) / "hostile")
        # ExitStack runs every callback even if an earlier verifier fails, so
        # sentinel damage can never suppress the hosting-checkout assertion.
        stack.callback(fingerprint.verify)
        stack.callback(hostile.verify)
        result = subprocess.run(
            [str(wrapper), *command],
            cwd=repo_root,
            env=hostile.env,
            check=False,
        )
    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a test command behind a hostile Git-hook environment sentinel."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    return verify_command(args.repo_root, command)


if __name__ == "__main__":
    raise SystemExit(main())
