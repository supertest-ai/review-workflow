from __future__ import annotations

import argparse
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

from pytest_git_guard.fingerprint import CheckoutFingerprint
from pytest_git_guard.sandbox import HostileGitEnvironment


def verify_command(repo_root: Path, command: list[str]) -> int:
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
        description=(
            "Run a test command the way a Git hook would, with Git environment variables"
            " pointing at a throwaway worktree. Then check that the command changed neither"
            " that worktree nor this checkout. Run it to prove a suite is safe to run from"
            " the commit gate."
        ),
        epilog=(
            "Exits with the command's exit code, or fails with a traceback when either"
            " checkout changed. Design: tools/pytest-git-guard/README.md. Example:"
            " verify-git-test-isolation -- moon run tool-repo-scripts:test-unit"
        ),
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        metavar="PATH",
        help="Git worktree to run the command in and guard. Default: the current directory.",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Test command to run, after --.",
    )
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    return verify_command(args.repo_root, command)


if __name__ == "__main__":
    raise SystemExit(main())
