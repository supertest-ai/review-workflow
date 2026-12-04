"""Fail any pytest session that inherited git's hook-exported environment.

Why this exists
---------------
When git runs a hook (pre-commit, pre-push) it exports GIT_DIR / GIT_INDEX_FILE
/ GIT_PREFIX (and GIT_WORK_TREE / GIT_COMMON_DIR in a worktree) into the hook's
environment. Every process the hook spawns — :code:`moon run` and the pytest fleet
under it — inherits them. A test that builds a throwaway repo and runs :code:`git
init` / :code:`git add` / :code:`git config` then operates on the REAL repo the hook
fired in, not its temp fixture, because the inherited GIT_DIR wins over :code:`cwd`.
That escape is the root of the recurring "git-in-hook" failures: a locked-index
:code:`git add` (exit 128), a :code:`user.*` write into the shared config, or a
:code:`core.bare` flip that bricks :code:`git rev-parse` repo-wide (#2542 / #2544 /
#2545 / #2607).

The hooks strip these before invoking moon (:path:`/.githooks/run-without-git-env.sh`)
so a normal session never sees them. This plugin is the loud, GLOBAL backstop:
auto-loaded in every test environment (via its :code:`pytest11` entry point), it
fails the session at config time — naming the offending vars — if any survive.
Reaching here means the strip was bypassed (a new spawn path, a wrapper, a
manually-exported GIT_DIR); fail loud so it is fixed at the source rather than
silently corrupting the shared repo.

Scoped to the repo/index/config-redirecting vars only. Harmless display/auth
vars a developer legitimately has in their shell (GIT_EDITOR, GIT_PAGER,
GIT_ASKPASS, GIT_SSH, ...) do not redirect resolution and must NOT trip this, or
a plain test run would fail spuriously.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pytest_git_guard.environment import redirecting_git_env
from pytest_git_guard.fingerprint import CheckoutFingerprint

if TYPE_CHECKING:
    from collections.abc import Generator


_CHECKOUT_FINGERPRINT = pytest.StashKey[CheckoutFingerprint | None]()


def leaked_git_env() -> list[str]:
    """Repo-redirecting :code:`GIT_*` vars present in the current environment."""
    return redirecting_git_env()


def pytest_configure(config: pytest.Config) -> None:
    """Bail before collection if git's hook env leaked into this session."""
    leaked = leaked_git_env()
    if leaked:
        raise pytest.UsageError(
            "pytest-git-guard: repo-redirecting git env leaked into this test "
            f"session: {leaked}. A test's `git` subprocess would operate on the "
            "real repo, not its temp fixture — the origin of the git-in-hook "
            "brick (#2542/#2544/#2545/#2607). The git hook must strip these "
            "before spawning the test fleet (.githooks/run-without-git-env.sh); "
            "if you reached here, some spawn path bypassed it."
        )
    config.stash[_CHECKOUT_FINGERPRINT] = CheckoutFingerprint.capture(config.rootpath)


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus: int | pytest.ExitCode) -> None:
    """Fail loudly if any test changed the checkout's Git configuration."""
    fingerprint = session.config.stash.get(_CHECKOUT_FINGERPRINT, None)
    if fingerprint is None:
        return
    try:
        fingerprint.verify()
    except AssertionError as exc:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_sep("=", "pytest-git-guard checkout integrity failure", red=True)
            reporter.write_line(str(exc), red=True)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(autouse=True)
def preserve_host_checkout(request: pytest.FixtureRequest) -> Generator[None]:
    """Attribute checkout config mutation to the exact test that caused it."""
    fingerprint = CheckoutFingerprint.capture(request.config.rootpath)
    yield
    if fingerprint is not None:
        fingerprint.verify()
