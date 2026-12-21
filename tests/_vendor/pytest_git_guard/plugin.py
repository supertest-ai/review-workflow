from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pytest_git_guard.environment import redirecting_git_env
from pytest_git_guard.fingerprint import CheckoutFingerprint

if TYPE_CHECKING:
    from collections.abc import Generator


_CHECKOUT_FINGERPRINT = pytest.StashKey[CheckoutFingerprint | None]()


def leaked_git_env() -> list[str]:
    return redirecting_git_env()


def pytest_configure(config: pytest.Config) -> None:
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
    fingerprint = CheckoutFingerprint.capture(request.config.rootpath)
    yield
    if fingerprint is not None:
        fingerprint.verify()
