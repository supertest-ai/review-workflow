"""Repo-wide pytest safeguards and hermetic Git fixtures."""

from pytest_git_guard.environment import (
    REDIRECTING_GIT_ENV_KEYS,
    SANDBOXED_GIT_ENV_KEYS,
    redirecting_git_env,
    sandbox_git_env,
    strip_git_env,
)
from pytest_git_guard.fingerprint import CheckoutFingerprint
from pytest_git_guard.sandbox import GitSandbox, GitSandboxFactory, HostileGitEnvironment

__all__ = [
    "REDIRECTING_GIT_ENV_KEYS",
    "SANDBOXED_GIT_ENV_KEYS",
    "CheckoutFingerprint",
    "GitSandbox",
    "GitSandboxFactory",
    "HostileGitEnvironment",
    "redirecting_git_env",
    "sandbox_git_env",
    "strip_git_env",
]
