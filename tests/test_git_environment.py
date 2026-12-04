from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from pytest_git_guard import REDIRECTING_GIT_ENV_KEYS
from review_workflow.git_environment import clean_git_env

if TYPE_CHECKING:
    from pathlib import Path


def test_clean_git_env_removes_repository_redirectors_and_indexed_config() -> None:
    source = {
        **{key: f"host-{key}" for key in REDIRECTING_GIT_ENV_KEYS},
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_KEY_0": "core.bare",
        "GIT_CONFIG_VALUE_0": "true",
        "GIT_PAGER": "cat",
        "PATH": "/usr/bin",
    }

    clean = clean_git_env(source)

    assert clean == {"GIT_PAGER": "cat", "PATH": "/usr/bin"}
    assert source["GIT_DIR"] == "host-GIT_DIR"


def test_clean_git_env_can_remove_every_git_control_for_deploy_tools() -> None:
    source = {
        "APP_CREDENTIAL": "dummy",
        "GIT_DIR": "/host/.git",
        "GIT_PAGER": "cat",
        "GIT_SSH_COMMAND": "ssh -F /host/config",
        "GIT_SSL_CAINFO": "/host/git-ca.pem",
        "PATH": "/usr/bin",
        "SSH_AUTH_SOCK": "/host/agent.sock",
        "SSL_CERT_FILE": "/host/system-ca.pem",
    }

    assert clean_git_env(source, remove_all_git=True) == {
        "PATH": "/usr/bin",
        "SSH_AUTH_SOCK": "/host/agent.sock",
        "SSL_CERT_FILE": "/host/system-ca.pem",
    }


@pytest.mark.parametrize(
    "name",
    [
        "ALL_PROXY",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "all_proxy",
        "http_proxy",
        "https_proxy",
        "no_proxy",
    ],
)
def test_clean_git_env_drops_proxy_userinfo(name: str) -> None:
    assert name not in clean_git_env({name: "dummy-user:dummy-password@proxy.test:8080"})


def test_clean_git_env_drops_no_proxy_list_with_userinfo() -> None:
    assert not clean_git_env({"NO_PROXY": "localhost,https://dummy:password@proxy.test"})


@pytest.mark.integration
def test_failed_review_git_call_keeps_secret_out_of_git_and_traceback(tmp_path: Path) -> None:
    dummy = f"dummy-{uuid4().hex}"
    proxy_password = uuid4().hex
    encoded_proxy_password = uuid4().hex
    proxy = f"https://dummy-user:{proxy_password}@proxy.test:8080"
    encoded_proxy = f"https://dummy-user:{encoded_proxy_password}%40proxy.test:8080"
    plain_proxy = "http://proxy.test:8080"
    ca_file = "/test/ca.pem"
    git = tmp_path / "git"
    git.write_text(
        "#!/bin/sh\n"
        'printf \'%s\\n\' "${BUILDBUDDY_API_KEY+x}" "${GIT_TERMINAL_PROMPT-}" '
        '"${HTTPS_PROXY+x}" "${ALL_PROXY+x}" "${HTTP_PROXY-}" "${GIT_SSL_CAINFO-}" '
        "> git-environment\n"
        "exit 1\n"
    )
    git.chmod(0o755)

    test = tmp_path / "test_failing_git.py"
    test.write_text(
        "from review_workflow.prompt import repository_rules\n"
        "\n"
        f"DUMMY = {dummy!r}\n"
        f"PROXY = {proxy!r}\n"
        f"ENCODED_PROXY = {encoded_proxy!r}\n"
        f"PLAIN_PROXY = {plain_proxy!r}\n"
        f"CA_FILE = {ca_file!r}\n"
        "\n"
        "def test_failing_git(monkeypatch):\n"
        "    monkeypatch.setenv('BUILDBUDDY_API_KEY', DUMMY)\n"
        "    monkeypatch.setenv('GIT_TERMINAL_PROMPT', '0')\n"
        "    monkeypatch.setenv('HTTPS_PROXY', PROXY)\n"
        "    monkeypatch.setenv('ALL_PROXY', ENCODED_PROXY)\n"
        "    monkeypatch.setenv('HTTP_PROXY', PLAIN_PROXY)\n"
        "    monkeypatch.setenv('GIT_SSL_CAINFO', CA_FILE)\n"
        "    repository_rules('test-head')\n"
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--tb=long", test.name],
        cwd=tmp_path,
        env={"PATH": ".", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == pytest.ExitCode.TESTS_FAILED
    assert "subprocess.CalledProcessError" in result.stdout
    (
        secret_present,
        terminal_prompt,
        proxy_present,
        encoded_proxy_present,
        actual_proxy,
        actual_ca,
    ) = (tmp_path / "git-environment").read_text().splitlines()
    output = result.stdout + result.stderr
    assert terminal_prompt == "0"
    assert (bool(secret_present), dummy in output) == (False, False)
    assert (bool(proxy_present), proxy_password in output) == (False, False)
    assert (bool(encoded_proxy_present), encoded_proxy_password in output) == (False, False)
    assert actual_proxy == plain_proxy
    assert actual_ca == ca_file
