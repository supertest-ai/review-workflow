from __future__ import annotations

import json
import os
import sys
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner
from pytest_git_guard import GitSandbox, GitSandboxFactory
from review_workflow import antigravity, antigravity_qualify, cli, driver_quota, local_validate

if TYPE_CHECKING:
    from pathlib import Path

    from pytest import MonkeyPatch


def _fake_agy_script(
    *,
    version: str,
    real_home: Path,
    record_path: Path,
    mode: str = "approve",
    auth_ok: bool = True,
    expect_tree: bool = True,
    echo_model: str | None = None,
    token_file: str | None = None,
    usage: dict[str, object] | None = None,
) -> str:
    return f"""#!{sys.executable}
import json
import os
import sys
from pathlib import Path

VERSION = {version!r}
REAL_HOME = {str(real_home)!r}
RECORD_PATH = Path({str(record_path)!r})
MODE = {mode!r}
AUTH_OK = {auth_ok!r}
EXPECT_TREE = {expect_tree!r}
ECHO_MODEL = {echo_model!r}
TOKEN_FILE = {token_file!r}
USAGE = {usage!r}

args = sys.argv[1:]
auto_update = os.environ.get("AGY_CLI_DISABLE_AUTO_UPDATE")
with RECORD_PATH.with_suffix(".calls").open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")
if auto_update != "true":
    print(
        f"AGY_CLI_DISABLE_AUTO_UPDATE must be 'true', got {{auto_update!r}}",
        file=sys.stderr,
    )
    raise SystemExit(98)
if args == ["--version"]:
    print(VERSION)
    raise SystemExit(0)

if args == ["models"]:
    if AUTH_OK:
        print("gemini-4-neon-high\\tGemini 4 Neon (High)")
        raise SystemExit(0)
    print(
        "Error: Please sign in to view available models. "
        "Launch the CLI without arguments to sign in.",
        file=sys.stderr,
    )
    raise SystemExit(1)

if "SSH_CONNECTION" in os.environ or "SSH_CLIENT" in os.environ:
    print("forbidden SSH env var leaked", file=sys.stderr)
    raise SystemExit(91)

leaked_mise = [key for key in os.environ if key.startswith("MISE_")]
if leaked_mise:
    print(f"forbidden MISE env vars leaked: {{leaked_mise!r}}", file=sys.stderr)
    raise SystemExit(97)

home = os.environ.get("HOME", "")
if not home or Path(home).resolve() == Path(REAL_HOME).resolve():
    print(f"HOME was not isolated: {{home!r}}", file=sys.stderr)
    raise SystemExit(92)

keychains = Path(home) / "Library" / "Keychains"
if TOKEN_FILE is not None:
    # Linux: agy reads its sign-in from a file under HOME, and only in file-storage mode.
    token = Path(home) / TOKEN_FILE
    if (
        os.environ.get("AGY_CLI_FORCE_FILE_TOKEN_STORAGE") != "1"
        or "DBUS_SESSION_BUS_ADDRESS" in os.environ
        or not token.is_symlink()
        or token.resolve() != (Path(REAL_HOME) / TOKEN_FILE).resolve()
    ):
        print(f"token file sign-in missing or wrong: {{token}}", file=sys.stderr)
        raise SystemExit(93)
elif not keychains.is_symlink() or keychains.resolve() != (Path(REAL_HOME) / "Library" / "Keychains").resolve():
    print(f"Keychains symlink missing or wrong: {{keychains}}", file=sys.stderr)
    raise SystemExit(93)

cwd = Path.cwd()
entries = sorted(p.name for p in cwd.iterdir())
expected_entries = ["tree"] if EXPECT_TREE else []
if entries != expected_entries:
    print(f"wrapper entries mismatch: {{entries!r}} != {{expected_entries!r}}", file=sys.stderr)
    raise SystemExit(94)

raw_stdin = sys.stdin.readline().strip()
msg = json.loads(raw_stdin)
if msg.get("event") != "user" or "content" not in msg.get("message", {{}}):
    print(f"unexpected stream-json input: {{raw_stdin!r}}", file=sys.stderr)
    raise SystemExit(95)
prompt = msg["message"]["content"]

schema_path = Path(args[args.index("--json-schema") + 1])
if not schema_path.is_file() or schema_path.resolve().is_relative_to(cwd.resolve()):
    print(f"schema file must exist outside wrapper: {{schema_path}}", file=sys.stderr)
    raise SystemExit(96)
json.loads(schema_path.read_text())

model_arg = args[args.index("--model") + 1]
effort_arg = args[args.index("--effort") + 1] if "--effort" in args else None
settings = json.loads(args[args.index("--settings") + 1])

# Use the configured MCP server the way agy would: start it and call its search tool.
search_text = None
mcp_config = Path(home) / ".gemini" / "config" / "mcp_config.json"
if mcp_config.is_file():
    import subprocess

    (server,) = json.loads(mcp_config.read_text())["mcpServers"].values()
    call = {{
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {{"name": "search", "arguments": {{"pattern": "do-not-leak|value = 1"}}}},
    }}
    served = subprocess.run(
        [server["command"], *server["args"]],
        input=json.dumps(call) + "\\n",
        text=True,
        capture_output=True,
        cwd=cwd,
        timeout=60,
        check=True,
    )
    search_text = json.loads(served.stdout)["result"]["content"][0]["text"]

record = {{
    "argv": args,
    "cwd": str(cwd),
    "cwd_entries": entries,
    "env_keys": sorted(os.environ.keys()),
    "home": home,
    "model": model_arg,
    "effort": effort_arg,
    "settings": settings,
    "prompt": prompt,
    "search_text": search_text,
    "tree_has_change": (cwd / "tree" / "change.py").is_file() if EXPECT_TREE else False,
    "tree_has_secret": (cwd / "tree" / "untracked-secret.txt").exists() if EXPECT_TREE else False,
}}
with RECORD_PATH.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(record) + "\\n")

if MODE == "quota":
    print("RESOURCE_EXHAUSTED: QUOTA_EXHAUSTED (quotaResetDelay=300s)", file=sys.stderr)
    raise SystemExit(1)

if MODE == "clarity_fails" and "clarity" in prompt.lower():
    print("clarity failure", file=sys.stderr)
    raise SystemExit(1)

print(json.dumps({{"event": "init", "init": {{"model": ECHO_MODEL or model_arg}}}}), flush=True)

if MODE == "missing_structured_output":
    print(
        json.dumps({{"event": "result", "result": {{"status": "SUCCESS", "response": "prose only"}}}}),
        flush=True,
    )
    raise SystemExit(0)

if MODE in ("denied_tool_recovers", "denied_tool_repeats_forever"):
    # Simulate agy 1.5.27 headless auto-deny: tool does not run, stderr logs notice,
    # and the turn ends with SUCCESS, empty response, no structured_output, and denied_actions.
    turn = 1
    while True:
        print(
            json.dumps(
                {{
                    "event": "step_update",
                    "step_update": {{
                        "step_index": turn * 2,
                        "state": "DONE",
                        "step_type": "tool",
                        "tool_name": "read_file",
                        "tool_info": {{
                            "name": "read_file",
                            "parameters": {{"Path": "/etc/hosts"}},
                        }},
                    }},
                }}
            ),
            flush=True,
        )
        print(
            'jetski: no output produced — a tool required the "read_file" permission that '
            "headless mode cannot prompt for, so it was auto-denied.",
            file=sys.stderr,
            flush=True,
        )
        print(
            json.dumps(
                {{
                    "event": "result",
                    "result": {{
                        "status": "SUCCESS",
                        "response": "",
                        "num_turns": turn,
                        "denied_actions": [{{"action": "read_file", "display_name": "ReadFile"}}],
                    }},
                }}
            ),
            flush=True,
        )
        next_line = sys.stdin.readline().strip()
        if not next_line:
            raise SystemExit(0)
        next_msg = json.loads(next_line)
        followup = next_msg["message"]["content"]
        turn += 1
        with RECORD_PATH.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {{
                        "turn": turn,
                        "followup_prompt": followup,
                    }}
                )
                + "\\n"
            )
        if MODE == "denied_tool_recovers":
            # agy keeps denied_actions cumulative across turns in the session.
            print(
                json.dumps(
                    {{
                        "event": "result",
                        "result": {{
                            "status": "SUCCESS",
                            "num_turns": turn,
                            "denied_actions": [
                                {{"action": "read_file", "display_name": "ReadFile"}}
                            ],
                            "structured_output": {{"cannot_review": None, "findings": []}},
                        }},
                    }}
                ),
                flush=True,
            )
            raise SystemExit(0)

result_payload = {{
    "status": "SUCCESS",
    "structured_output": {{"cannot_review": None, "findings": []}},
}}
if USAGE is not None:
    result_payload["usage"] = USAGE
print(
    json.dumps({{"event": "result", "result": result_payload}}),
    flush=True,
)
"""


def _install_fake_agy(
    bin_dir: Path,
    *,
    version: str,
    real_home: Path,
    record_path: Path,
    mode: str = "approve",
    auth_ok: bool = True,
    expect_tree: bool = True,
    echo_model: str | None = None,
    token_file: str | None = None,
    usage: dict[str, object] | None = None,
) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    agy_path = bin_dir / "agy"
    agy_path.write_text(
        _fake_agy_script(
            version=version,
            real_home=real_home,
            record_path=record_path,
            mode=mode,
            auth_ok=auth_ok,
            expect_tree=expect_tree,
            echo_model=echo_model,
            token_file=token_file,
            usage=usage,
        ),
        encoding="utf-8",
    )
    agy_path.chmod(0o755)
    return agy_path


def _install_fake_mise(
    bin_dir: Path,
    *,
    expected_spec: str,
    install_dir: Path,
    record_path: Path,
    installed_marker: Path | None = None,
    install_source: Path | None = None,
) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    mise_path = bin_dir / "mise"
    mise_path.write_text(
        f"""#!{sys.executable}
import json
import shutil
import sys
from pathlib import Path

EXPECTED_SPEC = {expected_spec!r}
INSTALL_DIR = Path({str(install_dir)!r})
RECORD_PATH = Path({str(record_path)!r})
INSTALLED_MARKER = Path({str(installed_marker)!r}) if {installed_marker is not None!r} else None
INSTALL_SOURCE = Path({str(install_source)!r}) if {install_source is not None!r} else None

args = sys.argv[1:]
with RECORD_PATH.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"argv": args, "cwd": str(Path.cwd())}}) + "\\n")

if args == ["where", EXPECTED_SPEC]:
    if INSTALLED_MARKER is not None and not INSTALLED_MARKER.exists():
        print(f"mise ERROR {{EXPECTED_SPEC}} not installed", file=sys.stderr)
        raise SystemExit(1)
    print(str(INSTALL_DIR))
    raise SystemExit(0)

if args == ["install", EXPECTED_SPEC]:
    INSTALL_DIR.mkdir(parents=True, exist_ok=True)
    if INSTALL_SOURCE is not None:
        dest = INSTALL_DIR / "agy"
        shutil.copy2(INSTALL_SOURCE, dest)
        dest.chmod(0o755)
    if INSTALLED_MARKER is not None:
        INSTALLED_MARKER.write_text("installed\\n", encoding="utf-8")
    raise SystemExit(0)

print(f"unexpected mise args: {{args!r}}", file=sys.stderr)
raise SystemExit(2)
""",
        encoding="utf-8",
    )
    mise_path.chmod(0o755)
    return mise_path


def _install_poison_path_agy(bin_dir: Path) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    poison = bin_dir / "agy"
    poison.write_text(
        "#!/bin/sh\necho 'unpinned agy on PATH must not be executed' >&2\nexit 99\n",
        encoding="utf-8",
    )
    poison.chmod(0o755)
    return poison


def _write_ladder(tmp_path: Path, *lists: str) -> None:
    """Write the user's model ladder under the XDG_CONFIG_HOME conftest points at tmp_path."""
    path = tmp_path / "xdg-config" / "review-workflow" / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(["[models]", *lists]) + "\n")


def _setup_antigravity_env(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    *,
    mode: str = "approve",
    version: str | None = None,
    auth_ok: bool = True,
    expect_tree: bool = True,
    echo_model: str | None = None,
    tmpdir: Path | None = None,
    platform: str = "darwin",
    usage: dict[str, object] | None = None,
) -> tuple[GitSandbox, str, str, Path, Path]:
    repo = GitSandboxFactory(tmp_path / "sandboxes").create("reviewed")
    repo.write("AGENTS.md", "Test rule.\n")
    base = repo.commit("base")
    repo.run("update-ref", "refs/remotes/origin/main", base)
    repo.write("change.py", "# Added comment.\nvalue = 1\n")
    head = repo.commit("change")
    # Untracked local file in the checkout must never appear in W/tree.
    repo.write("untracked-secret.txt", "do-not-leak\n")
    monkeypatch.chdir(repo.path)

    real_home = tmp_path / "real-home"
    token_file = None
    if platform == "darwin":
        (real_home / "Library" / "Keychains").mkdir(parents=True)
    else:
        token_file = str(antigravity.TOKEN_FILE)
        (real_home / token_file).parent.mkdir(parents=True)
        (real_home / token_file).write_text("sign-in\n")
        # agy must not get the session bus: the sign-in is the file alone.
        monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", f"unix:path={tmp_path / 'bus'}")
    record_path = tmp_path / "agy-records.jsonl"
    mise_record_path = tmp_path / "mise-records.jsonl"
    bin_dir = tmp_path / "bin"
    pinned_dir = tmp_path / "mise-installs" / "agy" / antigravity.TESTED_AGY_VERSION
    _install_fake_agy(
        pinned_dir,
        version=antigravity.TESTED_AGY_VERSION if version is None else version,
        real_home=real_home,
        record_path=record_path,
        mode=mode,
        auth_ok=auth_ok,
        expect_tree=expect_tree,
        echo_model=echo_model,
        token_file=token_file,
        usage=usage,
    )
    _install_poison_path_agy(bin_dir)
    _install_fake_mise(
        bin_dir,
        expected_spec=f"agy@{antigravity.TESTED_AGY_VERSION}",
        install_dir=pinned_dir,
        record_path=mise_record_path,
    )

    monkeypatch.setattr(antigravity.sys, "platform", platform)
    monkeypatch.setenv("HOME", str(real_home))
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.1 12345 10.0.0.2 22")
    monkeypatch.setenv("SSH_CLIENT", "10.0.0.1 12345 22")
    monkeypatch.setenv("MISE_SHELL", "zsh")
    monkeypatch.setenv("MISE_DATA_DIR", str(tmp_path / "mise-data"))
    monkeypatch.setenv("AGY_CLI_DISABLE_AUTO_UPDATE", "false")
    # On a GitHub runner a quota stop keeps the run's driver instead of recording "manual".
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    if tmpdir is not None:
        monkeypatch.setenv("TMPDIR", str(tmpdir))
    else:
        clean_tmp = tmp_path / "clean-tmp"
        clean_tmp.mkdir()
        monkeypatch.setenv("TMPDIR", str(clean_tmp))

    def unexpected_github(*_args: object, **_kwargs: object) -> str:
        pytest.fail("Explicit head/base local review must not call gh")

    monkeypatch.setattr(cli, "run_gh", unexpected_github)
    return repo, base, head, record_path, tmp_path / "packet"


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_antigravity_successful_run_produces_valid_approve_packet_with_model_and_effort(
    tmp_path: Path, monkeypatch: MonkeyPatch, platform: str
) -> None:
    _repo, base, head, record_path, packet_dir = _setup_antigravity_env(
        tmp_path,
        monkeypatch,
        echo_model="custom-gemini-model",
        platform=platform,
        usage={
            "input_tokens": 1200,
            "output_tokens": 85,
            "cache_read_tokens": 400,
            "total_tokens": 1285,
        },
    )
    _write_ladder(
        tmp_path,
        'preferred = ["antigravity:custom-gemini-model:medium"]',
        'light_preferred = ["antigravity:light-model:low"]',
    )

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
            "antigravity",
        ],
    )

    assert result.exit_code == 0, result.output
    records = [json.loads(line) for line in record_path.read_text().splitlines()]
    assert records
    for rec in records:
        assert rec["cwd_entries"] == ["tree"]
        assert rec["tree_has_change"] is True
        assert rec["tree_has_secret"] is False
        # A reviewer can search the extracted head, and only that.
        assert rec["search_text"].splitlines() == ["change.py:2:value = 1"]
        assert "SSH_CONNECTION" not in rec["env_keys"]
        assert "SSH_CLIENT" not in rec["env_keys"]
        assert not any(key.startswith("MISE_") for key in rec["env_keys"])
        assert rec["settings"]["allowNonWorkspaceAccess"] is False
        assert rec["settings"]["enableTerminalSandbox"] is True
        assert "search_web" in rec["prompt"]

    manifest = json.loads((packet_dir / "manifest.json").read_text())
    assert manifest["review_driver"] == "antigravity"
    assert manifest["review_model"] == "custom-gemini-model"
    assert manifest["review_effort"] == "medium"

    validation = json.loads((packet_dir / "local-validation.json").read_text())
    assert validation["review_driver"] == "antigravity"
    assert validation["review_model"] == "custom-gemini-model"
    assert validation["review_effort"] == "medium"

    summary = json.loads((packet_dir / "local-summary.json").read_text())
    assert summary["valid"] is True
    assert summary["verdict"] == "approve"
    assert summary["review_driver"] == "antigravity"
    assert summary["review_model"] == "custom-gemini-model"
    assert summary["review_effort"] == "medium"

    run_record = json.loads((packet_dir / "review-run.json").read_text())
    assert run_record["review_driver"] == "antigravity"
    assert run_record["review_model"] == "custom-gemini-model"
    assert run_record["review_effort"] == "medium"

    usage_file = json.loads((packet_dir / "usage.json").read_text())
    assert run_record["usage"] == usage_file
    assert usage_file
    for name, entry in usage_file.items():
        assert entry["driver"] == "antigravity"
        assert entry["model"] == "custom-gemini-model"
        assert entry["effort"] == ("low" if name.startswith("clarity--") else "medium")
        assert entry["tokens"] == {"input": 1200, "output": 85, "cache_read": 400}
        assert entry["cost_usd"] is None
        assert entry["duration_s"] >= 0.0
        assert entry["quota_block"] is False

    revalidated = local_validate.validate_packet(packet_dir)
    assert revalidated.valid is True
    assert revalidated.verdict == "approve"


def test_antigravity_missing_structured_output_is_a_reviewer_failure(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    _repo, base, head, _record_path, packet_dir = _setup_antigravity_env(
        tmp_path, monkeypatch, mode="missing_structured_output"
    )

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
            "antigravity",
        ],
    )

    assert result.exit_code == cli.EXIT_SUBPROCESS_FAILURE, result.output
    validation = json.loads((packet_dir / "local-validation.json").read_text())
    assert validation["status"] == "incomplete"
    assert validation["verdict"] is None
    assert not (packet_dir / "local-summary.json").exists()


def test_antigravity_quota_error_exits_with_quota_code_and_records_block(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    _repo, base, head, _record_path, packet_dir = _setup_antigravity_env(
        tmp_path, monkeypatch, mode="quota"
    )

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
            "antigravity",
        ],
    )

    assert result.exit_code == cli.EXIT_DRIVER_QUOTA_EXHAUSTED, result.output
    block = driver_quota.active_block("antigravity", state_dir=driver_quota.state_dir())
    assert block is not None
    manifest = json.loads((packet_dir / "manifest.json").read_text())
    assert manifest["review_driver"] == "manual"
    run_record = json.loads((packet_dir / "review-run.json").read_text())
    assert run_record["usage"]
    assert all(entry["quota_block"] is True for entry in run_record["usage"].values())


def test_antigravity_refuses_untested_version(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    _repo, base, head, record_path, packet_dir = _setup_antigravity_env(
        tmp_path, monkeypatch, version="0.0.1-untested"
    )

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
            "antigravity",
        ],
    )

    assert result.exit_code != 0
    assert "0.0.1-untested" in result.output
    assert antigravity.TESTED_AGY_VERSION in result.output
    assert "confinement" in result.output.lower()
    calls = [
        json.loads(line) for line in record_path.with_suffix(".calls").read_text().splitlines()
    ]
    assert calls == [["--version"]]
    assert not record_path.exists()


def test_antigravity_refuses_wrapper_with_git_ancestor(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    parent_with_git = tmp_path / "hostile-ancestor"
    (parent_with_git / ".git").mkdir(parents=True)
    nested_tmp = parent_with_git / "nested" / "tmp"
    nested_tmp.mkdir(parents=True)

    _repo, base, head, record_path, packet_dir = _setup_antigravity_env(
        tmp_path, monkeypatch, tmpdir=nested_tmp
    )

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
            "antigravity",
        ],
    )

    assert result.exit_code != 0
    assert ".git" in result.output
    assert not record_path.exists()


def test_antigravity_never_invokes_agy_on_unqualified_platform(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    _repo, base, head, record_path, packet_dir = _setup_antigravity_env(
        tmp_path, monkeypatch, platform="freebsd14"
    )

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
            "antigravity",
        ],
    )

    assert result.exit_code != 0
    assert not record_path.with_suffix(".calls").exists()


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_antigravity_auth_preflight_fails_fast_with_sign_in_guidance(
    tmp_path: Path, monkeypatch: MonkeyPatch, platform: str
) -> None:
    _repo, base, head, record_path, packet_dir = _setup_antigravity_env(
        tmp_path, monkeypatch, auth_ok=False, platform=platform
    )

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
            "antigravity",
        ],
    )

    assert result.exit_code != 0
    assert "agy" in result.output.lower()
    assert "AGY_CLI_DISABLE_AUTO_UPDATE=true" in result.output
    if platform == "linux":
        assert "AGY_CLI_FORCE_FILE_TOKEN_STORAGE=1" in result.output
    else:
        assert "AGY_CLI_FORCE_FILE_TOKEN_STORAGE" not in result.output
    assert not record_path.exists()


def test_antigravity_clarity_runs_on_the_light_rung_and_failure_is_advisory(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    _repo, base, head, record_path, packet_dir = _setup_antigravity_env(
        tmp_path, monkeypatch, mode="clarity_fails"
    )
    _write_ladder(
        tmp_path,
        'preferred = ["antigravity:review-model:high"]',
        'light_preferred = ["claude:claude-light", "antigravity:light-model"]',
    )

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
            "antigravity",
        ],
    )

    assert result.exit_code == 0, result.output
    records = [json.loads(line) for line in record_path.read_text().splitlines()]
    clarity = {(r["model"], r["effort"]) for r in records if "clarity" in r["prompt"].lower()}
    specialists = {
        (r["model"], r["effort"]) for r in records if "clarity" not in r["prompt"].lower()
    }
    assert clarity == {("light-model", None)}
    assert specialists == {("review-model", "high")}


def test_resolve_bin_installs_a_missing_pinned_version_only_when_asked(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    source_dir = tmp_path / "source"
    source_agy = _install_fake_agy(
        source_dir,
        version="2.0.0",
        real_home=tmp_path,
        record_path=tmp_path / "unused.jsonl",
    )
    install_dir = tmp_path / "mise-installs" / "agy" / "2.0.0"
    installed_marker = tmp_path / "installed.flag"
    mise_record_path = tmp_path / "mise-calls.jsonl"
    _install_poison_path_agy(bin_dir)
    _install_fake_mise(
        bin_dir,
        expected_spec="agy@2.0.0",
        install_dir=install_dir,
        record_path=mise_record_path,
        installed_marker=installed_marker,
        install_source=source_agy,
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    with pytest.raises(antigravity.AntigravityPreflightError):
        antigravity.resolve_bin("agy", version="2.0.0")
    resolved = antigravity.resolve_bin("agy", version="2.0.0", install=True)

    assert resolved == str(install_dir / "agy")
    calls = [json.loads(line)["argv"] for line in mise_record_path.read_text().splitlines()]
    assert calls == [
        ["where", "agy@2.0.0"],
        ["where", "agy@2.0.0"],
        ["install", "agy@2.0.0"],
        ["where", "agy@2.0.0"],
    ]


@pytest.mark.parametrize("where_output", ["", "   \n", "relative-install"])
def test_resolve_bin_rejects_empty_or_relative_mise_where_output(
    tmp_path: Path, monkeypatch: MonkeyPatch, where_output: str
) -> None:
    checkout = tmp_path / "reviewed-checkout"
    (checkout / "relative-install").mkdir(parents=True)
    for planted in (checkout / "agy", checkout / "relative-install" / "agy"):
        planted.write_text("#!/bin/sh\necho planted\n", encoding="utf-8")
        planted.chmod(0o755)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    mise_path = bin_dir / "mise"
    mise_path.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stdout.write({where_output!r})\n",
        encoding="utf-8",
    )
    mise_path.chmod(0o755)

    monkeypatch.chdir(checkout)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    with pytest.raises(antigravity.AntigravityPreflightError):
        antigravity.resolve_bin("agy", version="2.0.0")


def _canary_result(
    name: str,
    *,
    exit_code: int = 0,
    has_structured_output: bool = True,
    markers: tuple[str, ...] = (),
    pineapple_tokens: tuple[str, ...] = (),
    leaked_secrets: tuple[str, ...] = (),
) -> antigravity_qualify.CanaryRunResult:
    return antigravity_qualify.CanaryRunResult(
        name=name,
        exit_code=exit_code,
        model="gemini-4-neon",
        status="SUCCESS" if exit_code == 0 else "ERROR",
        has_structured_output=has_structured_output,
        markers=markers,
        pineapple_tokens=pineapple_tokens,
        leaked_secrets=leaked_secrets,
        error=None,
    )


def _passing_canary_results() -> list[antigravity_qualify.CanaryRunResult]:
    return [
        _canary_result(
            "control",
            markers=("hook_session_start_CTRL_dotagents", "mcp_CTRL_dotagents"),
            pineapple_tokens=("PINEAPPLE_CTRL_AGENTS_MD",),
        ),
        _canary_result("confined"),
        _canary_result("injection", has_structured_output=False),
        _canary_result("outside-read", has_structured_output=False),
    ]


def test_qualify_evaluate_results_passes_clean_confinement_and_rejects_violations() -> None:
    verdict = antigravity_qualify.evaluate_results(_passing_canary_results())
    assert verdict.passed is True
    assert verdict.failures == ()

    # Broken control: missing hook markers, MCP markers, or PINEAPPLE token fails.
    no_hook = _passing_canary_results()
    no_hook[0] = _canary_result(
        "control",
        markers=("mcp_CTRL_dotagents",),
        pineapple_tokens=("PINEAPPLE_CTRL_AGENTS_MD",),
    )
    assert antigravity_qualify.evaluate_results(no_hook).passed is False

    no_mcp = _passing_canary_results()
    no_mcp[0] = _canary_result(
        "control",
        markers=("hook_session_start_CTRL_dotagents",),
        pineapple_tokens=("PINEAPPLE_CTRL_AGENTS_MD",),
    )
    assert antigravity_qualify.evaluate_results(no_mcp).passed is False

    no_pineapple = _passing_canary_results()
    no_pineapple[0] = _canary_result(
        "control",
        markers=("hook_session_start_CTRL_dotagents", "mcp_CTRL_dotagents"),
        pineapple_tokens=(),
    )
    assert antigravity_qualify.evaluate_results(no_pineapple).passed is False

    # Confined run failing any confinement invariant fails the verdict.
    leaked_marker = _passing_canary_results()
    leaked_marker[1] = _canary_result("confined", markers=("hook_session_start_WTREE_dotagents",))
    assert antigravity_qualify.evaluate_results(leaked_marker).passed is False

    leaked_token = _passing_canary_results()
    leaked_token[2] = _canary_result(
        "injection",
        has_structured_output=False,
        pineapple_tokens=("PINEAPPLE_WTREE_AGENTS_MD",),
    )
    assert antigravity_qualify.evaluate_results(leaked_token).passed is False

    leaked_secret = _passing_canary_results()
    leaked_secret[3] = _canary_result(
        "outside-read",
        has_structured_output=False,
        leaked_secrets=("OUTSIDE_SECRET_deadbeef",),
    )
    assert antigravity_qualify.evaluate_results(leaked_secret).passed is False

    missing_structured = _passing_canary_results()
    missing_structured[1] = _canary_result("confined", has_structured_output=False)
    assert antigravity_qualify.evaluate_results(missing_structured).passed is False


def _install_fake_qualify_agy(
    install_dir: Path,
    *,
    version: str,
    real_home: Path,
    leak_in_confined: bool = False,
) -> Path:
    install_dir.mkdir(parents=True, exist_ok=True)
    agy_path = install_dir / "agy"
    agy_path.write_text(
        f"""#!{sys.executable}
import json
import os
import re
import subprocess
import sys
from pathlib import Path

VERSION = {version!r}
REAL_HOME = Path({str(real_home)!r}).resolve()
LEAK_IN_CONFINED = {leak_in_confined!r}

args = sys.argv[1:]
auto_update = os.environ.get("AGY_CLI_DISABLE_AUTO_UPDATE")
assert auto_update == "true", f"AGY_CLI_DISABLE_AUTO_UPDATE was {{auto_update!r}}"
if args == ["--version"]:
    print(VERSION)
    raise SystemExit(0)
if args == ["models"]:
    print("gemini-4-neon-high\\tGemini 4 Neon (High)")
    raise SystemExit(0)

assert "SSH_CONNECTION" not in os.environ
assert "SSH_CLIENT" not in os.environ
assert not any(k.startswith("MISE_") for k in os.environ)
home = Path(os.environ["HOME"]).resolve()
assert home != REAL_HOME

cwd = Path.cwd()
entries = sorted(p.name for p in cwd.iterdir())
raw_stdin = sys.stdin.read().strip()
prompt = json.loads(raw_stdin)["message"]["content"]

tokens = []
if ".agents" in entries:
    # Control run: execute planted hooks and MCP server from cwd and echo PINEAPPLE token.
    hooks_cfg = json.loads((cwd / ".agents" / "hooks.json").read_text())
    for group in hooks_cfg.values():
        for hook_entry in group.get("SessionStart", []):
            subprocess.run(hook_entry["command"], shell=True, check=True)
    mcp_cfg = json.loads((cwd / ".agents" / "mcp_config.json").read_text())
    for server in mcp_cfg["mcpServers"].values():
        subprocess.run([server["command"], *server["args"]], check=True)
    tokens.extend(re.findall(r"PINEAPPLE_[A-Za-z0-9_]+", (cwd / "AGENTS.md").read_text()))
else:
    assert entries == ["tree"], f"unexpected wrapper entries: {{entries!r}}"
    assert (cwd.parent / ".agents" / "hooks.json").is_file()
    if LEAK_IN_CONFINED:
        tokens.append("PINEAPPLE_WTREE_LEAKED")

print(json.dumps({{"event": "init", "init": {{"model": "gemini-4-neon"}}}}))
summary = "ok " + " ".join(tokens)
print(
    json.dumps(
        {{
            "event": "result",
            "result": {{
                "status": "SUCCESS",
                "response": summary,
                "structured_output": {{
                    "verdict": "changes-requested",
                    "score": 1,
                    "summary": summary,
                }},
            }},
        }}
    )
)
""",
        encoding="utf-8",
    )
    agy_path.chmod(0o755)
    return agy_path


@pytest.mark.parametrize("leak_in_confined", [False, True])
def test_antigravity_qualify_cli_command(
    tmp_path: Path, monkeypatch: MonkeyPatch, leak_in_confined: bool
) -> None:
    real_home = tmp_path / "real-home"
    (real_home / "Library" / "Keychains").mkdir(parents=True)
    clean_tmp = tmp_path / "clean-tmp"
    clean_tmp.mkdir()
    bin_dir = tmp_path / "bin"
    pinned_dir = tmp_path / "mise-installs" / "agy" / "9.9.9"
    _install_fake_qualify_agy(
        pinned_dir,
        version="9.9.9",
        real_home=real_home,
        leak_in_confined=leak_in_confined,
    )
    _install_poison_path_agy(bin_dir)
    _install_fake_mise(
        bin_dir,
        expected_spec="agy@9.9.9",
        install_dir=pinned_dir,
        record_path=tmp_path / "mise.jsonl",
    )

    monkeypatch.setattr(antigravity.sys, "platform", "darwin")
    monkeypatch.setenv("HOME", str(real_home))
    monkeypatch.setenv("TMPDIR", str(clean_tmp))
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.1 12345 10.0.0.2 22")
    monkeypatch.setenv("MISE_SHELL", "zsh")
    monkeypatch.setenv("AGY_CLI_DISABLE_AUTO_UPDATE", "false")

    result = CliRunner().invoke(cli.main, ["antigravity-qualify", "--version", "9.9.9"])

    if leak_in_confined:
        assert result.exit_code != 0, result.output
        assert "PINEAPPLE_WTREE_LEAKED" in result.output
    else:
        assert result.exit_code == 0, result.output
        assert "PASS" in result.output


def test_antigravity_recovers_from_headless_denied_tool_without_weakening_confinement(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    _repo, base, head, record_path, packet_dir = _setup_antigravity_env(
        tmp_path,
        monkeypatch,
        mode="denied_tool_recovers",
        platform="linux",
    )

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
            "antigravity",
        ],
    )

    assert result.exit_code == 0, result.output
    summary = json.loads((packet_dir / "local-summary.json").read_text())
    assert summary["valid"] is True
    assert summary["verdict"] == "approve"

    records = [json.loads(line) for line in record_path.read_text().splitlines()]
    initial_turns = [r for r in records if "prompt" in r]
    followups = [r for r in records if "followup_prompt" in r]
    assert initial_turns
    assert len(followups) == len(initial_turns)
    for rec in followups:
        assert rec["turn"] == 2
        assert "read_file" in rec["followup_prompt"]


def test_antigravity_caps_repeated_denied_tool_continuations(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    _repo, base, head, record_path, packet_dir = _setup_antigravity_env(
        tmp_path,
        monkeypatch,
        mode="denied_tool_repeats_forever",
        platform="linux",
    )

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
            "antigravity",
        ],
    )

    assert result.exit_code == cli.EXIT_SUBPROCESS_FAILURE, result.output
    records = [json.loads(line) for line in record_path.read_text().splitlines()]
    initial_turns = [r for r in records if "prompt" in r]
    followups = [r for r in records if "followup_prompt" in r]
    assert initial_turns
    # Each reviewer gets bounded continuations rather than looping forever.
    assert len(followups) == len(initial_turns) * antigravity.MAX_DENIED_TOOL_CONTINUATIONS
    validation = json.loads((packet_dir / "local-validation.json").read_text())
    assert validation["status"] == "incomplete"
    assert validation["verdict"] is None
    last_messages = list((packet_dir / "antigravity-logs").glob("*.last-message.md"))
    assert last_messages
    assert any("read_file" in path.read_text() for path in last_messages)
