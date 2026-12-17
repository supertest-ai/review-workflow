"""Antigravity (:code:`agy`) review driver isolation, preflight, and stream framing.

The driver runs on macOS and Linux, pins :code:`agy` to :data:`TESTED_AGY_VERSION`,
and launches every subprocess from a clean environment inside an empty
temporary wrapper directory with no :code:`.git` ancestor so workspace hooks,
MCP servers, rules, skills, :code:`AGENTS.md`, and :code:`GEMINI.md` in the
reviewed tree never load or execute.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import pwd
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from review_workflow import tree_tools

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

TESTED_AGY_VERSION = "1.5.27"
"""The only :code:`agy` CLI version whose confinement has been proven."""

# Passed via --settings on every review call to deny shell, write, and URL tools
# and confine file reads to the wrapper workspace. A deny rule beats every allow
# rule, so MCP is not denied outright: `request-review` refuses any MCP tool the
# allow list does not name, because a headless run has nobody to approve it.
SETTINGS: dict[str, object] = {
    "agentMode": "",
    "toolPermission": "request-review",
    "enableTerminalSandbox": True,
    "allowNonWorkspaceAccess": False,
    "disableSlashCommands": True,
    "permissions": {
        "deny": [
            "command(*)",
            "write_file(*)",
            "read_url(*)",
            "execute_url(*)",
        ],
        "allow": [f"mcp({tree_tools.SERVER_NAME}/*)"],
    },
}

_PREFLIGHT_TIMEOUT_SECONDS = 30
_MISE_INSTALL_TIMEOUT_SECONDS = 300
MAX_DENIED_TOOL_CONTINUATIONS = 3
"""Maximum follow-up turns sent in one :code:`stream-json` session after headless tool auto-deny."""


class AntigravityPreflightError(RuntimeError):
    """Raised when the Antigravity driver cannot safely run on this host."""


@dataclass(frozen=True, slots=True)
class AntigravityRunOutput:
    """Parsed fields from one :code:`agy --output-format stream-json` run."""

    model: str | None
    structured_output: object | None
    status: str | None
    error: str | None
    response: str | None
    denied_actions: tuple[str, ...] = ()
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cost_usd: float | None = None


@dataclass(frozen=True, slots=True)
class AntigravitySessionResult:
    """Exit status, logs, and parsed terminal output from one :code:`agy` review session."""

    returncode: int
    stdout: str
    stderr: str
    output: AntigravityRunOutput


TOKEN_FILE = Path(".gemini") / "antigravity-cli" / "antigravity-oauth-token"
"""Where :code:`agy` keeps its sign-in under :code:`HOME` on Linux, relative to :code:`HOME`."""

# Undocumented: agy 1.5.27 then keeps its sign-in only in TOKEN_FILE and opens no D-Bus
# connection, which nicely denies a review anyway. Recheck it when bumping TESTED_AGY_VERSION.
_FILE_TOKEN_STORAGE = "AGY_CLI_FORCE_FILE_TOKEN_STORAGE"
_DISABLE_AUTO_UPDATE = "AGY_CLI_DISABLE_AUTO_UPDATE"


def _sign_in_command() -> str:
    if sys.platform == "linux":
        return f"`{_FILE_TOKEN_STORAGE}=1 {_DISABLE_AUTO_UPDATE}=true agy`"
    return f"`{_DISABLE_AUTO_UPDATE}=true agy`"


def require_supported_platform() -> None:
    """Fail loudly on any platform other than macOS and Linux."""

    if sys.platform not in ("darwin", "linux"):
        raise AntigravityPreflightError(
            "The antigravity review driver is supported only on macOS and Linux."
        )


def resolve_bin(
    bin_name: str = "agy", *, version: str = TESTED_AGY_VERSION, install: bool = False
) -> str:
    """Return an absolute path for *bin_name*, pinning :code:`agy` via :code:`mise`.

    When *bin_name* is :code:`"agy"`, resolves :code:`agy@<version>` once through
    :code:`mise where` so the driver never depends on whatever :code:`agy` sits
    on :code:`PATH` and never runs :code:`agy` through :code:`mise` at invocation
    time. With :code:`install`, a missing pinned version is installed first.
    """

    if Path(bin_name).is_absolute():
        if Path(bin_name).is_file():
            return bin_name
        raise AntigravityPreflightError(f"Antigravity binary not found at `{bin_name}`.")
    if bin_name == "agy":
        return _resolve_pinned_agy(version=version, install=install)
    found = shutil.which(bin_name)
    if found:
        return found
    raise AntigravityPreflightError(
        f"Could not locate `{bin_name}` on PATH; install `agy` before using --driver antigravity."
    )


def _resolve_pinned_agy(*, version: str, install: bool) -> str:
    """Resolve :code:`agy@<version>` through :code:`mise`, installing it if missing and asked to."""

    mise_bin = shutil.which("mise")
    if not mise_bin:
        raise AntigravityPreflightError(
            f"Could not locate `mise` on PATH to resolve pinned `agy@{version}`; "
            "install mise or pass an absolute --antigravity-bin path."
        )
    spec = f"agy@{version}"
    with tempfile.TemporaryDirectory(prefix="review-agy-mise-") as mise_cwd:
        where_run = _run_mise([mise_bin, "where", spec], cwd=Path(mise_cwd))
        if where_run.returncode != 0 and not install:
            raise AntigravityPreflightError(f"pinned `{spec}` is not installed")
        if where_run.returncode != 0:
            install_run = _run_mise(
                [mise_bin, "install", spec],
                cwd=Path(mise_cwd),
                timeout=_MISE_INSTALL_TIMEOUT_SECONDS,
            )
            if install_run.returncode != 0:
                detail = (install_run.stderr or install_run.stdout).strip()
                raise AntigravityPreflightError(
                    f"Failed to install pinned `{spec}` via mise "
                    f"(exit {install_run.returncode}): {detail}"
                )
            where_run = _run_mise([mise_bin, "where", spec], cwd=Path(mise_cwd))
            if where_run.returncode != 0:
                detail = (where_run.stderr or where_run.stdout).strip()
                raise AntigravityPreflightError(
                    f"`mise where {spec}` failed after install "
                    f"(exit {where_run.returncode}): {detail}"
                )
    raw_dir = where_run.stdout.strip()
    if not raw_dir:
        raise AntigravityPreflightError(
            f"`mise where {spec}` returned empty output; refusing to probe the current directory."
        )
    install_dir = Path(raw_dir)
    if not install_dir.is_absolute():
        raise AntigravityPreflightError(
            f"`mise where {spec}` returned non-absolute path `{raw_dir}`."
        )
    for candidate in (install_dir / "agy", install_dir / "bin" / "agy"):
        if candidate.is_file():
            return str(candidate)
    raise AntigravityPreflightError(
        f"Pinned `{spec}` install at {install_dir} does not contain an `agy` binary."
    )


def _run_mise(
    command: list[str],
    *,
    cwd: Path,
    timeout: int = _PREFLIGHT_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise AntigravityPreflightError(f"Failed to run `{' '.join(command)}`: {exc}") from exc


def assert_no_git_ancestor(directory: Path) -> None:
    """Refuse to run if *directory* or any ancestor up to :code:`/` contains :code:`.git`.

    When any ancestor carries :code:`.git`, :code:`agy` walks up the tree and
    executes ancestor hooks and MCP servers unsandboxed.
    """

    seen: set[Path] = set()
    for root in (directory, directory.resolve()):
        for candidate in (root, *root.parents):
            if candidate in seen:
                continue
            seen.add(candidate)
            git_entry = candidate / ".git"
            if git_entry.exists() or git_entry.is_symlink():
                raise AntigravityPreflightError(
                    f"Refusing to run antigravity in {directory}: ancestor {candidate} contains "
                    ".git, which causes agy to walk up and execute ancestor hooks or MCP servers."
                )


def clean_env(
    *,
    home: Path,
    path_env: str | None = None,
    user: str | None = None,
) -> dict[str, str]:
    """Minimal environment for :code:`agy`: no SSH vars, no tokens, isolated :code:`HOME`."""

    resolved_path = os.environ.get("PATH", "") if path_env is None else path_env
    resolved_user = user if user is not None else _current_user()
    env = {
        "PATH": resolved_path,
        "USER": resolved_user,
        "HOME": str(home),
        _DISABLE_AUTO_UPDATE: "true",
    }
    if sys.platform == "linux":
        env[_FILE_TOKEN_STORAGE] = "1"
    return env


def run_agy(
    command: list[str],
    *,
    cwd: Path,
    home: Path,
    input_text: str | None = None,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run one :code:`agy` subprocess through :func:`clean_env` with auto-update disabled."""

    return subprocess.run(
        command,
        cwd=cwd,
        env=clean_env(home=home),
        input=input_text,
        stdin=subprocess.DEVNULL if input_text is None else None,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


@contextlib.contextmanager
def ephemeral_home() -> Iterator[Path]:
    """Temporary :code:`HOME` holding only a symlink to the sign-in.

    That is :code:`Library/Keychains` on macOS and :data:`TOKEN_FILE` on Linux.
    """

    real_home = Path.home()
    if sys.platform != "darwin":
        token = real_home / TOKEN_FILE
        if not token.is_file():
            raise AntigravityPreflightError(
                f"Antigravity sign-in not found at {token}. Sign in once with "
                f"{_sign_in_command()}, then retry."
            )
        with tempfile.TemporaryDirectory(prefix="review-agy-home-") as raw:
            home = Path(raw).resolve()
            (home / TOKEN_FILE).parent.mkdir(parents=True)
            (home / TOKEN_FILE).symlink_to(token)
            yield home
        return
    keychains = real_home / "Library" / "Keychains"
    if not keychains.exists():
        raise AntigravityPreflightError(
            f"macOS Keychains directory not found at {keychains}; "
            "the antigravity driver requires Keychain-backed authentication."
        )
    with tempfile.TemporaryDirectory(prefix="review-agy-home-") as raw:
        home = Path(raw).resolve()
        library = home / "Library"
        library.mkdir()
        (library / "Keychains").symlink_to(keychains)
        yield home


@contextlib.contextmanager
def wrapper_root(
    *,
    extract_tree: Callable[[Path], None] | None = None,
    parent: Path | None = None,
) -> Iterator[Path]:
    """Empty temporary wrapper directory :code:`W` verified to have no :code:`.git` ancestor.

    When *extract_tree* is supplied, the reviewed tree is extracted into
    :code:`W/tree` and :code:`W` is verified to hold nothing else.
    """

    temp_parent: Path | None = parent
    if temp_parent is None:
        env_tmpdir = os.environ.get("TMPDIR") or None
        if env_tmpdir:
            temp_parent = Path(env_tmpdir)
    if temp_parent is not None:
        assert_no_git_ancestor(temp_parent)
    with tempfile.TemporaryDirectory(
        prefix="review-agy-wrapper-",
        dir=str(temp_parent) if temp_parent is not None else None,
    ) as raw:
        wrapper = Path(raw).resolve()
        assert_no_git_ancestor(wrapper)
        if extract_tree is not None:
            tree_dir = wrapper / "tree"
            tree_dir.mkdir()
            extract_tree(tree_dir)
            entries = sorted(entry.name for entry in wrapper.iterdir())
            if entries != ["tree"]:
                raise AntigravityPreflightError(
                    f"Antigravity wrapper {wrapper} must contain only 'tree', found {entries!r}."
                )
        else:
            entries = sorted(entry.name for entry in wrapper.iterdir())
            if entries:
                raise AntigravityPreflightError(
                    f"Antigravity wrapper {wrapper} must be empty, found {entries!r}."
                )
        yield wrapper


def install_tree_tools(home: Path, tree: Path) -> None:
    """Configure :mod:`review_workflow.tree_tools` over *tree* as the only MCP server in *home*."""

    config = home / ".gemini" / "config" / "mcp_config.json"
    config.parent.mkdir(parents=True)
    server = {
        "command": sys.executable,
        # -I keeps the server from importing anything out of its working directory.
        "args": ["-I", "-m", tree_tools.__name__, str(tree)],
    }
    config.write_text(json.dumps({"mcpServers": {tree_tools.SERVER_NAME: server}}))


def preflight(agy_bin: str, *, expected_version: str = TESTED_AGY_VERSION) -> None:
    """Verify the platform, exact *expected_version*, and an active sign-in."""

    require_supported_platform()
    with ephemeral_home() as home, wrapper_root() as wrapper:
        try:
            version_run = run_agy(
                [agy_bin, "--version"],
                cwd=wrapper,
                home=home,
                timeout=_PREFLIGHT_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise AntigravityPreflightError(f"Failed to run `{agy_bin} --version`: {exc}") from exc
        if version_run.returncode != 0:
            detail = (version_run.stderr or version_run.stdout).strip()
            raise AntigravityPreflightError(
                f"`{agy_bin} --version` failed (exit {version_run.returncode}): {detail}"
            )
        observed = version_run.stdout.strip()
        if observed != expected_version:
            raise AntigravityPreflightError(
                f"Unsupported agy version {observed!r}; expected pinned {expected_version} "
                "(confinement was proven only for that version). "
                f"Reinstall `agy@{expected_version}` via mise or qualify the new release before "
                "bumping TESTED_AGY_VERSION."
            )

        # Missing auth causes `agy` review runs to hang for 60s; `agy models` fails fast.
        try:
            auth_run = run_agy(
                [agy_bin, "models"],
                cwd=wrapper,
                home=home,
                timeout=_PREFLIGHT_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise AntigravityPreflightError(f"Failed to run `{agy_bin} models`: {exc}") from exc
        if auth_run.returncode != 0:
            detail = (auth_run.stderr or auth_run.stdout).strip()
            raise AntigravityPreflightError(
                f"Antigravity authentication check failed. Sign in once with {_sign_in_command()}, "
                f"then retry. Detail: {detail}"
            )


def build_command(
    *,
    agy_bin: str,
    schema_path: Path,
    model: str,
    effort: str | None,
) -> list[str]:
    """Command vector for one confined :code:`agy` review subprocess."""

    return [
        agy_bin,
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--json-schema",
        str(schema_path),
        "--model",
        model,
        *(["--effort", effort] if effort else []),
        "--sandbox",
        "--disable-slash-commands",
        "--settings",
        json.dumps(SETTINGS, separators=(",", ":")),
    ]


def user_message_jsonl(prompt: str) -> str:
    """Encode *prompt* as the :code:`stream-json` user event :code:`agy` reads on stdin."""

    return json.dumps({"event": "user", "message": {"content": prompt}}) + "\n"


def task_prompt(*, name: str, prompt_path: Path, has_tree: bool) -> str:
    """Wrap *prompt_path* with wrapper-path and tool instructions for :code:`agy`."""

    prompt = prompt_path.read_text()
    tree_guidance = (
        "The reviewed repository tree is under `tree/` in your working directory "
        "(repository path `<path>` is at `tree/<path>`, for example `tree/AGENTS.md`). "
        "Read repository files only under `tree/`. "
        f"To search it, call the `{tree_tools.SERVER_NAME}` MCP tools `search` (file contents "
        "by regular expression), `find_files` (paths by glob) and `list_directory`; they take "
        "repository paths without the `tree/` prefix. Use them wherever the review prompt asks "
        "for `rg`, `grep`, `ls` or a caller check."
        if has_tree
        else "All required context is inline below; do not read files outside this prompt."
    )
    return f"""You are the {name} reviewer for a repo-owned local review.

{tree_guidance}
Do not use web search (`search_web`) or any external network lookup.
Do not attempt to write files or run shell commands.
Follow the review prompt below exactly and answer with the JSON object its result contract asks for.

<review-prompt>
{prompt}
</review-prompt>
"""


def denied_tool_followup(denied_actions: Sequence[str], *, has_tree: bool) -> str:
    """Follow-up user message sent after headless auto-deny ends a turn before a JSON result."""

    action_list = ", ".join(denied_actions)
    if has_tree:
        scope = (
            "Keep file reads under `tree/` (or use the "
            f"`{tree_tools.SERVER_NAME}` MCP tools `search`, `find_files`, and "
            "`list_directory` with repository paths without the `tree/` prefix), "
            "and finish your review now with the JSON answer the prompt asks for."
        )
    else:
        scope = (
            "Finish your answer now using only the context in the prompt and respond with "
            "the JSON object its result contract asks for."
        )
    return (
        f"Your previous turn stopped because a tool call ({action_list}) was refused by the "
        f"review sandbox policy and cannot run. Do not retry it. {scope}"
    )


def run_review_session(
    command: list[str],
    *,
    prompt: str,
    cwd: Path,
    home: Path,
    has_tree: bool,
    on_denied_retry: Callable[[tuple[str, ...], int], None] | None = None,
) -> AntigravitySessionResult:
    """Run one :code:`stream-json` review session, continuing after headless tool auto-deny."""

    with subprocess.Popen(
        command,
        cwd=cwd,
        env=clean_env(home=home),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    ) as process:
        assert process.stdin is not None
        assert process.stdout is not None
        assert process.stderr is not None

        stderr_chunks: list[str] = []

        def _drain_stderr() -> None:
            assert process.stderr is not None
            stderr_chunks.append(process.stderr.read())

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()

        stdout_lines: list[str] = []
        continuations = 0
        stdin_closed = False

        def _close_stdin() -> None:
            nonlocal stdin_closed
            if stdin_closed:
                return
            stdin_closed = True
            assert process.stdin is not None
            with contextlib.suppress(OSError):
                process.stdin.close()

        def _send_user_turn(text: str) -> bool:
            assert process.stdin is not None
            try:
                process.stdin.write(user_message_jsonl(text))
                process.stdin.flush()
            except OSError:
                return False
            return True

        try:
            if _send_user_turn(prompt):
                for line in process.stdout:
                    stdout_lines.append(line)
                    payload = _extract_result_payload(line)
                    if payload is None:
                        continue
                    status = payload.get("status")
                    structured = payload.get("structured_output")
                    denied = _parse_denied_actions(payload.get("denied_actions"))
                    if (
                        status == "SUCCESS"
                        and structured is None
                        and denied
                        and continuations < MAX_DENIED_TOOL_CONTINUATIONS
                    ):
                        continuations += 1
                        if on_denied_retry is not None:
                            on_denied_retry(denied, continuations)
                        followup = denied_tool_followup(denied, has_tree=has_tree)
                        if not _send_user_turn(followup):
                            break
                        continue
                    _close_stdin()
                    break
            _close_stdin()
            stdout_lines.extend(process.stdout)
        except BaseException:
            _close_stdin()
            process.kill()
            process.wait()
            stderr_thread.join(timeout=5)
            raise

        returncode = process.wait()
        stderr_thread.join()

    stdout = "".join(stdout_lines)
    stderr = "".join(stderr_chunks)
    return AntigravitySessionResult(
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        output=parse_stream_output(stdout),
    )


def _extract_result_payload(line: str) -> dict[str, object] | None:
    raw = line.strip()
    if not raw:
        return None
    try:
        event = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(event, dict) or event.get("event") != "result":
        return None
    payload = event.get("result")
    return payload if isinstance(payload, dict) else None


def _parse_denied_actions(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    actions: list[str] = []
    for entry in raw:
        if isinstance(entry, str) and entry:
            name = entry
        elif isinstance(entry, dict):
            candidate = entry.get("action") or entry.get("display_name")
            if not isinstance(candidate, str) or not candidate:
                continue
            name = candidate
        else:
            continue
        if name not in actions:
            actions.append(name)
    return tuple(actions)


def parse_stream_output(stdout: str) -> AntigravityRunOutput:
    """Extract echoed model and terminal structured output from :code:`stream-json` stdout."""

    model: str | None = None
    result_payload: dict[str, object] | None = None
    for line in stdout.splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("event")
        if kind == "init":
            init = event.get("init")
            if isinstance(init, dict) and isinstance(init.get("model"), str) and init["model"]:
                model = init["model"]
        elif kind == "result":
            payload = event.get("result")
            if isinstance(payload, dict):
                result_payload = payload

    if result_payload is None:
        return AntigravityRunOutput(
            model=model,
            structured_output=None,
            status=None,
            error=None,
            response=None,
        )

    status = result_payload.get("status")
    status_str = status if isinstance(status, str) else None
    error = result_payload.get("error")
    error_str = error if isinstance(error, str) and error else None
    response = result_payload.get("response")
    response_str = response if isinstance(response, str) and response else None
    structured = result_payload.get("structured_output") if status_str == "SUCCESS" else None
    denied_actions = _parse_denied_actions(result_payload.get("denied_actions"))
    raw_usage = result_payload.get("usage")
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    input_tokens = _optional_int(usage.get("input_tokens"))
    output_tokens = _optional_int(usage.get("output_tokens"))
    cache_read_tokens = _optional_int(usage.get("cache_read_tokens"))
    if cache_read_tokens is None:
        cache_read_tokens = _optional_int(usage.get("cache_read_input_tokens"))
    cost_usd = _optional_float(result_payload.get("total_cost_usd"))
    if cost_usd is None:
        cost_usd = _optional_float(result_payload.get("cost_usd"))
    if cost_usd is None:
        cost_usd = _optional_float(usage.get("cost_usd"))
    return AntigravityRunOutput(
        model=model,
        structured_output=structured,
        status=status_str,
        error=error_str,
        response=response_str,
        denied_actions=denied_actions,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cost_usd=cost_usd,
    )


def _optional_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _optional_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    return None


def _current_user() -> str:
    env_user = os.environ.get("USER")
    if env_user:
        return env_user
    try:
        return pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        return str(os.getuid())
