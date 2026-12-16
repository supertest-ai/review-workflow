from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import pytest
from conftest import CODEX_USAGE_LIMIT_STDERR as CODEX_QUOTA_STDERR
from pytest_git_guard import GitSandbox
from review_workflow import driver_quota

if TYPE_CHECKING:
    from pathlib import Path


def _local(year: int, month: int, day: int, hour: int, minute: int) -> datetime:
    """The naive wall-clock time the provider printed, in this machine's zone."""
    return datetime(year, month, day, hour, minute).astimezone()


def test_detect_reads_the_codex_reset_time_out_of_its_own_error() -> None:
    block = driver_quota.detect("codex", CODEX_QUOTA_STDERR)

    assert block is not None
    assert block.driver == "codex"
    assert block.reset_reported is True
    assert block.reset_at == _local(2026, 9, 7, 19, 56)
    assert "usage limit" in block.reported


@pytest.mark.parametrize(
    ("line", "reset_at"),
    [
        (
            "ERROR: You've hit your usage limit. Try again in 4 hours 30 minutes.",
            datetime(2026, 9, 4, 5, 30, tzinfo=UTC),
        ),
        ("Rate limit reached. Resets in 2 hours.", datetime(2026, 9, 4, 3, 0, tzinfo=UTC)),
        ("Model quota resets in 45 minutes.", datetime(2026, 9, 4, 1, 45, tzinfo=UTC)),
        (
            "Model quota exhausted. Resets in 108h18m46s.",
            datetime(2026, 9, 8, 13, 18, 46, tzinfo=UTC),
        ),
        ("quota exceeded; quotaResetDelay=180s", datetime(2026, 9, 4, 1, 3, tzinfo=UTC)),
        (
            "quota exceeded; quotaResetTimeStamp=2026-12-09T04:00:00Z",
            datetime(2026, 12, 9, 4, 0, tzinfo=UTC),
        ),
        (
            "You've hit your 5-hour limit \u00b7 resets 4:30pm (UTC)",
            datetime(2026, 9, 4, 16, 30, tzinfo=UTC),
        ),
        (
            "You've hit your 5-hour limit \u00b7 resets 12:15am (UTC)",
            datetime(2026, 9, 5, 0, 15, tzinfo=UTC),
        ),
        (
            '{"is_error":true,"result":"You\'ve hit your weekly limit \u00b7 '
            'resets Sep 9, 10am (Europe/London)"}',
            datetime(2026, 9, 9, 10, 0, tzinfo=ZoneInfo("Europe/London")),
        ),
    ],
)
def test_detect_reads_the_reset_the_provider_named(line: str, reset_at: datetime) -> None:
    now = datetime(2026, 9, 4, 1, 0, tzinfo=UTC)

    block = driver_quota.detect("antigravity", line, now=now)

    assert block is not None
    assert block.reset_reported is True
    assert block.reset_at == reset_at


@pytest.mark.parametrize(
    "line",
    [
        "Error: QUOTA_EXHAUSTED for model gemini-4-neon",
        "rpc error: code = ResourceExhausted desc = RESOURCE_EXHAUSTED",
        "MODEL_CAPACITY_EXHAUSTED: no capacity available",
        '{"type":"error","error":{"type":"usage_limit_reached"}}',
        "Claude usage limit reached. Your limit will reset at 3pm.",
    ],
)
def test_detect_recognizes_quota_errors_that_name_no_reset(line: str) -> None:
    now = datetime(2026, 9, 4, 1, 0, tzinfo=UTC)

    block = driver_quota.detect("claude", line, now=now)

    assert block is not None
    assert block.reset_reported is False
    assert block.reset_at > now


@pytest.mark.parametrize(
    "text",
    [
        "",
        "FINDINGS\n- id: quota-1\n  The usage limit check never fires when the plan resets.",
        "ERROR: unexpected status 404 Not Found (chatgpt.com/backend-api/codex/models)",
        "codex_skills_extension::host_service: failed to install system skills: "
        "Directory not empty (os error 66)",
        "Connection resets in 30 seconds after idle timeout.",
    ],
)
def test_detect_ignores_output_that_is_not_a_quota_refusal(text: str) -> None:
    """A reviewer discussing quota code, and every other machinery failure,
    must not take the driver out of commission."""
    assert driver_quota.detect("codex", text) is None


def test_recorded_block_is_active_until_its_reset_time(tmp_path: Path) -> None:
    block = driver_quota.detect("codex", CODEX_QUOTA_STDERR)
    assert block is not None
    driver_quota.record(block, state_dir=tmp_path)

    before = driver_quota.active_block(
        "codex", now=block.reset_at - timedelta(minutes=1), state_dir=tmp_path
    )
    assert before is not None
    assert before.reset_at == block.reset_at
    assert before.reported == block.reported


def test_a_block_expires_at_its_reset_time_and_clears_itself(tmp_path: Path) -> None:
    block = driver_quota.detect("codex", CODEX_QUOTA_STDERR)
    assert block is not None
    path = driver_quota.record(block, state_dir=tmp_path)
    assert path is not None

    assert driver_quota.active_block("codex", now=block.reset_at, state_dir=tmp_path) is None
    assert not path.exists()


def test_a_block_covers_only_the_driver_it_names(tmp_path: Path) -> None:
    block = driver_quota.detect("codex", CODEX_QUOTA_STDERR)
    assert block is not None
    driver_quota.record(block, state_dir=tmp_path)

    now = block.reset_at - timedelta(minutes=1)
    assert driver_quota.active_block("claude", now=now, state_dir=tmp_path) is None


def test_an_undeletable_mark_never_blocks_a_run(tmp_path: Path, monkeypatch) -> None:
    """The cleanup is opportunistic. A mark that cannot be removed — a
    read-only state dir, a racing sibling worktree — must still read as
    expired rather than raising out of a review that was about to run."""
    block = driver_quota.detect("codex", CODEX_QUOTA_STDERR)
    assert block is not None
    driver_quota.record(block, state_dir=tmp_path)

    def refuse_to_unlink(*_args: object, **_kwargs: object) -> None:
        raise OSError("read-only file system")

    monkeypatch.setattr(driver_quota.Path, "unlink", refuse_to_unlink)

    assert driver_quota.active_block("codex", now=block.reset_at, state_dir=tmp_path) is None


def test_a_mark_that_cannot_be_written_does_not_crash_the_run(tmp_path: Path) -> None:
    """Recording is a favour to the next run, never a precondition for this
    one — the failure it describes still has to be reported."""
    unwritable = tmp_path / "file-not-a-dir"
    unwritable.write_text("")
    block = driver_quota.detect("codex", CODEX_QUOTA_STDERR)
    assert block is not None

    assert driver_quota.record(block, state_dir=unwritable) is None


def test_unreadable_state_never_blocks_a_run(tmp_path: Path) -> None:
    """Machine-local state is a convenience. A corrupt file must not be the
    reason a review cannot run."""
    (tmp_path / "codex.json").write_text("{ not json")

    assert driver_quota.active_block("codex", state_dir=tmp_path) is None


def test_recording_the_same_driver_twice_replaces_the_window(tmp_path: Path) -> None:
    first = driver_quota.detect("codex", CODEX_QUOTA_STDERR)
    assert first is not None
    driver_quota.record(first, state_dir=tmp_path)
    later = driver_quota.detect(
        "codex",
        "ERROR: You've hit your usage limit. Try again at Sep 8th, 2026 7:56 PM.",
    )
    assert later is not None
    path = driver_quota.record(later, state_dir=tmp_path)
    assert path is not None

    seen = driver_quota.active_block("codex", now=first.reset_at, state_dir=tmp_path)
    assert seen is not None
    assert seen.reset_at == later.reset_at


def test_a_block_recorded_in_one_worktree_is_seen_from_its_sibling(
    tmp_path: Path, monkeypatch
) -> None:
    """The property the whole design rests on: agents run in sibling
    worktrees, so a discovery in one must spare the next one a wasted run."""
    main = GitSandbox.create(tmp_path / "git-worktree-sandbox")
    main.write("README.md", "test repository\n")
    main.commit("initial")
    linked = main.add_worktree("linked")
    monkeypatch.delenv(driver_quota.STATE_DIR_ENV, raising=False)
    monkeypatch.chdir(main.path)
    block = driver_quota.detect("codex", CODEX_QUOTA_STDERR)
    assert block is not None
    driver_quota.record(block, state_dir=driver_quota.state_dir())

    monkeypatch.chdir(linked.path)
    seen = driver_quota.active_block(
        "codex",
        state_dir=driver_quota.state_dir(),
        now=block.reset_at - timedelta(minutes=1),
    )

    assert seen is not None
    assert seen.reset_at == block.reset_at
