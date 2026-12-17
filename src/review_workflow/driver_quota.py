"""Machine-local record of a review driver that has run out of provider quota.

A driver with no quota left refuses every reviewer it launches, and the
wreckage is indistinguishable from broken machinery: empty results, and a
:code:`specialist.result.missing` per specialist. The provider does say what
happened — in its own stderr, past the excerpt that reaches the error message
— so the cause is present and unread, and the documented response (rerun,
then escalate) spends two more full fan-outs learning nothing.

:func:`detect` recognises that refusal in captured driver output,
:func:`record` marks the driver out of commission until the reset the
provider named, and :func:`active_block` reports the mark so a later run, or
a later task in the same run, can refuse to launch reviewers that cannot
answer. :func:`describe` writes the operator-facing line: which driver, until
when, and what still produces a verdict meanwhile.

State lives under git's common directory — the same machine-scoped, worktree-
shared location the gate's :code:`repo-locks` uses — so a discovery in one
worktree spares the next one a wasted run.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import threading
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel

from review_workflow.git_environment import clean_git_env

# Environment variable that relocates the state directory. Set it to review
# against a driver you have deliberately marked, or to isolate a test run.
STATE_DIR_ENV = "REVIEW_DRIVER_QUOTA_DIR"

UNREPORTED_RESET_COOLDOWN = timedelta(hours=1)
"""How long a driver stays out when the provider says it is out of quota but
names no reset. Short on purpose: over-waiting costs a review the operator
could have had, and under-waiting only costs one run, which re-detects and
re-records the block.

ponytail: fixed window; make it per-provider if one starts reporting resets
in a shape :func:`_reported_reset` cannot read.
"""

# The providers' own words for "you have no quota left", lowercased and with
# apostrophes normalised. Deliberately whole phrases rather than the bare
# "usage limit": these run over reviewer output, and a reviewer reading code
# about quotas writes that fragment in prose.
_QUOTA_MARKERS = (
    "you've hit your usage limit",
    "usage limit reached",
    "usage_limit_reached",
    "exceeded your current quota",
    "insufficient_quota",
    "quota_exhausted",
    "resource_exhausted",
    "model_capacity_exhausted",
    "quotaresetdelay",
    "quotaresettimestamp",
)
# Claude names the window that ran out: "You've hit your 5-hour limit".
_HIT_LIMIT = re.compile(r"you've hit your [\w -]*limit")
# "Resets in" only counts when paired with a quota cue on the same line, so
# unrelated output mentioning a reset window cannot quarantine a driver.
_QUOTA_RESET_CUES = ("quota", "rate limit", "usage limit")

# ``try again at Sep 7th, 2026 7:56 PM.`` — Codex's absolute form.
_RESET_AT = re.compile(r"try again at\s+([^.\n]+)", re.IGNORECASE)
# ``Try again in 4 hours 30 minutes.`` or ``Resets in 45 minutes.`` — the
# relative form used for the rolling plan windows.
_RESET_IN = re.compile(
    r"(?:try again|resets) in\s+(?:(\d+)\s*hours?)?\s*(?:(\d+)\s*minutes?)?",
    re.IGNORECASE,
)
# ``Resets in 108h18m46s`` and ``quotaResetDelay=180s`` — Antigravity's
# compact duration.
_RESET_DURATION = re.compile(
    r"(?:resets in|quotaresetdelay\W*)\s*(?:(\d+)h)?(?:(\d+)m(?!in))?(?:(\d+(?:\.\d+)?)s)?",
    re.IGNORECASE,
)
_RESET_TIMESTAMP = re.compile(
    r"quotaresettimestamp\W*(\d{4}-\d{2}-\d{2}T[\d:.]+(?:Z|[+-]\d{2}:?\d{2}))",
    re.IGNORECASE,
)
# ``resets 4:30pm (UTC)`` or ``resets Sep 9, 10am (Europe/London)`` — Claude's
# clock form, in the zone it names.
_RESET_CLOCK = re.compile(
    r"resets\s+(?:([a-z]{3})\s+(\d{1,2}),?\s+)?(\d{1,2})(?::(\d{2}))?\s*([ap]m)"
    r"(?:\s*\(([^)]+)\))?",
    re.IGNORECASE,
)
# Codex renders "You\u2019ve" with a typographic apostrophe; the markers are
# written with the plain one, so one is folded onto the other before matching.
_CURLY_APOSTROPHE = "\u2019"
_ORDINAL = re.compile(r"(\d+)(?:st|nd|rd|th)\b", re.IGNORECASE)
_ABSOLUTE_FORMATS = ("%b %d, %Y %I:%M %p", "%B %d, %Y %I:%M %p", "%Y-%m-%d %H:%M")


@dataclass(frozen=True)
class QuotaBlock:
    """One driver's quota exhaustion: when it lifts, and how we know.

    Attributes:
        driver: Driver name as the CLI spells it (:code:`codex`, :code:`claude`, or :code:`antigravity`).
        reset_at: When the driver becomes usable again. Timezone-aware.
        reset_reported: True when :attr:`reset_at` came from the provider
            rather than from :data:`UNREPORTED_RESET_COOLDOWN`.
        reported: The provider's own line, kept whole so the operator reads
            the cause.
    """

    driver: str
    reset_at: datetime
    reset_reported: bool
    reported: str


def detect(driver: str, text: str, *, now: datetime | None = None) -> QuotaBlock | None:
    """Read a quota refusal out of captured driver output, or return :code:`None`.

    *text* should be the whole captured stream, not an excerpt: the quota
    line lands after whatever unrelated startup noise the driver logged first.
    """

    moment = now or datetime.now().astimezone()
    line = _quota_line(text)
    if line is None:
        return None
    reset_at = _reported_reset(line, now=moment)
    return QuotaBlock(
        driver=driver,
        reset_at=reset_at or moment + UNREPORTED_RESET_COOLDOWN,
        reset_reported=reset_at is not None,
        reported=line,
    )


def state_dir(*, git_common_dir: Path | None = None) -> Path:
    """Directory holding the per-driver marks.

    Git's common directory is the same path from every worktree of a clone,
    so a mark is machine-scoped rather than worktree-scoped. The directory is
    discovered from the current directory unless passed in. Outside a
    repository this falls back to a fixed temporary directory, so a mark is
    still shared by everything running on the machine.
    """

    override = os.environ.get(STATE_DIR_ENV)
    if override:
        return Path(override)
    resolved = git_common_dir if git_common_dir is not None else _git_common_dir(Path.cwd())
    if resolved is None:
        return Path(tempfile.gettempdir()) / "review-workflow-driver-quota"
    return resolved / "review-driver-quota"


def _git_common_dir(repo_root: Path) -> Path | None:
    try:
        completed = subprocess.run(
            [
                "git",
                "-C",
                str(repo_root),
                "rev-parse",
                "--path-format=absolute",
                "--git-common-dir",
            ],
            capture_output=True,
            text=True,
            check=False,
            env=clean_git_env(),
        )
    except OSError:
        return None
    found = completed.stdout.strip()
    return Path(found) if completed.returncode == 0 and found else None


def state_path(driver: str, *, state_dir: Path) -> Path:
    """Path of one driver's mark inside *state_dir*."""

    return state_dir / f"{driver}.json"


class QuotaMark(BaseModel):
    """A driver's state file: its :class:`QuotaBlock` and when it was detected."""

    driver: str
    reset_at: str
    reset_reported: bool
    reported: str
    detected_at: str


def record(block: QuotaBlock, *, state_dir: Path) -> Path | None:
    """Write *block* as the driver's current mark, replacing any earlier one.

    Returns the path written, or :code:`None` when the state could not be stored.
    A mark is a favour to the NEXT run, never a precondition for this one:
    the failure it describes still has to be reported, so an unwritable state
    directory is given up on rather than raised through the caller.

    Every reviewer in a parallel fan-out hits the same wall at the same time,
    so the write is atomic: a half-written mark would be read as corrupt and
    thrown away, which is exactly the run we are trying to spare.
    """

    path = state_path(block.driver, state_dir=state_dir)
    mark = QuotaMark(
        driver=block.driver,
        reset_at=block.reset_at.isoformat(),
        reset_reported=block.reset_reported,
        reported=block.reported,
        detected_at=datetime.now().astimezone().isoformat(),
    )
    payload = mark.model_dump_json(indent=2)
    scratch = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        scratch.write_text(payload)
        os.replace(scratch, path)
    except OSError:
        with suppress(OSError):
            scratch.unlink(missing_ok=True)
        return None
    return path


def active_block(
    driver: str,
    *,
    state_dir: Path,
    now: datetime | None = None,
) -> QuotaBlock | None:
    """The driver's mark while it still holds, else :code:`None`.

    An expired or unreadable mark is deleted on the way out: this state is a
    convenience, and it must never be the reason a review cannot run.
    """

    path = state_path(driver, state_dir=state_dir)
    try:
        # A ValidationError is a ValueError, so a malformed mark is discarded too.
        data = QuotaMark.model_validate_json(path.read_text())
        reset_at = datetime.fromisoformat(data.reset_at)
    except (OSError, ValueError):
        _discard(path)
        return None
    if reset_at <= (now or datetime.now().astimezone()):
        _discard(path)
        return None
    return QuotaBlock(
        driver=driver,
        reset_at=reset_at,
        reset_reported=data.reset_reported,
        reported=data.reported,
    )


def describe(block: QuotaBlock) -> str:
    """The operator-facing account of a blocked driver: who, until when, and how we know.

    Deliberately says nothing about what to do next. The answer is to review
    the packet in the session that is already running, and only the caller
    holding that packet can spell it out — see
    :func:`~review_workflow.cli._hand_off_to_in_session_review`. It also never
    points at the other shell-out driver: routing around a bill by billing per
    call is not a fallback.
    """

    when = block.reset_at.strftime("%Y-%m-%d %H:%M %Z").strip()
    reported = (
        f"until {when}, the reset it reported"
        if block.reset_reported
        else f"until {when}; it reported no reset time, so this is a bounded retry window"
    )
    return "\n".join(
        [
            f"Review driver `{block.driver}` is out of quota and out of commission {reported}.",
            f"Provider reported: {block.reported}",
        ]
    )


def _discard(path: Path) -> None:
    """Drop a mark that no longer holds, best effort.

    The removal is tidying, not the answer: the caller has already decided
    the mark does not apply, so a read-only state directory or a sibling
    worktree that got there first must not raise into a review.
    """

    with suppress(OSError):
        path.unlink(missing_ok=True)


def _quota_line(text: str) -> str | None:
    for raw in text.splitlines():
        line = " ".join(raw.split())
        haystack = line.replace(_CURLY_APOSTROPHE, "'").lower()
        if any(marker in haystack for marker in _QUOTA_MARKERS) or _HIT_LIMIT.search(haystack):
            return line
        if "resets in" in haystack and any(cue in haystack for cue in _QUOTA_RESET_CUES):
            return line
    return None


def _reported_reset(line: str, *, now: datetime) -> datetime | None:
    duration = _RESET_DURATION.search(line)
    if duration and any(duration.groups()):
        hours, minutes, seconds = (float(part or 0) for part in duration.groups())
        return now + timedelta(hours=hours, minutes=minutes, seconds=seconds)
    timestamp = _RESET_TIMESTAMP.search(line)
    clock = _RESET_CLOCK.search(line)
    try:
        if timestamp:
            return datetime.fromisoformat(timestamp.group(1))
        if clock:
            return _next_clock_time(clock, now=now)
    except ValueError:
        # A month or day no calendar has: the reset is unreadable, not absent.
        return None
    relative = _RESET_IN.search(line)
    if relative and (relative.group(1) or relative.group(2)):
        return now + timedelta(
            hours=int(relative.group(1) or 0),
            minutes=int(relative.group(2) or 0),
        )
    absolute = _RESET_AT.search(line)
    if absolute is None:
        return None
    stamp = _ORDINAL.sub(r"\1", absolute.group(1).strip())
    for fmt in _ABSOLUTE_FORMATS:
        try:
            # Providers report in the machine's own local time, so a naive
            # parse localised here is the value the operator was shown.
            return datetime.strptime(stamp, fmt).astimezone()
        except ValueError:
            continue
    return None


def _next_clock_time(clock: re.Match[str], *, now: datetime) -> datetime:
    """The first moment after *now* at the reset clock time *clock* names."""

    month, day, hour, minute, meridiem, zone_name = clock.groups()
    zone = now.astimezone().tzinfo
    if zone_name:
        with suppress(ZoneInfoNotFoundError, ValueError):
            zone = ZoneInfo(zone_name)
    local_now = now.astimezone(zone)
    hour_24 = int(hour) % 12 + (12 if meridiem.lower() == "pm" else 0)
    if month:
        moment = datetime(
            local_now.year,
            datetime.strptime(month.title(), "%b").month,
            int(day),
            hour_24,
            int(minute or 0),
            tzinfo=zone,
        )
        return moment if moment > now else moment.replace(year=moment.year + 1)
    moment = local_now.replace(hour=hour_24, minute=int(minute or 0), second=0, microsecond=0)
    return moment if moment > now else moment + timedelta(days=1)
