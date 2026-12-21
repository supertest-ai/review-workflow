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

STATE_DIR_ENV = "REVIEW_DRIVER_QUOTA_DIR"

UNREPORTED_RESET_COOLDOWN = timedelta(hours=1)
# Constraint: reviewers write "usage limit" in prose about quota code, so each marker is a provider's whole phrase.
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
_CLAUDE_HIT_LIMIT = re.compile(r"you've hit your [\w -]*limit")
_QUOTA_RESET_CUES = ("quota", "rate limit", "usage limit")

_CODEX_RESET_AT = re.compile(r"try again at\s+([^.\n]+)", re.IGNORECASE)
_RESET_IN = re.compile(
    r"(?:try again|resets) in\s+(?:(\d+)\s*hours?)?\s*(?:(\d+)\s*minutes?)?",
    re.IGNORECASE,
)
_ANTIGRAVITY_RESET_DURATION = re.compile(
    r"(?:resets in|quotaresetdelay\W*)\s*(?:(\d+)h)?(?:(\d+)m(?!in))?(?:(\d+(?:\.\d+)?)s)?",
    re.IGNORECASE,
)
_RESET_TIMESTAMP = re.compile(
    r"quotaresettimestamp\W*(\d{4}-\d{2}-\d{2}T[\d:.]+(?:Z|[+-]\d{2}:?\d{2}))",
    re.IGNORECASE,
)
_CLAUDE_RESET_CLOCK = re.compile(
    r"resets\s+(?:([a-z]{3})\s+(\d{1,2}),?\s+)?(\d{1,2})(?::(\d{2}))?\s*([ap]m)"
    r"(?:\s*\(([^)]+)\))?",
    re.IGNORECASE,
)
# Constraint: Codex writes its quota messages with a typographic apostrophe, and the markers use the plain one.
_CURLY_APOSTROPHE = "\u2019"
_ORDINAL = re.compile(r"(\d+)(?:st|nd|rd|th)\b", re.IGNORECASE)
_ABSOLUTE_FORMATS = ("%b %d, %Y %I:%M %p", "%B %d, %Y %I:%M %p", "%Y-%m-%d %H:%M")


@dataclass(frozen=True)
class QuotaBlock:
    """One driver's quota exhaustion: when it lifts, and how we know.

    Attrs:
        driver: the driver name as the CLI spells it.
        reset_at: when the driver becomes usable again, timezone-aware.
        reset_reported: whether the provider reported reset_at, rather than
            UNREPORTED_RESET_COOLDOWN setting it.
        reported: the provider's own line, kept whole so the operator reads
            the cause.
    """

    driver: str
    reset_at: datetime
    reset_reported: bool
    reported: str


def detect(driver: str, text: str, *, now: datetime | None = None) -> QuotaBlock | None:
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
    return state_dir / f"{driver}.json"


class QuotaMark(BaseModel):
    driver: str
    reset_at: str
    reset_reported: bool
    reported: str
    detected_at: str


def record(block: QuotaBlock, *, state_dir: Path) -> Path | None:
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
    path = state_path(driver, state_dir=state_dir)
    try:
        mark = QuotaMark.model_validate_json(path.read_text())
        reset_at = datetime.fromisoformat(mark.reset_at)
    except (OSError, ValueError):
        _discard(path)
        return None
    if reset_at <= (now or datetime.now().astimezone()):
        _discard(path)
        return None
    return QuotaBlock(
        driver=driver,
        reset_at=reset_at,
        reset_reported=mark.reset_reported,
        reported=mark.reported,
    )


def describe(block: QuotaBlock) -> str:
    when = block.reset_at.strftime("%Y-%m-%d %H:%M %Z").strip()
    reset_note = (
        f"until {when}, the reset it reported"
        if block.reset_reported
        else f"until {when}; it reported no reset time, so this is a bounded retry window"
    )
    return "\n".join(
        [
            f"Review driver `{block.driver}` is out of quota and out of commission {reset_note}.",
            f"Provider reported: {block.reported}",
        ]
    )


def _discard(path: Path) -> None:
    with suppress(OSError):
        path.unlink(missing_ok=True)


def _quota_line(text: str) -> str | None:
    for raw in text.splitlines():
        line = " ".join(raw.split())
        haystack = line.replace(_CURLY_APOSTROPHE, "'").lower()
        if any(marker in haystack for marker in _QUOTA_MARKERS) or _CLAUDE_HIT_LIMIT.search(
            haystack
        ):
            return line
        if "resets in" in haystack and any(cue in haystack for cue in _QUOTA_RESET_CUES):
            return line
    return None


def _reported_reset(line: str, *, now: datetime) -> datetime | None:
    duration = _ANTIGRAVITY_RESET_DURATION.search(line)
    if duration and any(duration.groups()):
        hours, minutes, seconds = (float(part or 0) for part in duration.groups())
        return now + timedelta(hours=hours, minutes=minutes, seconds=seconds)
    timestamp = _RESET_TIMESTAMP.search(line)
    clock = _CLAUDE_RESET_CLOCK.search(line)
    try:
        if timestamp:
            return datetime.fromisoformat(timestamp.group(1))
        if clock:
            return _next_clock_time(clock, now=now)
    except ValueError:
        return None
    relative = _RESET_IN.search(line)
    if relative and (relative.group(1) or relative.group(2)):
        return now + timedelta(
            hours=int(relative.group(1) or 0),
            minutes=int(relative.group(2) or 0),
        )
    absolute = _CODEX_RESET_AT.search(line)
    if absolute is None:
        return None
    stamp = _ORDINAL.sub(r"\1", absolute.group(1).strip())
    for fmt in _ABSOLUTE_FORMATS:
        try:
            # Constraint: providers print an absolute reset time in the machine's local time zone.
            return datetime.strptime(stamp, fmt).astimezone()
        except ValueError:
            continue
    return None


def _next_clock_time(clock: re.Match[str], *, now: datetime) -> datetime:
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
