"""The lines each file in a diff adds, for the clarity reviewer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

CLARITY_BATCH_ADDED_LINE_BUDGET = 200
"""Maximum added lines packed into one clarity prompt before starting another."""

_HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
# Data formats that hold no comments or prose for a reader to misread.
_DATA_SUFFIXES = frozenset({".json", ".jsonl", ".lock", ".csv", ".svg"})
_LOCKFILES = frozenset({"pnpm-lock.yaml", "package-lock.json"})


@dataclass(frozen=True)
class Target:
    """One changed file and the lines it adds."""

    path: str
    lines: list[int]


def targets(diff: str) -> list[Target]:
    """Each file the diff adds lines to, except data files that hold no prose."""
    return [
        Target(path=path, lines=sorted(lines))
        for path, lines in sorted(added_lines(diff).items())
        if PurePosixPath(path).suffix not in _DATA_SUFFIXES
        and PurePosixPath(path).name not in _LOCKFILES
    ]


def batches(targets: Sequence[Target]) -> list[list[Target]]:
    """Pack changed files into clarity prompts within the added-line budget."""
    packed: list[list[Target]] = []
    current: list[Target] = []
    current_lines = 0
    for target in targets:
        target_lines = len(target.lines)
        if current and current_lines + target_lines > CLARITY_BATCH_ADDED_LINE_BUDGET:
            packed.append(current)
            current = []
            current_lines = 0
        current.append(target)
        current_lines += target_lines
    if current:
        packed.append(current)
    return packed


def added_lines(diff: str) -> dict[str, set[int]]:
    """The new-side line numbers each file in a unified diff adds."""
    return {
        change.path: {line for line, _ in change.added}
        for change in changed_lines(diff)
        if change.added
    }


@dataclass(frozen=True)
class FileChange:
    """One file a unified diff changes: the text of its removed lines, and its added lines by new line number."""

    path: str
    removed: list[str]
    added: list[tuple[int, str]]


def changed_lines(diff: str) -> list[FileChange]:
    """Each file a unified diff changes that still exists afterwards."""
    changes: list[FileChange] = []
    line = old_left = new_left = 0
    for text in diff.splitlines():
        if old_left > 0 or new_left > 0:
            if text.startswith("+"):
                if changes:
                    changes[-1].added.append((line, text[1:]))
                line += 1
                new_left -= 1
            elif text.startswith("-"):
                if changes:
                    changes[-1].removed.append(text[1:])
                old_left -= 1
            elif not text.startswith("\\"):
                line += 1
                old_left -= 1
                new_left -= 1
            continue
        if text.startswith("+++ "):
            # A deleted file's new side is /dev/null, and it keeps an empty path.
            path = text[6:] if text.startswith("+++ b/") else ""
            changes.append(FileChange(path=path, removed=[], added=[]))
        elif match := _HUNK.match(text):
            old_left = int(match[1] or 1)
            line = int(match[2])
            new_left = int(match[3] or 1)
    return [change for change in changes if change.path]
