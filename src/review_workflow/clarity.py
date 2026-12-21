"""Where each file in a diff adds and deletes lines, for the clarity reviewer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

CLARITY_BATCH_CHANGED_LINE_BUDGET = 200
"""Maximum added lines and lines below deletions packed into one clarity prompt before starting another."""

_HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_DATA_SUFFIXES = frozenset({".json", ".jsonl", ".lock", ".csv", ".svg"})
_LOCKFILES = frozenset({"pnpm-lock.yaml", "package-lock.json"})


@dataclass(frozen=True)
class Target:
    """One changed file: the lines it adds, and the unchanged lines directly below text it deletes."""

    path: str
    added_lines: list[int]
    deleted_above: list[int]


def targets(diff: str) -> list[Target]:
    """Each file the diff changes, except data files that hold no prose."""
    found: list[Target] = []
    for change in sorted(changed_lines(diff), key=lambda change: change.path):
        path = PurePosixPath(change.path)
        if path.suffix in _DATA_SUFFIXES or path.name in _LOCKFILES:
            continue
        added = {line for line, _ in change.added}
        deleted_above = set(change.deleted_above) - added
        if added or deleted_above:
            found.append(Target(change.path, sorted(added), sorted(deleted_above)))
    return found


def batches(targets: Sequence[Target]) -> list[list[Target]]:
    """Pack changed files into clarity prompts within the changed-line budget."""
    packed: list[list[Target]] = []
    current: list[Target] = []
    current_lines = 0
    for target in targets:
        target_lines = len(target.added_lines) + len(target.deleted_above)
        if current and current_lines + target_lines > CLARITY_BATCH_CHANGED_LINE_BUDGET:
            packed.append(current)
            current = []
            current_lines = 0
        current.append(target)
        current_lines += target_lines
    if current:
        packed.append(current)
    return packed


@dataclass(frozen=True)
class FileChange:
    """One file a unified diff changes: its removed lines' text, its added lines by new line number, and the new line below each removed line."""

    path: str
    removed: list[str]
    added: list[tuple[int, str]]
    deleted_above: list[int]


def changed_lines(diff: str) -> list[FileChange]:
    """Each file a unified diff changes that still exists afterwards."""
    changes: list[FileChange] = []
    new_line = old_lines_left_in_hunk = new_lines_left_in_hunk = 0
    for text in diff.splitlines():
        if old_lines_left_in_hunk > 0 or new_lines_left_in_hunk > 0:
            if text.startswith("+"):
                if changes:
                    changes[-1].added.append((new_line, text[1:]))
                new_line += 1
                new_lines_left_in_hunk -= 1
            elif text.startswith("-"):
                if changes:
                    changes[-1].removed.append(text[1:])
                    changes[-1].deleted_above.append(new_line)
                old_lines_left_in_hunk -= 1
            elif not text.startswith("\\"):
                new_line += 1
                old_lines_left_in_hunk -= 1
                new_lines_left_in_hunk -= 1
            continue
        if text.startswith("+++ "):
            # Constraint: git writes a deleted file's new side as `+++ /dev/null`.
            path = text[6:] if text.startswith("+++ b/") else ""
            changes.append(FileChange(path=path, removed=[], added=[], deleted_above=[]))
        elif match := _HUNK.match(text):
            old_lines_left_in_hunk = int(match[1] or 1)
            new_line = int(match[2])
            new_lines_left_in_hunk = int(match[3] or 1)
    return [change for change in changes if change.path]
