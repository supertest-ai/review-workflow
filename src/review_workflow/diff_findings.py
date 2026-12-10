"""Findings that a repository's diff rules raise from a diff, with no reviewer involved."""

from __future__ import annotations

import fnmatch
import re
import subprocess
from collections import Counter
from typing import TYPE_CHECKING

from review_workflow import clarity, extract_result
from review_workflow.git_environment import clean_git_env
from review_workflow.routing import parse_repo_config

if TYPE_CHECKING:
    from collections.abc import Sequence

    from review_workflow.routing import DiffRuleConfig

SPECIALIST = "diff-rule"


def between(base: str, reviewed: str) -> list[extract_result.NormalizedFinding]:
    """The findings the diff rules raise on the change from *base* to *reviewed*.

    The rules are read at *base*, so a branch cannot relax the rules it is judged by.
    """

    def git(*args: str, check: bool = True) -> str:
        return subprocess.run(
            ["git", *args], check=check, capture_output=True, text=True, env=clean_git_env()
        ).stdout

    try:
        listed = git("ls-tree", "--full-tree", "--name-only", base, "--", ".review-workflow.toml")
    except subprocess.CalledProcessError as error:
        raise ValueError(
            f"Cannot read the diff rules at branch base {base}: {error.stderr.strip()} "
            "Fetch the base branch and run the review again."
        ) from error
    # A repository without the file has no diff rules.
    if not listed:
        return []
    rules = parse_repo_config(git("show", f"{base}:.review-workflow.toml")).diff_rules
    if not rules:
        return []
    return findings(git("diff", "--no-ext-diff", "--no-color", base, reviewed), rules)


def findings(diff: str, rules: Sequence[DiffRuleConfig]) -> list[extract_result.NormalizedFinding]:
    """One low-severity finding per changed file that triggers a diff rule."""
    reported: list[extract_result.ReportedFinding] = []
    for change in clarity.changed_lines(diff):
        for rule in rules:
            if not any(fnmatch.fnmatchcase(change.path, glob) for glob in rule.paths):
                continue
            pattern = re.compile(rule.pattern)
            # A match keyed by the rest of its line, so two lines swapping
            # values do not cancel out.
            old = [
                (pattern.sub("", text), m[0])
                for text in change.removed
                for m in pattern.finditer(text)
            ]
            new = [
                (line, pattern.sub("", text), m[0])
                for line, text in change.added
                for m in pattern.finditer(text)
            ]
            old_matches = Counter(match for _, match in old)
            new_matches = Counter(match for *_, match in new)
            introduced = (
                Counter[str]()
                if rule.changed_only and not (old_matches - new_matches)
                else new_matches - old_matches
            )
            # Removed lines that come back with a different match.
            old_pairs = Counter(old)
            new_pairs = Counter((rest, match) for _, rest, match in new)
            added_pairs = new_pairs - old_pairs
            rematched_lines = {rest for rest, _ in added_pairs} & {
                rest for rest, _ in old_pairs - new_pairs
            }
            line = next(
                (
                    line
                    for line, rest, match in new
                    if match in introduced
                    or (rest in rematched_lines and (rest, match) in added_pairs)
                ),
                None,
            )
            if line is None:
                continue
            reported.append(
                extract_result.ReportedFinding(
                    file=change.path,
                    line=line,
                    severity="low",
                    tier=None,
                    rule=None,
                    title=rule.title,
                    issue=rule.issue,
                )
            )
    return extract_result.findings_from_answer(
        extract_result.SpecialistAnswer(cannot_review=None, findings=reported), SPECIALIST
    )
