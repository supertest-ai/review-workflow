from __future__ import annotations

import fnmatch
import re
import subprocess
from collections import Counter
from typing import TYPE_CHECKING

from review_workflow import clarity, extract_result
from review_workflow.git_environment import clean_git_env
from review_workflow.routing import load_repo_config_at

if TYPE_CHECKING:
    from collections.abc import Sequence

    from review_workflow.routing import DiffRuleConfig

SPECIALIST = "diff-rule"


def between(base: str, reviewed: str) -> list[extract_result.NormalizedFinding]:
    rules = load_repo_config_at(base).diff_rules
    if not rules:
        return []
    diff = subprocess.run(
        ["git", "diff", "--no-ext-diff", "--no-color", base, reviewed],
        check=True,
        capture_output=True,
        text=True,
        env=clean_git_env(),
    ).stdout
    return findings(diff, rules)


def findings(diff: str, rules: Sequence[DiffRuleConfig]) -> list[extract_result.NormalizedFinding]:
    reported: list[extract_result.ReportedFinding] = []
    for change in clarity.changed_lines(diff):
        for rule in rules:
            if not any(fnmatch.fnmatchcase(change.path, glob) for glob in rule.paths):
                continue
            line = _first_flagged_line(change, rule)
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


def _first_flagged_line(change: clarity.FileChange, rule: DiffRuleConfig) -> int | None:
    pattern = re.compile(rule.pattern)
    removed = [
        (pattern.sub("", text), found[0])
        for text in change.removed
        for found in pattern.finditer(text)
    ]
    added = [
        (line, pattern.sub("", text), found[0])
        for line, text in change.added
        for found in pattern.finditer(text)
    ]
    introduced = _introduced_matches(
        Counter(matched for _, matched in removed),
        Counter(matched for *_, matched in added),
        changed_only=rule.changed_only,
    )
    rematched = _rematched_lines(
        Counter(removed), Counter((unmatched, matched) for _, unmatched, matched in added)
    )
    return next(
        (
            line
            for line, unmatched, matched in added
            if matched in introduced or (unmatched, matched) in rematched
        ),
        None,
    )


def _introduced_matches(
    removed: Counter[str], added: Counter[str], *, changed_only: bool
) -> Counter[str]:
    if changed_only and not (removed - added):
        return Counter()
    return added - removed


def _rematched_lines(
    removed: Counter[tuple[str, str]], added: Counter[tuple[str, str]]
) -> set[tuple[str, str]]:
    gone_lines = {unmatched for unmatched, _ in removed - added}
    return {
        (unmatched, matched) for unmatched, matched in added - removed if unmatched in gone_lines
    }
