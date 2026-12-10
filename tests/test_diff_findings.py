from __future__ import annotations

import pytest
from review_workflow import diff_findings
from review_workflow.routing import DiffRuleConfig

RULE = DiffRuleConfig(paths=("*/moon.yml",), pattern=r"--cpus\s+\S+", title="W", issue="I")
CHANGED_ONLY_RULE = DiffRuleConfig(
    paths=("*/moon.yml",),
    pattern=r"nicely .*? --(?=\s|$)",
    changed_only=True,
    title="W",
    issue="I",
)


def _diff(path: str, removed: list[str], added: list[str]) -> str:
    hunk = f"@@ -1,{len(removed)} +1,{len(added)} @@\n"
    return f"+++ b/{path}\n{hunk}" + "".join(
        [*(f"-{line}\n" for line in removed), *(f"+{line}\n" for line in added)]
    )


@pytest.mark.parametrize(
    ("rule", "removed", "added", "flagged_line"),
    [
        pytest.param(
            RULE, ["a: nicely --cpus 2 -- x"], ["a: nicely --cpus 4 -- x"], 1, id="changed"
        ),
        pytest.param(RULE, [], ["# why", "a: nicely --cpus 1..32 -- x"], 2, id="override-added"),
        pytest.param(
            RULE,
            ["a: nicely --cpus 2 -- x", "b: nicely --cpus 4 -- y"],
            ["a: nicely --cpus 4 -- x", "b: nicely --cpus 2 -- y"],
            1,
            id="swapped-between-tasks",
        ),
        pytest.param(
            RULE, ["a: nicely --cpus 2 -- x"], ["a: nicely --cpus 2 -- x -v"], None, id="kept"
        ),
        pytest.param(
            RULE,
            ["a: nicely --cpus 2 -- x", "b: nicely --cpus 4 -- y"],
            ["b: nicely --cpus 4 -- y", "a: nicely --cpus 2 -- x"],
            None,
            id="moved",
        ),
        pytest.param(RULE, ["a: nicely --cpus 2 -- x"], [], None, id="deleted"),
        pytest.param(
            RULE,
            ["a: nicely --cpus 2 -- x", "b: nicely --cpus 1 -- x", "a: nicely --cpus 4 -- x"],
            [
                "b: y",
                "a: nicely --cpus 4 -- x",
                "b: nicely --cpus 1 -- x",
                "b: nicely --cpus 2 -- x",
            ],
            None,
            id="moved-with-kept-sibling",
        ),
        pytest.param(
            RULE,
            ["a: nicely --cpus 2 -- x", "b: nicely --cpus 1 -- x", "a: nicely --cpus 4 -- x"],
            ["b: y", "a: nicely --cpus 4 -- x", "a: nicely --cpus 1 -- x"],
            3,
            id="rematched-after-kept-sibling",
        ),
        pytest.param(
            CHANGED_ONLY_RULE,
            ["a: x"],
            ["a: nicely --cpus 2 -- x"],
            None,
            id="changed-only-first-wrap",
        ),
        pytest.param(
            CHANGED_ONLY_RULE,
            ["a: nicely --cpus 4 -- x"],
            ["a: nicely --cpus 8 -- x --workers={cpus}"],
            1,
            id="changed-only-width-changed",
        ),
        pytest.param(
            CHANGED_ONLY_RULE,
            ["a: nicely --cpus 4 -- x", "b: nicely --cpus 4 --mem 2G -- y"],
            ["a: nicely --cpus 4 --mem 2G -- x", "b: nicely --cpus 4 -- y"],
            1,
            id="changed-only-flag-swapped",
        ),
        pytest.param(
            CHANGED_ONLY_RULE,
            ["a: nicely --cpus 4 -- x"],
            ["a: nicely --cpus 4 -- x", "a: nicely --cpus 4 -- x"],
            None,
            id="changed-only-duplicate-added",
        ),
    ],
)
def test_a_width_change_raises_one_advisory_finding(
    rule: DiffRuleConfig, removed: list[str], added: list[str], flagged_line: int | None
) -> None:
    found = diff_findings.findings(_diff("svc/moon.yml", removed, added), [rule])

    assert [(f.file, f.line, f.blocking) for f in found] == (
        [] if flagged_line is None else [("svc/moon.yml", flagged_line, False)]
    )


def test_a_width_change_outside_the_rule_paths_raises_nothing() -> None:
    diff = _diff("svc/tasks.yml", ["a: --cpus 2"], ["a: --cpus 4"])

    assert diff_findings.findings(diff, [RULE]) == []
