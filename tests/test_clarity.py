from __future__ import annotations

import pytest
from conftest import finding, specialist_answer
from review_workflow import clarity, extract_result


def test_each_changed_file_is_reviewed_on_the_lines_it_adds_and_below_its_deletions() -> None:
    diff = (
        "--- a/money.py\n+++ b/money.py\n@@ -1,4 +1,5 @@\n"
        " def total(items):\n"
        "-    return sum(items)\n"
        "+    # Sums in cents.\n"
        "+    return sum(items) * 2\n"
        " \n"
        " \n"
        "@@ -10,2 +11,3 @@\n"
        " def scaled(items):\n"
        "+    factor = 2\n"
        "     return items\n"
        "\\ No newline at end of file\n"
        "--- /dev/null\n+++ b/docs/money.rst\n@@ -0,0 +1,2 @@\n"
        "+Money\n"
        "+=====\n"
        "--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n"
        "-gone = True\n"
        "--- a/rates.py\n+++ b/rates.py\n@@ -3,3 +3,2 @@\n"
        " x = 1\n"
        "-# Rates are in basis points.\n"
        " y = 2\n"
    )

    assert clarity.targets(diff) == [
        clarity.Target(path="docs/money.rst", added_lines=[1, 2], deleted_above=[]),
        clarity.Target(path="money.py", added_lines=[2, 3, 12], deleted_above=[]),
        clarity.Target(path="rates.py", added_lines=[], deleted_above=[4]),
    ]


def test_data_files_that_hold_no_prose_are_not_reviewed() -> None:
    diff = "".join(
        f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-old\n+new\n"
        for path in ("fixtures/answer.json", "uv.lock", "pnpm-lock.yaml", "README.md")
    )

    assert [target.path for target in clarity.targets(diff)] == ["README.md"]


def _first_lines(count: int) -> list[int]:
    return list(range(1, count + 1))


def test_batches_pack_files_by_changed_line_budget_without_splitting() -> None:
    budget = clarity.CLARITY_BATCH_CHANGED_LINE_BUDGET
    first_share = budget // 2
    second_share = budget - first_share
    exact_fit = [
        clarity.Target(path="a.py", added_lines=_first_lines(first_share), deleted_above=[]),
        clarity.Target(
            path="b.py",
            added_lines=_first_lines(second_share - 2),
            deleted_above=[second_share - 1, second_share],
        ),
        clarity.Target(path="c.py", added_lines=[1], deleted_above=[]),
        clarity.Target(path="d.py", added_lines=_first_lines(budget + 5), deleted_above=[]),
        clarity.Target(path="e.py", added_lines=[1, 2], deleted_above=[]),
    ]

    assert clarity.batches([]) == []
    assert [[target.path for target in batch] for batch in clarity.batches(exact_fit)] == [
        ["a.py", "b.py"],
        ["c.py"],
        ["d.py"],
        ["e.py"],
    ]


@pytest.mark.parametrize(("rule", "blocks"), [(None, False), ("A wh-clause", True)])
def test_a_clarity_finding_blocks_only_when_it_sets_rule(rule: str | None, blocks: bool) -> None:
    batched = extract_result.SpecialistAnswer.model_validate_json(
        specialist_answer(
            finding("alpha.py", 3, "low", "Coined term.", rule=rule),
            finding("money.py", 7, "high", "`reverse`: reverse what?", rule=rule),
        )
    )
    shifted = extract_result.SpecialistAnswer.model_validate_json(
        specialist_answer(finding("money.py", 7, "high", "`reverse`: reverse what?", rule=rule))
    )

    _, from_batch_one = extract_result.findings_from_answer(batched, "clarity--1")
    [from_batch_two] = extract_result.findings_from_answer(shifted, "clarity--2")

    assert from_batch_one.blocking is blocks
    assert from_batch_one.specialist == "clarity"
    assert from_batch_one.id == from_batch_two.id == "clarity:money.py:7:1"
    assert from_batch_two.specialist == "clarity"
