from __future__ import annotations

import pytest
from conftest import finding, specialist_answer
from review_workflow import clarity, extract_result


def test_each_changed_file_is_reviewed_on_the_new_side_lines_it_adds() -> None:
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
    )

    assert clarity.targets(diff) == [
        clarity.Target(path="docs/money.rst", lines=[1, 2]),
        clarity.Target(path="money.py", lines=[2, 3, 12]),
    ]


def test_data_files_that_hold_no_prose_are_not_reviewed() -> None:
    diff = "".join(
        f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-old\n+new\n"
        for path in ("fixtures/answer.json", "uv.lock", "pnpm-lock.yaml", "README.md")
    )

    assert [target.path for target in clarity.targets(diff)] == ["README.md"]


def test_batches_pack_files_by_added_line_budget_without_splitting() -> None:
    budget = clarity.CLARITY_BATCH_ADDED_LINE_BUDGET
    half = budget // 2
    exact_fit = [
        clarity.Target(path="a.py", lines=list(range(1, half + 1))),
        clarity.Target(path="b.py", lines=list(range(1, budget - half + 1))),
        clarity.Target(path="c.py", lines=[1]),
        clarity.Target(path="d.py", lines=list(range(1, budget + 6))),
        clarity.Target(path="e.py", lines=[1, 2]),
    ]

    assert clarity.batches([]) == []
    assert [[target.path for target in batch] for batch in clarity.batches(exact_fit)] == [
        ["a.py", "b.py"],
        ["c.py"],
        ["d.py"],
        ["e.py"],
    ]


@pytest.mark.parametrize(("rule", "blocks"), [(None, False), ("A wh-clause", True)])
def test_a_clarity_finding_blocks_only_when_it_names_a_shape(
    rule: str | None, blocks: bool
) -> None:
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
