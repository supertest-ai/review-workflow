from __future__ import annotations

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


def test_a_clarity_finding_never_blocks_whatever_its_severity_or_rule() -> None:
    answer = extract_result.SpecialistAnswer.model_validate_json(
        specialist_answer(
            finding("money.py", 7, "high", "`reverse`: reverse what?", rule="Documentation rule")
        )
    )

    [reported] = extract_result.findings_from_answer(answer, "clarity--money-py")

    assert reported.blocking is False
