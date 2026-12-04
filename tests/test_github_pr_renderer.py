from __future__ import annotations

from functools import partial

import pytest
from conftest import recorded_finding
from review_workflow import classify, report
from review_workflow.renderers import github_pr

CONTEXT = github_pr.RenderContext(
    repo="supertest-ai/supertest",
    pr_number=1545,
    head_sha="head123",
    mode="first",
    review_intent="implementation-discovery",
    review_driver=None,
    review_origin=None,
    specialists=["tests"],
)


@pytest.fixture(scope="module")
def render_summary():
    return partial(
        github_pr.build_summary,
        context=CONTEXT,
        results={},
        findings=(),
        missing=[],
        unparseable=[],
        posted=0,
        skipped=0,
        unposted=[],
        failed=[],
    )


@pytest.fixture(scope="module")
def finding():
    return report.Finding.from_json(
        recorded_finding(
            "tests",
            "scripts/example.py",
            12,
            severity="low",
            title="Handle absent users",
            issue="An absent user raises.",
        )
    )


def test_summary_carries_the_supplied_risk_assessment(render_summary) -> None:
    profile = github_pr.parse_risk_profile(
        """<!-- risk-profile:v1 -->
## Risk profile
- Risk tier: medium
- Worst credible failure: a material review defect is accepted
- Blast radius: agent-managed pull requests
- Detection: required CI or production monitoring
- Recovery: revert the policy and affected change
- Verification budget: focused tests and one correction round
- Scope-growth trigger: verdict schema or infrastructure changes

## Test plan
- [ ] CI passes
"""
    )
    summary = render_summary(context=CONTEXT.__replace__(risk_profile=profile))

    for supplied in (
        "medium",
        "a material review defect is accepted",
        "required CI or production monitoring",
        "revert the policy and affected change",
        "focused tests and one correction round",
        "verdict schema or infrastructure changes",
    ):
        assert supplied in summary


def test_parse_risk_profile_ignores_missing_or_incomplete_profiles() -> None:
    assert github_pr.parse_risk_profile("## Summary\nNo risk block") == {}
    assert (
        github_pr.parse_risk_profile(
            "<!-- risk-profile:v1 -->\n## Risk profile\n- Risk tier: low\n"
        )
        == {}
    )


@pytest.mark.parametrize("blocking", [False, True])
def test_summary_verdict_is_consumable_and_preserves_the_finding(render_summary, blocking) -> None:
    finding = report.Finding.from_json(
        recorded_finding(
            "tests",
            "scripts/example.py",
            12,
            severity="medium" if blocking else "low",
            title="Handle absent users",
            issue="An absent user raises.",
        )
    )
    summary = render_summary(findings=(finding,))

    assert classify._latest_review_verdict(({"body": summary},)) == (
        "changes-requested" if blocking else "approve"
    )
    assert "scripts/example.py:12" in summary
    assert "Handle absent users" in summary


@pytest.mark.parametrize("problem", ["missing", "unparseable"])
def test_incomplete_reviewer_evidence_cannot_render_an_approval(render_summary, problem) -> None:
    summary = render_summary(**{problem: ["security"]})

    assert classify._latest_review_verdict(({"body": summary},)) == "changes-requested"
    assert "security" in summary


@pytest.mark.parametrize("problem", ["unposted", "failed"])
def test_inline_publication_problems_preserve_the_verdict_and_finding(
    render_summary, finding, problem
) -> None:
    details = (
        [report.UnpostedFinding(finding=finding, reason="Outside this patch.")]
        if problem == "unposted"
        else ["scripts/example.py:12: rejected by server"]
    )
    summary = render_summary(findings=(finding,), **{problem: details})

    assert classify._latest_review_verdict(({"body": summary},)) == "approve"
    assert "Handle absent users" in summary
    assert "scripts/example.py:12" in summary
    if problem == "failed":
        assert "rejected by server" in summary


def test_raw_reviewer_diagnostics_are_not_republished(render_summary) -> None:
    result = report.SpecialistResult(
        specialist="tests", status="no_issues", findings=(), result="Private reviewer diagnostics."
    )
    summary = render_summary(results={"tests": result})

    assert result.result not in summary
    assert classify._latest_review_verdict(({"body": summary},)) == "approve"


def test_summary_splits_the_supplied_assessment_into_bullets(render_summary) -> None:
    sentences = (
        "The PR introduces deploy-time failures.",
        "Two test gaps compound the risk.",
        "Only the docstring mismatch is advisory.",
    )
    summary = render_summary(synthesis={"overall_assessment": " ".join(sentences)})

    for sentence in sentences:
        assert f"- {sentence}" in summary.splitlines()


@pytest.fixture(scope="module")
def patch_positions():
    positions = {}
    for position in github_pr.parse_patch_positions(
        "scripts/example.py",
        """@@ -10,4 +10,4 @@
 context
-def old_name():
+def new_name():
-removed_call()
+added_call()
 final
@@ -30,1 +30,0 @@
-obsolete_call()""",
    ):
        key = (position.path, position.line)
        positions[key] = (*positions.get(key, ()), position)
    return positions


@pytest.mark.parametrize(
    ("line", "issue", "expected"),
    [
        (11, "The deleted old_name helper is stale.", (11, "LEFT", "def old_name():")),
        (11, "Neither changed line is identified.", (11, "RIGHT", "def new_name():")),
        (12, "Check added_call.", (12, "RIGHT", "added_call()")),
        (30, "Remove obsolete_call.", (30, "LEFT", "obsolete_call()")),
        (100, "Outside the patch.", None),
    ],
)
def test_finding_maps_to_the_correct_side_of_the_patch(
    patch_positions, line, issue, expected
) -> None:
    finding = report.Finding.from_json(
        recorded_finding("tests", "scripts/example.py", line, issue=issue)
    )
    position = github_pr.comment_position(finding, patch_positions)

    if expected is None:
        assert position is None
    else:
        assert position is not None
        assert position.path == "scripts/example.py"
        assert (position.line, position.side, position.text) == expected
