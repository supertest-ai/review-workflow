from __future__ import annotations

import json
import subprocess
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


def test_summary_accounts_for_every_specialist_including_ones_without_findings(
    render_summary,
) -> None:
    refusal = "The diff was truncated."
    skip_reason = "no changed path matches its filters"
    context = CONTEXT.__replace__(
        specialists=["tests", "security", "design"],
        skipped_specialists={"system-map": skip_reason},
    )
    results = {
        "tests": report.SpecialistResult(specialist="tests", status="no_issues", findings=()),
        "security": report.SpecialistResult(
            specialist="security", status="cannot_review", findings=(), reason=refusal
        ),
    }

    lines = render_summary(context=context, results=results).splitlines()

    by_name = {
        name: [line for line in lines if f"`{name}`" in line]
        for name in ("tests", "security", "design", "system-map")
    }
    assert all(len(found) == 1 for found in by_name.values()), by_name
    assert refusal in by_name["security"][0]
    assert skip_reason in by_name["system-map"][0]
    passed_line = by_name["tests"][0].replace("tests", "")
    missing_line = by_name["design"][0].replace("design", "")
    assert passed_line != missing_line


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


_PATCH_FILES = [
    {
        "filename": "scripts/example.py",
        "patch": (
            "@@ -10,4 +10,5 @@\n context\n-def old_name():\n"
            "+def new_name():\n+    validate()\n final\n"
        ),
    },
    {"filename": "scripts/other.py", "patch": "@@ -1,2 +1,3 @@\n header\n+handle()\n footer\n"},
]


def _finding(
    path: str, line: int, *, specialist: str = "tests", title: str = "F"
) -> report.Finding:
    return report.Finding.from_json(
        recorded_finding(
            specialist, path, line, severity="medium", title=title, issue=f"Issue {line}."
        )
    )


def _publish_with_fake_gh(
    monkeypatch: pytest.MonkeyPatch,
    findings: tuple[report.Finding, ...],
    *,
    existing_comments: list[dict[str, object]] | None = None,
    fail_batch: bool = False,
    fail_comment_path: str | None = None,
) -> tuple[str, list[str], list[list[str]]]:
    reviews: list[str] = []
    singles: list[list[str]] = []

    def fake_run_gh(args: list[str], *, input_text: str | None = None, **_: object) -> str:
        if args[:3] == ["api", "--paginate", "--slurp"]:
            return json.dumps(
                [existing_comments or []] if "/comments" in args[3] else [_PATCH_FILES]
            )
        if args[:3] == ["api", "--method", "POST"] and args[3].endswith("/reviews"):
            reviews.append(input_text or "")
            if fail_batch:
                raise subprocess.CalledProcessError(1, args, stderr="HTTP 422: unresolvable line")
        if args[:3] == ["api", "--method", "POST"] and args[3].endswith("/comments"):
            singles.append(args)
            if fail_comment_path and f"path={fail_comment_path}" in args:
                raise subprocess.CalledProcessError(1, args, stderr="HTTP 422: line outside hunk")
        return ""

    monkeypatch.setattr(github_pr.contract, "run_gh", fake_run_gh)
    summary = github_pr.publish(
        repository="supertest-ai/supertest",
        pr_number="1545",
        head_sha="head123",
        context=CONTEXT,
        results={},
        findings=findings,
        missing=[],
        unparseable=[],
    )
    return summary, reviews, singles


def test_publish_batches_mapped_findings_into_one_comment_review_and_deduplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _finding("scripts/example.py", 11, title="First")
    second = _finding("scripts/example.py", 12, specialist="security", title="Second")
    third = _finding("scripts/other.py", 2, specialist="runtime", title="Third")
    dup = _finding("scripts/example.py", 13, title="Already posted")
    unmappable = _finding("scripts/example.py", 999, title="Outside diff")

    summary, reviews, singles = _publish_with_fake_gh(
        monkeypatch,
        (first, second, third, first, dup, unmappable),
        existing_comments=[
            {
                "user": {"login": "github-actions[bot]"},
                "path": dup.file,
                "side": "RIGHT",
                "line": 13,
                "body": dup.comment_body,
            }
        ],
    )

    assert len(reviews) == 1 and not singles
    payload = json.loads(reviews[0])
    assert payload["commit_id"] == "head123"
    assert [(c["path"], c["line"], c["side"], c["body"]) for c in payload["comments"]] == [
        ("scripts/example.py", 11, "RIGHT", first.comment_body),
        ("scripts/example.py", 12, "RIGHT", second.comment_body),
        ("scripts/other.py", 2, "RIGHT", third.comment_body),
    ]
    assert "scripts/example.py:999" in summary


def test_publish_falls_back_to_individual_comments_when_batch_review_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good = _finding("scripts/example.py", 11, title="Good")
    bad = _finding("scripts/other.py", 2, specialist="runtime", title="Bad")

    summary, reviews, singles = _publish_with_fake_gh(
        monkeypatch, (good, bad), fail_batch=True, fail_comment_path=bad.file
    )

    assert len(reviews) == 1 and len(singles) == 2
    assert "scripts/other.py:2: HTTP 422: line outside hunk" in summary
