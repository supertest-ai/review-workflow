from __future__ import annotations

from conftest import finding, specialist_answer
from review_workflow import extract_result
from review_workflow.contract import finding_comment_blocking


def _findings(
    *reported: extract_result.ReportedFinding, specialist: str
) -> list[extract_result.NormalizedFinding]:
    answer = extract_result.SpecialistAnswer.model_validate_json(specialist_answer(*reported))
    return extract_result.findings_from_answer(answer, specialist)


def test_a_medium_finding_blocks() -> None:
    [reported] = _findings(
        finding(
            file="scripts/foo.py",
            line=12,
            severity="medium",
            title="Validate token output",
            issue="The output writer is untested and can break GitHub Actions outputs.",
        ),
        specialist="tests",
    )

    assert reported.blocking is True
    assert finding_comment_blocking(str(reported.comment_body)) is True


def test_architecture_opinion_is_non_blocking_and_labelled() -> None:
    [reported] = _findings(
        finding(
            file="docs/adr.md",
            line=7,
            severity="medium",
            tier="opinion",
            title="Prefer documented tradeoff",
            issue="This is a subjective architecture tradeoff.",
        ),
        specialist="architecture",
    )

    assert reported.blocking is False
    assert finding_comment_blocking(str(reported.comment_body)) is False
    assert "Prefer documented tradeoff" in str(reported.comment_body)


def test_a_finding_that_breaks_a_repository_rule_blocks_whatever_its_harm() -> None:
    rule = "tests assert behavior, never literals the code defines"
    rule_finding, advisory, rule_opinion = _findings(
        finding(
            file="tests/test_x.py",
            line=20,
            severity="low",
            rule=rule,
            title="Fixture reuses the inventory",
            issue="The fixture copies the list the code reads, so both drift together.",
        ),
        finding(
            file="src/x.py",
            line=4,
            severity="low",
            title="Log wording",
            issue="A clearer message would help operators.",
        ),
        finding(
            file="src/y.py",
            line=7,
            severity="low",
            tier="opinion",
            rule="code earns its place by being required",
            title="One-caller helper",
            issue="The helper is called once.",
        ),
        specialist="coherence",
    )

    assert rule_finding.blocking is True
    assert rule in str(rule_finding.comment_body)
    assert advisory.blocking is False
    assert rule_opinion.blocking is True


def test_every_economy_finding_blocks() -> None:
    [reported] = _findings(
        finding(
            file="src/x.py",
            line=9,
            severity="low",
            title="Delete the restating docstring",
            issue="It repeats the signature.",
        ),
        specialist="economy",
    )

    assert reported.blocking is True
