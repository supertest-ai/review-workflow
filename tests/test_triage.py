from __future__ import annotations

import pytest
from conftest import (
    TriageVerdict,
    pr_payload,
    review_context,
    review_decision,
    triage_answer,
)
from review_workflow import triage
from review_workflow.prompt import RepositoryRules


def test_triage_prompt_carries_the_change_and_only_the_supplied_candidates() -> None:
    context = review_context(review_decision(head_sha="reviewed-head"))
    prompt = triage.build_triage_prompt(
        context=context,
        pr_payload=pr_payload(
            title="Adjust user lookup",
            body="Handle absent users.",
            diff="@@ -1 +1 @@\n-old_lookup\n+new_lookup\n",
        ),
        candidates=("security", "tests"),
        rules=RepositoryRules(),
    )

    for supplied in (
        context.repo,
        "reviewed-head",
        "Adjust user lookup",
        "Handle absent users.",
        "+new_lookup",
        "security",
        "tests",
    ):
        assert supplied in prompt
    assert "architecture" not in prompt


def test_triage_response_selects_reviewers_and_preserves_their_reasons() -> None:
    candidates = ("tests", "security", "behavior", "runtime")
    response: dict[str, TriageVerdict] = {
        "behavior": TriageVerdict(engage=True, reason="Lookup now handles missing users."),
        "security": TriageVerdict(engage=False, reason="No authorization changes."),
        "tests": TriageVerdict(engage=True, reason="New missing-user case."),
    }
    parsed = triage.parse_triage_result(triage_answer(response), expected=candidates)
    updated = triage.apply_triage(
        decision=review_decision("first", specialists=candidates), triage=parsed
    )

    assert updated.specialists == ["tests", "behavior"]
    audit = updated.triage
    assert audit is not None
    assert audit.candidates == list(candidates)
    assert audit.engaged == ["tests", "behavior"]
    assert audit.skipped == ["security", "runtime"]
    for specialist, entry in response.items():
        assert audit.reasons[specialist] == entry.reason


@pytest.mark.parametrize("expected", [None, ("security", "behavior")])
def test_skipped_and_omitted_candidates_do_not_turn_into_a_no_review_approval(expected) -> None:
    result = triage.parse_triage_result(
        triage_answer(
            {"security": TriageVerdict(engage=False, reason="No authorization changes.")}
        ),
        expected=expected,
    )
    updated = triage.apply_triage(
        decision=review_decision("first", specialists=("security", "behavior")), triage=result
    )

    assert updated.specialists == []
    assert updated.mode == "first"
    audit = updated.triage
    assert audit is not None
    assert audit.engaged == []
    assert audit.skipped == ["security", "behavior"]


def test_triage_does_not_change_a_follow_up_review() -> None:
    decision = review_decision("follow_up")
    result = {
        "security": triage.TriageEntry(
            specialist="security", engage=True, reason="Authorization changed."
        )
    }

    assert triage.apply_triage(decision=decision, triage=result) == decision


def test_a_repository_lens_replaces_the_default_one() -> None:
    prompt = triage.build_triage_prompt(
        context=review_context(),
        pr_payload=None,
        candidates=("design",),
        rules=RepositoryRules(triage_concerns={"design": "the house component library"}),
    )

    assert "- design: the house component library\n" in prompt
