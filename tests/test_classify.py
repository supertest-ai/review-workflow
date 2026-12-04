from __future__ import annotations

import json
import subprocess
from typing import TYPE_CHECKING

import pytest
from pytest_git_guard import GitSandboxFactory
from review_workflow.classify import (
    LocalReview,
    ReviewAnchor,
    ReviewChangedFile,
    ReviewCommit,
    _base_sha_for_latest_review,
    _commit_message_title,
    _commits_after_base,
    _is_ignored_label_event,
    _latest_local_review_for_head,
    _latest_review_verdict,
    _message_has_hint,
    _review_intent,
    _should_skip_remote_review,
    classify_local_convergence,
    classify_review,
    classify_review_from_github,
    is_test_file,
    resolve_review_anchor,
)
from review_workflow.local_packet import ReviewDecisionRecord
from review_workflow.routing import (
    FullReviewRule,
    LocalConvergenceRouting,
    RoutingRule,
)

if TYPE_CHECKING:
    from pathlib import Path

    from pytest import MonkeyPatch


def _file(
    filename: str,
    *,
    status: str = "modified",
    additions: int = 1,
    deletions: int = 0,
) -> ReviewChangedFile:
    return ReviewChangedFile(
        filename=filename,
        status=status,
        additions=additions,
        deletions=deletions,
    )


def _commit(
    message: str, *, oid: str = "abc123", committed_at: str = "2026-05-15T10:00:00Z"
) -> ReviewCommit:
    return ReviewCommit(
        oid=oid,
        message=message,
        committed_at=committed_at,
    )


def _without_design() -> tuple[str, ...]:
    return tuple(name for name in _routing().full_specialists if name != "design")


def _routing() -> LocalConvergenceRouting:
    return LocalConvergenceRouting(
        full_specialists=("security", "behavior", "runtime", "tests", "economy", "design"),
        default_specialists=("behavior", "tests"),
        rules=(
            RoutingRule(
                name="documentation",
                match="all",
                paths=("docs/**", "specs/**", "*.md", "**/*.md"),
                specialists=(),
            ),
            RoutingRule(
                name="review workflow",
                paths=("packages/review-workflow/**",),
                specialists=("behavior", "runtime", "tests", "economy"),
            ),
            RoutingRule(
                name="repo tooling",
                paths=(".github/workflows/**", "tools/repo-scripts/**"),
                specialists=("runtime", "tests", "economy"),
            ),
            RoutingRule(
                name="backend app",
                paths=("apps/**/backend/**", "apps/**/*.py"),
                specialists=("security", "behavior", "runtime", "tests"),
            ),
            RoutingRule(
                name="frontend app",
                paths=(
                    "apps/**/frontend/**",
                    "apps/**/frontend/.storybook/**",
                    "apps/**/frontend/**/*.stories.*",
                    "apps/**/frontend/**/*.story.*",
                ),
                specialists=("security", "behavior", "runtime", "tests", "economy", "design"),
            ),
        ),
        full_review_rules=(
            FullReviewRule(
                name="frontend and backend app",
                all_rules_match=("frontend app", "backend app"),
                reason="frontend and backend app files changed together",
            ),
        ),
    )


@pytest.fixture
def github_data(monkeypatch: MonkeyPatch) -> dict[str, object]:
    from review_workflow import classify as review
    from review_workflow import routing as routing_module

    data: dict[str, object] = {
        "repos/supertest-ai/supertest/pulls/1648/comments": [],
        "repos/supertest-ai/supertest/issues/1648/comments": [],
        "repos/supertest-ai/supertest/pulls/1648/reviews": [],
        "repos/supertest-ai/supertest/pulls/1648/commits": [
            {
                "sha": "abc123",
                "commit": {
                    "message": "feat: add workflow",
                    "committer": {"date": "2026-05-15T09:00:00Z"},
                },
            }
        ],
        "repos/supertest-ai/supertest/commits/abc123/statuses": [],
        "repos/supertest-ai/supertest/pulls/1648/files": [],
    }

    def github(args: list[str]) -> object:
        response = data[args[1]]
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(review, "_gh_json", github)
    monkeypatch.setattr(routing_module, "load_local_convergence_routing", _routing)
    return data


def test_no_prior_review_is_first_with_full_specialists() -> None:
    decision = classify_review(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha=None,
        head_sha="head",
        files=(),
        routing=_routing(),
    )

    assert decision.mode == "first"
    assert decision.review_intent == "implementation-discovery"
    assert ReviewDecisionRecord.from_decision(decision).review_intent == "implementation-discovery"
    assert decision.specialists == _routing().full_specialists


def test_first_review_excludes_design_specialist_when_no_frontend_files_changed() -> None:
    decision = classify_review(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha=None,
        head_sha="head",
        files=(_file("tools/repo-scripts/tests/test_makefile_push_ready.py"),),
        routing=_routing(),
    )

    assert decision.mode == "first"
    assert decision.specialists == _without_design()


def test_first_review_includes_design_specialist_for_frontend_files() -> None:
    decision = classify_review(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha=None,
        head_sha="head",
        files=(_file("apps/platform/frontend/src/App.tsx"),),
        routing=_routing(),
    )

    assert decision.mode == "first"
    assert decision.specialists == _routing().full_specialists


def test_first_review_includes_design_specialist_for_storybook_files() -> None:
    decision = classify_review(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha=None,
        head_sha="head",
        files=(_file("apps/platform/frontend/src/Button.stories.tsx"),),
        routing=_routing(),
    )

    assert decision.mode == "first"
    assert "design" in decision.specialists


def test_first_review_excludes_design_specialist_for_non_frontend_app_typescript() -> None:
    decision = classify_review(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha=None,
        head_sha="head",
        files=(_file("apps/functions/src/handler.ts"),),
        routing=_routing(),
    )

    assert decision.mode == "first"
    assert "design" not in decision.specialists


def test_escalated_review_excludes_design_specialist_when_no_frontend_files_changed() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=1,
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(
            _file(
                "packages/review-workflow/src/review_workflow/classify.py",
                status="added",
            ),
        ),
        commits_since_review=(_commit("feat: route review specialists"),),
        routing=_routing(),
    )

    assert decision.mode == "escalated"
    assert "design" not in decision.specialists


def test_new_production_file_after_prior_review_escalates() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=1,
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(_file("apps/platform/backend/src/platform_backend/new_handler.py", status="added"),),
        commits_since_review=(_commit("fix: address review"),),
    )

    assert decision.mode == "escalated"
    assert decision.review_intent == "implementation-convergence"


def test_force_full_review_override_escalates_with_full_specialists() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=1,
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(),
        commits_since_review=(),
        force_full=True,
        routing=_routing(),
    )

    assert decision.mode == "escalated"
    assert decision.review_intent == "implementation-discovery"
    assert decision.specialists == _routing().full_specialists


def test_force_full_review_override_excludes_design_when_no_frontend_files_changed() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=1,
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(_file("tools/repo-scripts/tests/test_makefile_push_ready.py"),),
        commits_since_review=(),
        force_full=True,
        routing=_routing(),
    )

    assert decision.mode == "escalated"
    assert decision.review_intent == "implementation-discovery"
    assert "design" not in decision.specialists


def test_enforced_escalation_reason_stays_convergence() -> None:
    assert _review_intent("escalated", "enforced policy requires a fresh look") == (
        "implementation-convergence"
    )


def test_local_convergence_uses_typed_decision_path() -> None:
    decision = classify_local_convergence(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha="abc1234567890",
        head_sha="def456",
        files=(_file("packages/review-workflow/src/review_workflow/cli.py"),),
        commits_since_review=(_commit("fix: address review"),),
        routing=_routing(),
    )

    assert decision.mode == "escalated"
    assert decision.review_intent == "implementation-convergence"
    assert decision.specialists == ("behavior", "runtime", "tests", "economy")
    assert ReviewDecisionRecord.from_decision(decision).files[0].is_test is False


def test_local_convergence_rule_without_specialists_skips_model_review() -> None:
    decision = classify_local_convergence(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha="abc1234567890",
        head_sha="def456",
        files=(_file("docs/architecture/code-review.rst", additions=12),),
        commits_since_review=(_commit("docs: explain review workflow"),),
        routing=_routing(),
    )

    assert decision.mode == "no_review"
    assert decision.review_intent == "implementation-convergence"
    assert decision.specialists == ()


def test_local_convergence_mechanical_format_skips_model_review() -> None:
    decision = classify_local_convergence(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha="abc1234567890",
        head_sha="def456",
        files=(_file("packages/review-workflow/tests/test_classify.py", additions=1, deletions=1),),
        commits_since_review=(_commit("Format remote skip fallback test"),),
        routing=_routing(),
    )

    assert decision.mode == "no_review"
    assert decision.specialists == ()


def test_local_convergence_ignores_a_retained_subject_on_an_amended_anchor() -> None:
    """An amended commit can retain a formatting subject while introducing unreviewed behavior."""
    files = (_file("apps/platform/backend/api/main.py", additions=12, deletions=3),)
    commits = (_commit("style: ruff format the module"),)

    amended = classify_local_convergence(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha="abc1234567890",
        head_sha="def456",
        files=files,
        commits_since_review=commits,
        routing=_routing(),
        anchor_in_history=False,
    )
    added = classify_local_convergence(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha="abc1234567890",
        head_sha="def456",
        files=files,
        commits_since_review=commits,
        routing=_routing(),
        anchor_in_history=True,
    )

    assert amended.mode != "no_review"
    # The same subject still suppresses review when the commit really is new.
    assert added.mode == "no_review"


def test_local_convergence_large_mechanical_change_keeps_full_review() -> None:
    routing = LocalConvergenceRouting(
        full_specialists=("behavior", "tests"),
        rules=(
            RoutingRule(
                name="review workflow",
                paths=("packages/review-workflow/**",),
                specialists=("behavior",),
            ),
        ),
    )
    decision = classify_local_convergence(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha="abc1234567890",
        head_sha="def456",
        files=(
            _file(
                "packages/review-workflow/src/review_workflow/classify.py",
                additions=300,
                deletions=250,
            ),
        ),
        commits_since_review=(_commit("ruff format review workflow"),),
        routing=routing,
    )

    assert decision.mode == "escalated"
    assert decision.specialists == ("behavior", "tests")


def test_local_convergence_mechanical_new_production_file_keeps_applicable_full_review() -> None:
    decision = classify_local_convergence(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha="abc1234567890",
        head_sha="def456",
        files=(
            _file(
                "packages/review-workflow/src/review_workflow/new_module.py",
                status="added",
                additions=12,
            ),
        ),
        commits_since_review=(_commit("format new review workflow module"),),
        routing=_routing(),
    )

    assert decision.mode == "escalated"
    assert decision.specialists == _without_design()


def test_local_convergence_new_production_file_can_be_routed_by_config() -> None:
    routing = LocalConvergenceRouting(
        new_production_files="targeted",
        rules=(
            RoutingRule(
                name="review workflow",
                paths=("packages/review-workflow/**",),
                specialists=("behavior", "runtime", "tests", "economy"),
            ),
        ),
    )

    decision = classify_local_convergence(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha="abc1234567890",
        head_sha="def456",
        files=(
            _file(
                "packages/review-workflow/src/review_workflow/new_module.py",
                status="added",
                additions=12,
            ),
        ),
        commits_since_review=(_commit("fix: add review workflow helper"),),
        routing=routing,
    )

    assert decision.mode == "escalated"
    assert decision.specialists == ("behavior", "runtime", "tests", "economy", "clarity")


def test_local_convergence_test_only_runs_tests_specialist() -> None:
    decision = classify_local_convergence(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha="abc1234567890",
        head_sha="def456",
        files=(_file("packages/review-workflow/tests/test_cli.py", additions=20),),
        commits_since_review=(_commit("test: cover local proof status"),),
        routing=_routing(),
    )

    assert decision.mode == "escalated"
    assert decision.specialists == ("tests",)


def test_local_convergence_tooling_change_runs_targeted_specialists() -> None:
    decision = classify_local_convergence(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha="abc1234567890",
        head_sha="def456",
        files=(_file(".github/workflows/claude-code-review.yml", additions=8),),
        commits_since_review=(_commit("fix: wire local proof skip"),),
        routing=_routing(),
    )

    assert decision.mode == "escalated"
    assert decision.specialists == ("runtime", "tests", "economy")


def test_local_convergence_large_change_keeps_applicable_full_specialists() -> None:
    decision = classify_local_convergence(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha="abc1234567890",
        head_sha="def456",
        files=(
            _file(
                "packages/review-workflow/src/review_workflow/classify.py",
                additions=300,
                deletions=250,
            ),
        ),
        commits_since_review=(_commit("feat: rework local review routing"),),
        routing=_routing(),
    )

    assert decision.mode == "escalated"
    assert decision.specialists == _without_design()


def test_local_convergence_new_production_file_keeps_applicable_full_specialists() -> None:
    decision = classify_local_convergence(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha="abc1234567890",
        head_sha="def456",
        files=(
            _file(
                "apps/platform/backend/src/platform_backend/new_handler.py",
                status="added",
                additions=10,
            ),
        ),
        commits_since_review=(_commit("fix: add missing handler"),),
        routing=_routing(),
    )

    assert decision.mode == "escalated"
    assert decision.specialists == _without_design()


def test_unrelated_label_only_event_is_ignored() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=1,
        latest_bot_verdict="approve",
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(),
        commits_since_review=(),
        ignored_label_event=True,
    )

    assert decision.mode == "ignored_event"
    assert decision.specialists == ()


def test_draft_pull_request_remote_review_is_skipped_without_request(monkeypatch) -> None:
    from review_workflow import classify as review

    def fail_gh_json(args: list[str]) -> object:
        raise AssertionError(f"draft no-op should not query GitHub: {args}")

    monkeypatch.setattr(review, "_gh_json", fail_gh_json)

    decision = classify_review_from_github(
        "supertest-ai/supertest",
        1648,
        "abc123",
        event_name="pull_request",
        event_action="synchronize",
        is_draft=True,
    )

    assert decision.mode == "no_review"


def test_draft_pull_request_remote_review_runs_when_comment_requested(github_data) -> None:
    github_data["repos/supertest-ai/supertest/pulls/1648/commits"] = [
        {
            "sha": "abc123",
            "commit": {
                "message": "docs: explain workflow",
                "committer": {"date": "2026-05-15T09:00:00Z"},
            },
        }
    ]

    decision = classify_review_from_github(
        "supertest-ai/supertest",
        1648,
        "abc123",
        event_name="pull_request",
        event_action="synchronize",
        is_draft=True,
        remote_review_requested=True,
    )

    assert decision.mode == "first"


def test_issue_comment_without_review_trigger_is_skipped(monkeypatch) -> None:
    from review_workflow import classify as review

    def fail_gh_json(args: list[str]) -> object:
        raise AssertionError(f"non-trigger comment should not query GitHub: {args}")

    monkeypatch.setattr(review, "_gh_json", fail_gh_json)

    decision = classify_review_from_github(
        "supertest-ai/supertest",
        1648,
        "abc123",
        event_name="issue_comment",
        event_action="created",
    )

    assert decision.mode == "no_review"


def test_ready_for_review_draft_event_does_not_apply_draft_skip() -> None:
    assert (
        _should_skip_remote_review(
            event_name="pull_request",
            event_action="ready_for_review",
            is_draft=True,
            remote_review_requested=False,
            force_full_override=False,
        )
        is False
    )


def test_force_full_override_precedes_draft_skip() -> None:
    assert (
        _should_skip_remote_review(
            event_name="pull_request",
            event_action="synchronize",
            is_draft=True,
            remote_review_requested=False,
            force_full_override=True,
        )
        is False
    )


def test_ignored_label_event_helper_ignores_all_label_events() -> None:
    assert _is_ignored_label_event("labeled", "docs") is True
    assert _is_ignored_label_event("labeled", "claude-full-review") is True
    assert _is_ignored_label_event("unlabeled", "docs") is False
    assert _is_ignored_label_event("synchronize", "docs") is False


def test_prior_review_without_base_sha_escalates() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=0,
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha=None,
        head_sha="head",
        files=(_file("apps/platform/backend/src/platform_backend/service.py"),),
        commits_since_review=(_commit("feat: add something new"),),
    )

    assert decision.mode == "escalated"


def test_no_file_changes_after_prior_review_is_follow_up() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=0,
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(),
        commits_since_review=(_commit("fix: address review"),),
    )

    assert decision.mode == "follow_up"
    assert decision.review_intent == "implementation-convergence"


def test_no_file_changes_after_approved_review_is_no_review() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=1,
        latest_bot_verdict="approve",
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(),
        commits_since_review=(),
    )

    assert decision.mode == "no_review"
    assert decision.specialists == ()


def test_rebase_that_orphans_the_review_anchor_still_reviews() -> None:
    """An approval cannot cover rewritten code when its reviewed anchor is unavailable."""
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=1,
        latest_bot_verdict="approve",
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha=None,
        head_sha="rebased-head",
        files=(),
        commits_since_review=(),
    )

    assert decision.mode == "escalated"
    assert decision.specialists != ()


def test_pure_deletions_after_prior_review_are_follow_up() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=0,
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(
            _file(
                "apps/platform/backend/src/platform_backend/service.py", additions=0, deletions=20
            ),
        ),
        commits_since_review=(_commit("remove unused helper"),),
    )

    assert decision.mode == "follow_up"


def test_large_pure_deletions_after_prior_review_escalate() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=0,
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(_file("apps/retired/legacy.py", additions=0, deletions=20_000),),
        commits_since_review=(_commit("remove retired legacy app"),),
    )

    assert decision.mode == "escalated"
    assert decision.changed_lines == 20_000


def test_new_test_file_after_prior_review_is_follow_up() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=0,
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(
            _file(
                "apps/platform/backend/tests/test_interview_identity.py",
                status="added",
                additions=120,
            ),
        ),
        commits_since_review=(_commit("test: address review coverage"),),
    )

    assert decision.mode == "follow_up"
    assert decision.specialists == ()
    assert decision.test_only_change is True


def test_large_production_additions_escalate() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=0,
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(_file("apps/platform/backend/src/platform_backend/service.py", additions=250),),
        commits_since_review=(_commit("fix: address review"),),
    )

    assert decision.mode == "escalated"


def test_small_targeted_fix_is_follow_up() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=0,
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(_file("apps/platform/backend/src/platform_backend/service.py", additions=12),),
        commits_since_review=(_commit("fix: address review comments"),),
    )

    assert decision.mode == "follow_up"


def test_small_multi_word_follow_up_hint_is_follow_up() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=0,
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(_file("apps/platform/backend/src/platform_backend/service.py", additions=12),),
        commits_since_review=(_commit("merge main into branch"),),
    )

    assert decision.mode == "follow_up"


def test_small_multi_word_escalation_hint_escalates() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=0,
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(_file("apps/platform/backend/src/platform_backend/service.py", additions=12),),
        commits_since_review=(_commit("redesign review routing"),),
    )

    assert decision.mode == "escalated"


def test_tiny_in_place_change_after_approved_review_is_follow_up() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=1,
        latest_bot_verdict="approve",
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(_file(".github/workflows/claude-code-review.yml", additions=2, deletions=2),),
        commits_since_review=(_commit("Use Sonnet for follow-up Claude reviews"),),
    )

    assert decision.mode == "follow_up"


def test_approved_tiny_change_with_escalation_hint_still_escalates() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=1,
        latest_bot_verdict="approve",
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(_file("apps/platform/backend/src/platform_backend/service.py", additions=12),),
        commits_since_review=(_commit("redesign review routing"),),
    )

    assert decision.mode == "escalated"


def test_small_featureish_commit_escalates() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=0,
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(_file("apps/platform/backend/src/platform_backend/service.py", additions=12),),
        commits_since_review=(_commit("feat: add new interview identity path"),),
    )

    assert decision.mode == "escalated"


def test_small_ambiguous_commit_escalates() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=0,
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(_file("apps/platform/backend/src/platform_backend/service.py", additions=12),),
        commits_since_review=(_commit("adjust service behavior"),),
    )

    assert decision.mode == "escalated"


def test_compare_cap_escalates() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=0,
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=tuple(_file(f"file_{index}.py") for index in range(300)),
        compare_capped=True,
    )

    assert decision.mode == "escalated"
    assert decision.compare_capped is True


def test_test_file_detection() -> None:
    assert is_test_file("apps/platform/backend/tests/test_api.py")
    assert is_test_file("apps/platform/frontend/src/foo.spec.tsx")
    assert is_test_file("apps/platform/frontend/tests/features/foo.feature")
    assert is_test_file("packages/foo/src/__fixtures__/payload.json")
    assert not is_test_file("apps/platform/backend/src/platform_backend/api.py")


def test_review_decision_serialization_contract() -> None:
    decision = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=1,
        latest_bot_verdict="approve",
        latest_bot_activity="2026-05-15T09:00:00Z",
        base_sha="base",
        head_sha="head",
        files=(
            _file(
                "apps/platform/backend/src/platform_backend/service.py", additions=3, deletions=1
            ),
        ),
        commits_since_review=(_commit("fix: address review"),),
    )

    payload = ReviewDecisionRecord.from_decision(decision)

    assert payload.mode == "follow_up"
    assert payload.latest_bot_verdict == "approve"
    assert payload.specialists == []
    assert payload.diffstat.model_dump() == {
        "files": 1,
        "additions": 3,
        "deletions": 1,
        "changed_lines": 4,
        "new_files": 0,
        "new_code_files": 0,
        "production_additions": 3,
        "test_only_change": False,
    }


def test_latest_review_verdict_returns_most_recent_marker() -> None:
    comments = (
        {
            "created_at": "2026-05-15T09:00:00Z",
            "body": "<!-- claude-review-summary -->\n<!-- claude-review-verdict: approve -->",
        },
        {
            "created_at": "2026-05-15T10:00:00Z",
            "body": (
                "<!-- claude-review-summary -->\n<!-- claude-review-verdict: changes-requested -->"
            ),
        },
    )

    assert _latest_review_verdict(comments) == "changes-requested"


def test_latest_review_verdict_handles_missing_created_at() -> None:
    comments = (
        {
            "body": "<!-- claude-review-summary -->\n<!-- claude-review-verdict: approve -->",
        },
    )

    assert _latest_review_verdict(comments) == "approve"


def test_latest_review_verdict_returns_none_without_marker() -> None:
    assert (
        _latest_review_verdict(({"created_at": "2026-05-15T10:00:00Z", "body": "hello"},)) is None
    )


def test_latest_review_verdict_first_marker_wins_within_comment_approve_first() -> None:
    comments = (
        {
            "created_at": "2026-05-15T10:00:00Z",
            "body": (
                "<!-- claude-review-summary -->\n"
                "<!-- claude-review-verdict: approve -->\n"
                "<!-- claude-review-verdict: changes-requested -->"
            ),
        },
    )

    assert _latest_review_verdict(comments) == "approve"


def test_latest_review_verdict_first_marker_wins_within_comment_changes_first() -> None:
    comments = (
        {
            "created_at": "2026-05-15T10:00:00Z",
            "body": (
                "<!-- claude-review-summary -->\n"
                "<!-- claude-review-verdict: changes-requested -->\n"
                "<!-- claude-review-verdict: approve -->"
            ),
        },
    )

    assert _latest_review_verdict(comments) == "changes-requested"


def test_latest_local_review_for_head_reads_machine_markers() -> None:
    comments = [
        {
            "created_at": "2026-05-15T09:00:00Z",
            "author_association": "COLLABORATOR",
            "body": "\n".join(
                [
                    "<!-- review-workflow-local-summary -->",
                    "<!-- review-workflow-local-head: old -->",
                    "<!-- review-workflow-local-verdict: approve -->",
                ]
            ),
        },
        {
            "created_at": "2026-05-15T10:00:00Z",
            "author_association": "COLLABORATOR",
            "body": "\n".join(
                [
                    "<!-- review-workflow-local-summary -->",
                    "<!-- review-workflow-local-head: abc123 -->",
                    "<!-- review-workflow-local-verdict: approve -->",
                ]
            ),
        },
    ]

    assert _latest_local_review_for_head(comments, "abc123") == LocalReview(
        verdict="approve", head_sha="abc123", created_at="2026-05-15T10:00:00Z"
    )


def test_latest_local_review_for_head_supports_legacy_visible_fields() -> None:
    comments = [
        {
            "created_at": "2026-05-15T10:00:00Z",
            "author_association": "COLLABORATOR",
            "body": "\n".join(
                [
                    "<!-- review-workflow-local-summary -->",
                    "",
                    "## Review - approve",
                    "",
                    "Head: `abc123`",
                ]
            ),
        },
    ]

    local_review = _latest_local_review_for_head(comments, "abc123")

    assert local_review is not None
    assert local_review.verdict == "approve"


def test_latest_local_review_for_head_reads_compact_run_record() -> None:
    comments = [
        {
            "created_at": "2026-05-15T10:00:00Z",
            "author_association": "COLLABORATOR",
            "body": "\n".join(
                [
                    "<!-- review-workflow-run -->",
                    "<!-- review-workflow-local-head: abc123 -->",
                    "<!-- review-workflow-local-verdict: approve -->",
                    "<!-- review-workflow-run-id: run123 -->",
                    "<!-- review-workflow-publication-level: level_1_github_record -->",
                ]
            ),
        },
    ]

    assert _latest_local_review_for_head(comments, "abc123") == LocalReview(
        verdict="approve", head_sha="abc123", created_at="2026-05-15T10:00:00Z"
    )


def test_classify_from_github_skips_remote_after_local_approval(github_data) -> None:
    github_data["repos/supertest-ai/supertest/issues/1648/comments"] = [
        {
            "user": {"login": "jkp"},
            "author_association": "COLLABORATOR",
            "created_at": "2026-05-15T10:00:00Z",
            "body": "\n".join(
                [
                    "<!-- review-workflow-local-summary -->",
                    "<!-- review-workflow-local-head: abc123 -->",
                    "<!-- review-workflow-local-verdict: approve -->",
                ]
            ),
        }
    ]

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "no_review"


def test_classify_from_github_skips_remote_after_compact_run_record_only(github_data) -> None:
    github_data["repos/supertest-ai/supertest/issues/1648/comments"] = [
        {
            "user": {"login": "jkp"},
            "author_association": "COLLABORATOR",
            "created_at": "2026-05-15T10:00:00Z",
            "body": "\n".join(
                [
                    "<!-- review-workflow-run -->",
                    "<!-- review-workflow-local-head: abc123 -->",
                    "<!-- review-workflow-local-verdict: approve -->",
                    "<!-- review-workflow-run-id: run123 -->",
                    "<!-- review-workflow-publication-level: level_1_github_record -->",
                ]
            ),
        }
    ]

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "no_review"


def test_classify_from_github_skips_remote_after_local_approval_status(github_data) -> None:
    github_data["repos/supertest-ai/supertest/commits/abc123/statuses"] = [
        {
            "context": "review-workflow/local-verdict",
            "state": "success",
            "created_at": "2026-05-15T10:00:00Z",
            "creator": {"login": "jkp"},
        }
    ]
    github_data["repos/supertest-ai/supertest/collaborators/jkp/permission"] = {
        "permission": "write"
    }
    github_data["repos/supertest-ai/supertest/compare/abc123...abc123"] = {"files": []}

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "no_review"
    assert decision.latest_bot_activity == "2026-05-15T10:00:00Z"


def test_classify_from_github_accepts_github_actions_local_approval_status(
    github_data,
) -> None:
    github_data["repos/supertest-ai/supertest/commits/abc123/statuses"] = [
        {
            "context": "review-workflow/local-verdict",
            "state": "success",
            "created_at": "2026-05-15T10:00:00Z",
            "creator": {"login": "github-actions[bot]"},
        }
    ]

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "no_review"


def test_classify_from_github_ignores_untrusted_local_approval_status(github_data) -> None:
    github_data["repos/supertest-ai/supertest/commits/abc123/statuses"] = [
        {
            "context": "review-workflow/local-verdict",
            "state": "success",
            "created_at": "2026-05-15T10:00:00Z",
            "creator": {"login": "drive-by-app"},
        }
    ]
    github_data["repos/supertest-ai/supertest/collaborators/drive-by-app/permission"] = {
        "permission": "read"
    }

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "first"


def test_classify_from_github_ignores_local_status_when_permission_lookup_fails(
    github_data,
) -> None:
    github_data["repos/supertest-ai/supertest/commits/abc123/statuses"] = [
        {
            "context": "review-workflow/local-verdict",
            "state": "success",
            "created_at": "2026-05-15T10:00:00Z",
            "creator": {"login": "jkp"},
        }
    ]
    github_data["repos/supertest-ai/supertest/collaborators/jkp/permission"] = RuntimeError(
        "permission lookup failed"
    )

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "first"


def test_classify_from_github_ignores_failed_local_approval_status(github_data) -> None:
    github_data["repos/supertest-ai/supertest/commits/abc123/statuses"] = [
        {
            "context": "review-workflow/local-verdict",
            "state": "failure",
            "created_at": "2026-05-15T10:00:00Z",
            "creator": {"login": "jkp"},
        }
    ]
    github_data["repos/supertest-ai/supertest/collaborators/jkp/permission"] = {
        "permission": "write"
    }
    github_data["repos/supertest-ai/supertest/compare/abc123...abc123"] = {"files": []}

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "first"


def test_classify_from_github_routes_first_pass_design_specialist_by_pr_files(
    github_data,
) -> None:
    github_data["repos/supertest-ai/supertest/pulls/1648/commits"] = [
        {
            "sha": "abc123",
            "commit": {
                "message": "fix: tighten merge helper",
                "committer": {"date": "2026-05-15T09:00:00Z"},
            },
        }
    ]
    github_data["repos/supertest-ai/supertest/pulls/1648/files"] = [
        {
            "filename": "tools/repo-scripts/tests/test_makefile_push_ready.py",
            "status": "modified",
            "additions": 12,
            "deletions": 1,
        }
    ]

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "first"
    assert "design" not in decision.specialists


def test_classify_from_github_keeps_design_specialist_for_frontend_pr_files(
    github_data,
) -> None:
    github_data["repos/supertest-ai/supertest/pulls/1648/commits"] = [
        {
            "sha": "abc123",
            "commit": {
                "message": "feat: update platform frontend",
                "committer": {"date": "2026-05-15T09:00:00Z"},
            },
        }
    ]
    github_data["repos/supertest-ai/supertest/pulls/1648/files"] = [
        {
            "filename": "apps/platform/frontend/src/App.tsx",
            "status": "modified",
            "additions": 12,
            "deletions": 1,
        }
    ]

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "first"
    assert "design" in decision.specialists


def test_classify_from_github_keeps_full_specialists_when_pr_file_fetch_fails(
    github_data,
) -> None:
    github_data["repos/supertest-ai/supertest/pulls/1648/commits"] = [
        {
            "sha": "abc123",
            "commit": {
                "message": "fix: tighten merge helper",
                "committer": {"date": "2026-05-15T09:00:00Z"},
            },
        }
    ]
    github_data["repos/supertest-ai/supertest/pulls/1648/files"] = RuntimeError(
        "files endpoint unavailable"
    )

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "first"
    assert decision.specialists == _routing().full_specialists


def test_classify_from_github_uses_latest_local_status_for_head(github_data) -> None:
    github_data["repos/supertest-ai/supertest/commits/abc123/statuses"] = [
        {
            "context": "review-workflow/local-verdict",
            "state": "success",
            "created_at": "2026-05-15T10:00:00Z",
            "creator": {"login": "jkp"},
        },
        {
            "context": "review-workflow/local-verdict",
            "state": "failure",
            "created_at": "2026-05-15T11:00:00Z",
            "creator": {"login": "jkp"},
        },
    ]
    github_data["repos/supertest-ai/supertest/collaborators/jkp/permission"] = {
        "permission": "write"
    }
    github_data["repos/supertest-ai/supertest/compare/abc123...abc123"] = {"files": []}

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "first"


def test_classify_from_github_allows_retry_success_after_failed_local_status(
    github_data,
) -> None:
    github_data["repos/supertest-ai/supertest/commits/abc123/statuses"] = [
        {
            "context": "review-workflow/local-verdict",
            "state": "failure",
            "created_at": "2026-05-15T10:00:00Z",
            "creator": {"login": "jkp"},
        },
        {
            "context": "review-workflow/local-verdict",
            "state": "success",
            "created_at": "2026-05-15T11:00:00Z",
            "creator": {"login": "jkp"},
        },
    ]
    github_data["repos/supertest-ai/supertest/collaborators/jkp/permission"] = {
        "permission": "write"
    }

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "no_review"


def test_classify_from_github_uses_latest_local_evidence_for_head(github_data) -> None:
    github_data["repos/supertest-ai/supertest/issues/1648/comments"] = [
        {
            "user": {"login": "jkp"},
            "author_association": "OWNER",
            "created_at": "2026-05-15T11:00:00Z",
            "body": "\n".join(
                [
                    "<!-- review-workflow-local-summary -->",
                    "<!-- review-workflow-local-head: abc123 -->",
                    "<!-- review-workflow-local-verdict: changes-requested -->",
                ]
            ),
        }
    ]
    github_data["repos/supertest-ai/supertest/commits/abc123/statuses"] = [
        {
            "context": "review-workflow/local-verdict",
            "state": "success",
            "created_at": "2026-05-15T10:00:00Z",
            "creator": {"login": "jkp"},
        }
    ]
    github_data["repos/supertest-ai/supertest/collaborators/jkp/permission"] = {
        "permission": "write"
    }
    github_data["repos/supertest-ai/supertest/compare/abc123...abc123"] = {"files": []}

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode != "no_review"


def test_classify_from_github_uses_latest_local_status_evidence_for_head(
    github_data,
) -> None:
    github_data["repos/supertest-ai/supertest/issues/1648/comments"] = [
        {
            "user": {"login": "jkp"},
            "author_association": "OWNER",
            "created_at": "2026-05-15T10:00:00Z",
            "body": "\n".join(
                [
                    "<!-- review-workflow-local-summary -->",
                    "<!-- review-workflow-local-head: abc123 -->",
                    "<!-- review-workflow-local-verdict: approve -->",
                ]
            ),
        }
    ]
    github_data["repos/supertest-ai/supertest/commits/abc123/statuses"] = [
        {
            "context": "review-workflow/local-verdict",
            "state": "failure",
            "created_at": "2026-05-15T11:00:00Z",
            "creator": {"login": "jkp"},
        }
    ]
    github_data["repos/supertest-ai/supertest/collaborators/jkp/permission"] = {
        "permission": "write"
    }
    github_data["repos/supertest-ai/supertest/compare/abc123...abc123"] = {"files": []}

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode != "no_review"


def test_classify_from_github_uses_rest_comments_for_local_approval(github_data) -> None:
    github_data["repos/supertest-ai/supertest/issues/1648/comments"] = [
        {
            "user": {"login": "jkp"},
            "author_association": "OWNER",
            "created_at": "2026-05-15T10:00:00Z",
            "body": "\n".join(
                [
                    "<!-- review-workflow-local-summary -->",
                    "<!-- review-workflow-local-head: abc123 -->",
                    "<!-- review-workflow-local-verdict: approve -->",
                ]
            ),
        }
    ]

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "no_review"


def test_classify_from_github_does_not_skip_for_stale_local_approval_status(
    github_data,
) -> None:
    github_data["repos/supertest-ai/supertest/pulls/1648/commits"] = [
        {
            "sha": "old123",
            "commit": {
                "message": "feat: add workflow",
                "committer": {"date": "2026-05-15T09:00:00Z"},
            },
        },
        {
            "sha": "abc123",
            "commit": {
                "message": "fix: update workflow",
                "committer": {"date": "2026-05-15T11:00:00Z"},
            },
        },
    ]
    github_data["repos/supertest-ai/supertest/commits/old123/statuses"] = [
        {
            "context": "review-workflow/local-verdict",
            "state": "success",
            "created_at": "2026-05-15T10:00:00Z",
            "creator": {"login": "jkp"},
        }
    ]
    github_data["repos/supertest-ai/supertest/collaborators/jkp/permission"] = {
        "permission": "write"
    }
    github_data["repos/supertest-ai/supertest/compare/old123...abc123"] = {"files": []}

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode != "no_review"


def test_classify_from_github_ignores_untrusted_local_approval(github_data) -> None:
    github_data["repos/supertest-ai/supertest/issues/1648/comments"] = [
        {
            "user": {"login": "drive-by-commenter"},
            "author_association": "NONE",
            "created_at": "2026-05-15T10:00:00Z",
            "body": "\n".join(
                [
                    "<!-- review-workflow-local-summary -->",
                    "<!-- review-workflow-local-head: abc123 -->",
                    "<!-- review-workflow-local-verdict: approve -->",
                ]
            ),
        }
    ]

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "first"


def test_classify_from_github_ignores_untrusted_compact_run_record(github_data) -> None:
    github_data["repos/supertest-ai/supertest/issues/1648/comments"] = [
        {
            "user": {"login": "drive-by-commenter"},
            "author_association": "NONE",
            "created_at": "2026-05-15T10:00:00Z",
            "body": "\n".join(
                [
                    "<!-- review-workflow-run -->",
                    "<!-- review-workflow-local-head: abc123 -->",
                    "<!-- review-workflow-local-verdict: approve -->",
                    "<!-- review-workflow-run-id: run123 -->",
                    "<!-- review-workflow-publication-level: level_1_github_record -->",
                ]
            ),
        }
    ]

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "first"


def test_classify_from_github_does_not_skip_after_local_changes_requested(github_data) -> None:
    github_data["repos/supertest-ai/supertest/issues/1648/comments"] = [
        {
            "user": {"login": "jkp"},
            "author_association": "COLLABORATOR",
            "created_at": "2026-05-15T10:00:00Z",
            "body": "\n".join(
                [
                    "<!-- review-workflow-local-summary -->",
                    "<!-- review-workflow-local-head: abc123 -->",
                    "<!-- review-workflow-local-verdict: changes-requested -->",
                ]
            ),
        }
    ]

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "first"


def test_classify_from_github_does_not_skip_after_compact_changes_requested(github_data) -> None:
    github_data["repos/supertest-ai/supertest/issues/1648/comments"] = [
        {
            "user": {"login": "jkp"},
            "author_association": "COLLABORATOR",
            "created_at": "2026-05-15T10:00:00Z",
            "body": "\n".join(
                [
                    "<!-- review-workflow-run -->",
                    "<!-- review-workflow-local-head: abc123 -->",
                    "<!-- review-workflow-local-verdict: changes-requested -->",
                    "<!-- review-workflow-run-id: run123 -->",
                    "<!-- review-workflow-publication-level: level_1_github_record -->",
                ]
            ),
        }
    ]

    decision = classify_review_from_github("supertest-ai/supertest", 1648, "abc123")

    assert decision.mode == "first"


def test_classify_from_github_force_full_overrides_local_approval(github_data) -> None:
    github_data["repos/supertest-ai/supertest/issues/1648/comments"] = [
        {
            "user": {"login": "jkp"},
            "author_association": "COLLABORATOR",
            "created_at": "2026-05-15T10:00:00Z",
            "body": "\n".join(
                [
                    "<!-- review-workflow-local-summary -->",
                    "<!-- review-workflow-local-head: abc123 -->",
                    "<!-- review-workflow-local-verdict: approve -->",
                ]
            ),
        }
    ]

    decision = classify_review_from_github(
        "supertest-ai/supertest",
        1648,
        "abc123",
        force_full_override=True,
    )

    assert decision.mode == "escalated"


@pytest.mark.parametrize("association", ["OWNER", "CONTRIBUTOR"])
def test_pr_native_authority_accepts_exact_trusted_comment(association: str) -> None:
    from review_workflow import classify as review

    head = "a" * 40
    base = "b" * 40
    packet = "c" * 64
    marker = (
        "<!-- review-workflow-pr-native-authority:v1 "
        "repo=supertest-ai/supertest pr=1648 "
        f"head={head} base={base} policy=default verdict=approve "
        f"task=1234abcd packet={packet} -->"
    )

    verification = review.verify_pr_native_authority(
        "supertest-ai/supertest",
        1648,
        head_sha=head,
        base_sha=base,
        policy="default",
        task_hash="1234abcd",
        packet_sha256=packet,
        comments=[
            {
                "user": {"login": "jkp"},
                "author_association": association,
                "created_at": "2026-09-14T10:00:00Z",
                "body": marker,
            }
        ],
    )

    assert verification.status == "valid"


def test_pr_native_authority_rejects_missing_comment() -> None:
    from review_workflow import classify as review

    verification = review.verify_pr_native_authority(
        "supertest-ai/supertest",
        1648,
        head_sha="a" * 40,
        base_sha="b" * 40,
        policy="default",
        task_hash="1234abcd",
        packet_sha256="c" * 64,
        comments=[],
    )

    assert verification.status == "invalid"


def test_pr_native_authority_rejects_duplicate_comments() -> None:
    from review_workflow import classify as review

    head = "a" * 40
    base = "b" * 40
    packet = "c" * 64
    marker = (
        "<!-- review-workflow-pr-native-authority:v1 "
        "repo=supertest-ai/supertest pr=1648 "
        f"head={head} base={base} policy=default verdict=approve "
        f"task=1234abcd packet={packet} -->"
    )

    verification = review.verify_pr_native_authority(
        "supertest-ai/supertest",
        1648,
        head_sha=head,
        base_sha=base,
        policy="default",
        task_hash="1234abcd",
        packet_sha256=packet,
        comments=[
            {
                "id": 1,
                "user": {"login": "jkp"},
                "author_association": "MEMBER",
                "created_at": "2026-09-14T10:00:00Z",
                "body": marker,
            },
            {
                "id": 2,
                "user": {"login": "jkp"},
                "author_association": "MEMBER",
                "created_at": "2026-09-14T10:01:00Z",
                "body": marker,
            },
        ],
    )

    assert verification.status == "invalid"


def test_pr_native_authority_accepts_one_exact_record_after_stale_history() -> None:
    from review_workflow import classify as review

    head = "a" * 40
    base = "b" * 40
    packet = "c" * 64
    marker = (
        "<!-- review-workflow-pr-native-authority:v1 "
        "repo=supertest-ai/supertest pr=1648 "
        f"head={head} base={base} policy=default verdict=approve "
        f"task=1234abcd packet={packet} -->"
    )
    stale_marker = marker.replace("head=" + head, "head=" + "d" * 40)

    verification = review.verify_pr_native_authority(
        "supertest-ai/supertest",
        1648,
        head_sha=head,
        base_sha=base,
        policy="default",
        task_hash="1234abcd",
        packet_sha256=packet,
        comments=[
            {
                "id": 1,
                "user": {"login": "jkp"},
                "author_association": "MEMBER",
                "created_at": "2026-09-14T10:00:00Z",
                "body": stale_marker,
            },
            {
                "id": 2,
                "user": {"login": "jkp"},
                "author_association": "MEMBER",
                "created_at": "2026-09-14T10:01:00Z",
                "body": marker,
            },
        ],
    )

    assert verification.status == "valid"


def test_incidental_required_marker_text_does_not_declare_authority() -> None:
    from review_workflow import classify as review

    verification = review.verify_declared_pr_native_authority(
        "supertest-ai/supertest",
        1648,
        "a" * 40,
        body="Prose can mention `<!-- review-workflow-cache-required:v1 ` safely.",
        comments=[],
    )

    assert verification.status == "absent"


@pytest.mark.parametrize(
    ("replace_from", "replace_to"),
    [
        ("repo=supertest-ai/supertest", "repo=other/repository"),
        ("pr=1648", "pr=1649"),
        ("head=" + "a" * 40, "head=" + "d" * 40),
        ("base=" + "b" * 40, "base=" + "d" * 40),
        ("policy=default", "policy=full"),
        ("task=1234abcd", "task=deadbeef"),
        ("packet=" + "c" * 64, "packet=" + "d" * 64),
        ("verdict=approve", "verdict=changes-requested"),
        ("task=1234abcd", "task=bad"),
    ],
)
def test_pr_native_authority_rejects_stale_tampered_or_malformed_comment(
    replace_from: str,
    replace_to: str,
) -> None:
    from review_workflow import classify as review

    head = "a" * 40
    base = "b" * 40
    packet = "c" * 64
    marker = (
        "<!-- review-workflow-pr-native-authority:v1 "
        "repo=supertest-ai/supertest pr=1648 "
        f"head={head} base={base} policy=default verdict=approve "
        f"task=1234abcd packet={packet} -->"
    ).replace(replace_from, replace_to)

    verification = review.verify_pr_native_authority(
        "supertest-ai/supertest",
        1648,
        head_sha=head,
        base_sha=base,
        policy="default",
        task_hash="1234abcd",
        packet_sha256=packet,
        comments=[
            {
                "user": {"login": "jkp"},
                "author_association": "NONE",
                "created_at": "2026-09-14T10:00:00Z",
                "body": marker,
            }
        ],
    )

    assert verification.status == "invalid"


@pytest.mark.parametrize(
    (
        "declaration_head",
        "authority_policy",
        "authority_packet",
        "extra_declaration",
        "expected_status",
    ),
    [
        ("a", "default", "c", False, "valid"),
        ("a", "full", "c", False, "valid"),
        ("d", "default", "c", False, "invalid"),
        ("a", "default", "c", True, "invalid"),
        ("a", "default", "d", False, "invalid"),
    ],
)
def test_declared_pr_native_authority_binds_declaration_to_trusted_comment(
    monkeypatch,
    declaration_head: str,
    authority_policy: str,
    authority_packet: str,
    extra_declaration: bool,
    expected_status: str,
) -> None:
    from review_workflow import classify as review

    head = "a" * 40
    tree = "d" * 40
    base = "b" * 40
    packet = "c" * 64
    declaration = (
        "<!-- review-workflow-cache-required:v1 "
        f"head={declaration_head * 40} tree={tree} base={base} task=1234abcd packet={packet} -->"
    )
    if extra_declaration:
        declaration += "\n<!-- review-workflow-cache-required:v1 malformed -->"
    authority = (
        "<!-- review-workflow-pr-native-authority:v1 "
        "repo=supertest-ai/supertest pr=1648 "
        f"head={head} base={base} policy={authority_policy} verdict=approve "
        f"task=1234abcd packet={authority_packet * 64} -->"
    )

    monkeypatch.setattr(review, "_gh_json", lambda args: {"body": declaration})
    monkeypatch.setattr(
        review,
        "_pull_issue_comments",
        lambda repo, pr_number, **kwargs: [
            {
                "user": {"login": "jkp"},
                "author_association": "OWNER",
                "created_at": "2026-09-14T10:00:00Z",
                "body": authority,
            }
        ],
    )

    verification = review.verify_declared_pr_native_authority("supertest-ai/supertest", 1648, head)

    assert verification.status == expected_status


def test_pr_native_authority_uses_authenticated_comment_source_not_association() -> None:
    from review_workflow import classify as review

    head = "a" * 40
    base = "b" * 40
    packet = "c" * 64
    marker = (
        "<!-- review-workflow-pr-native-authority:v1 "
        "repo=supertest-ai/supertest pr=1648 "
        f"head={head} base={base} policy=default verdict=approve "
        f"task=1234abcd packet={packet} -->"
    )

    verification = review.verify_pr_native_authority(
        "supertest-ai/supertest",
        1648,
        head_sha=head,
        base_sha=base,
        policy="default",
        task_hash="1234abcd",
        packet_sha256=packet,
        comments=[{"author_association": "NONE", "body": marker}],
    )

    assert verification.status == "valid"
    assert review.is_trusted_local_review_author({"author_association": "NONE", "body": marker})


def test_declared_pr_native_authority_bounds_every_github_lookup(monkeypatch) -> None:
    from review_workflow import classify as review

    head = "a" * 40
    tree = "d" * 40
    base = "b" * 40
    packet = "c" * 64
    declaration = (
        "<!-- review-workflow-cache-required:v1 "
        f"head={head} tree={tree} base={base} task=1234abcd packet={packet} -->"
    )
    authority = (
        "<!-- review-workflow-pr-native-authority:v1 "
        "repo=supertest-ai/supertest pr=1648 "
        f"head={head} base={base} policy=default verdict=approve "
        f"task=1234abcd packet={packet} -->"
    )
    calls: list[tuple[list[str], float | None]] = []

    def fake_run_gh(args: list[str], *, timeout_seconds: float | None = None) -> str:
        calls.append((args, timeout_seconds))
        if args == ["api", "repos/supertest-ai/supertest/pulls/1648"]:
            return json.dumps({"body": declaration})
        if args[:2] == ["api", "repos/supertest-ai/supertest/issues/1648/comments"]:
            return json.dumps(
                [
                    {
                        "user": {"login": "jkp"},
                        "author_association": "OWNER",
                        "created_at": "2026-09-14T10:00:00Z",
                        "body": authority,
                    }
                ]
            )
        raise AssertionError(args)

    monkeypatch.setattr(review, "run_gh", fake_run_gh)

    verification = review.verify_declared_pr_native_authority(
        "supertest-ai/supertest", 1648, head, timeout_seconds=60
    )

    assert verification.status == "valid"
    assert all(timeout == 60 for _, timeout in calls)


def test_classify_from_github_labeled_event_ignores_local_approval(github_data) -> None:
    github_data["repos/supertest-ai/supertest/issues/1648/comments"] = [
        {
            "user": {"login": "jkp"},
            "author_association": "COLLABORATOR",
            "created_at": "2026-05-15T10:00:00Z",
            "body": "\n".join(
                [
                    "<!-- review-workflow-local-summary -->",
                    "<!-- review-workflow-local-head: abc123 -->",
                    "<!-- review-workflow-local-verdict: approve -->",
                ]
            ),
        }
    ]

    decision = classify_review_from_github(
        "supertest-ai/supertest",
        1648,
        "abc123",
        event_action="labeled",
    )

    assert decision.mode == "ignored_event"


def test_base_sha_uses_review_commit_not_commit_timestamps() -> None:
    commits = (
        _commit("old date but newly reviewed", oid="reviewed", committed_at="2020-01-01T00:00:00Z"),
        _commit("new follow-up", oid="follow-up", committed_at="2020-01-02T00:00:00Z"),
    )
    reviews = (
        {
            "user": {"login": "github-actions"},
            "body": "Claude review verdict: approved.",
            "commit_id": "reviewed",
            "submitted_at": "2026-05-15T10:00:00Z",
        },
    )

    assert _base_sha_for_latest_review([], reviews, (), commits) == "reviewed"
    assert tuple(commit.oid for commit in _commits_after_base(commits, "reviewed")) == (
        "follow-up",
    )


def test_base_sha_can_fall_back_to_latest_inline_comment_commit() -> None:
    commits = (
        _commit("first", oid="first"),
        _commit("second", oid="second"),
    )
    inline_comments = [
        {"commit_id": "first", "created_at": "2026-05-15T09:00:00Z"},
        {"commit_id": "second", "created_at": "2026-05-15T10:00:00Z"},
    ]

    assert _base_sha_for_latest_review(inline_comments, (), (), commits) == "second"


def test_base_sha_reads_the_commit_an_inline_comment_was_written_against() -> None:
    """A surviving comment can point at the new head; its original commit identifies the reviewed code."""
    commits = (_commit("rebased", oid="rebased-head"),)
    inline_comments = [
        {
            "commit_id": "rebased-head",
            "original_commit_id": "pre-rebase",
            "created_at": "2026-05-15T09:00:00Z",
        }
    ]

    assert _base_sha_for_latest_review(inline_comments, (), (), commits) is None


def test_base_sha_maps_patch_equivalent_rebase_to_current_commit(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("patch-equivalent-rebase")
    repo.write("README.md", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "reviewed")
    repo.write("feature.txt", "one\n")
    old_first = repo.commit("feat: first")
    repo.write("feature.txt", "one\ntwo\n")
    old_reviewed_head = repo.commit("feat: second")

    repo.run("switch", "main")
    repo.write("main.txt", "upstream\n")
    repo.commit("upstream")
    repo.run("switch", "-c", "rebased")
    repo.run("cherry-pick", old_first)
    rebased_first = repo.run("rev-parse", "HEAD").stdout.strip()
    repo.run("cherry-pick", old_reviewed_head)
    rebased_reviewed_head = repo.run("rev-parse", "HEAD").stdout.strip()
    repo.write("review-fix.txt", "addressed\n")
    current_head = repo.commit("fix: address review")
    monkeypatch.chdir(repo.path)

    commits = (
        _commit("feat: first", oid=rebased_first),
        _commit("feat: second", oid=rebased_reviewed_head),
        _commit("fix: address review", oid=current_head),
    )
    reviews = (
        {
            "commit_id": old_reviewed_head,
            "submitted_at": "2026-09-03T10:00:00Z",
        },
    )

    base_sha = _base_sha_for_latest_review([], reviews, (), commits)

    assert base_sha == rebased_reviewed_head
    assert tuple(commit.oid for commit in _commits_after_base(commits, base_sha)) == (current_head,)

    pure_rebase_base = _base_sha_for_latest_review([], reviews, (), commits[:2])
    assert pure_rebase_base == rebased_reviewed_head
    approved = classify_review(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=1,
        latest_bot_verdict="approve",
        latest_bot_activity="2026-09-03T10:00:00Z",
        base_sha=pure_rebase_base,
        head_sha=rebased_reviewed_head,
        files=(),
    )
    changes_requested = classify_review(
        prior_bot_inline_comments=1,
        prior_bot_pr_comments=1,
        latest_bot_verdict="changes-requested",
        latest_bot_activity="2026-09-03T10:00:00Z",
        base_sha=pure_rebase_base,
        head_sha=rebased_reviewed_head,
        files=(),
    )
    assert approved.mode == "no_review"
    assert changes_requested.mode == "follow_up"
    assert changes_requested.review_intent == "implementation-convergence"


def test_base_sha_accepts_same_patch_shifted_by_new_base_lines(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("shifted-patch-location")
    base_contents = "a\nb\nc\nd\nenabled=false\ne\nf\ng\nh\n"
    repo.write("settings.conf", base_contents)
    repo.commit("base")

    repo.run("switch", "-c", "reviewed")
    repo.write("settings.conf", base_contents.replace("false", "true"))
    old_reviewed_head = repo.commit("feat: enable setting")

    repo.run("switch", "main")
    repo.write("settings.conf", f"upstream\n{base_contents}")
    repo.commit("upstream")
    repo.run("switch", "-c", "rebased")
    repo.run("cherry-pick", old_reviewed_head)
    rebased_head = repo.run("rev-parse", "HEAD").stdout.strip()
    monkeypatch.chdir(repo.path)

    reviews = (
        {
            "commit_id": old_reviewed_head,
            "submitted_at": "2026-09-03T10:00:00Z",
        },
    )

    assert (
        _base_sha_for_latest_review(
            [],
            reviews,
            (),
            (_commit("feat: enable setting", oid=rebased_head),),
        )
        == rebased_head
    )


def test_base_sha_rejects_patch_id_collision_at_different_location(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("patch-location-collision")
    repeated_section = "\n".join(
        (
            "section",
            "context-a",
            "context-b",
            "enabled=false",
            "context-c",
            "context-d",
            "section-end",
        )
    )
    base_contents = f"{repeated_section}\n\nseparator\n\n{repeated_section}\n"
    repo.write("settings.conf", base_contents)
    repo.commit("base")

    repo.run("switch", "-c", "reviewed")
    repo.write("settings.conf", base_contents.replace("enabled=false", "enabled=true", 1))
    old_reviewed_head = repo.commit("feat: enable first section")

    repo.run("switch", "main")
    repo.write("main.txt", "upstream\n")
    repo.commit("upstream")
    repo.run("switch", "-c", "rewritten")
    first_section, second_section = base_contents.split("\n\nseparator\n\n")
    rewritten_contents = "\n\nseparator\n\n".join(
        (first_section, second_section.replace("enabled=false", "enabled=true"))
    )
    repo.write("settings.conf", rewritten_contents)
    rewritten_head = repo.commit("feat: enable second section")
    monkeypatch.chdir(repo.path)

    # Both commits flip the same line in two identical sections, so their diffs
    # are byte-identical and only their hunk positions differ — which is exactly
    # what a patch-ID comparison cannot see. Replaying puts the edit back in the
    # first section, and that tree is not the one this branch holds.
    reviews = (
        {
            "commit_id": old_reviewed_head,
            "submitted_at": "2026-09-03T10:00:00Z",
        },
    )

    assert (
        _base_sha_for_latest_review(
            [],
            reviews,
            (),
            (_commit("feat: enable second section", oid=rewritten_head),),
        )
        is None
    )
    assert repo.run("status", "--porcelain").stdout == ""


def test_base_sha_fetches_orphaned_review_from_clean_checkout(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    remote = git_sandbox_factory.create("rebase-origin", bare=True)
    author = git_sandbox_factory.create("rebase-author")
    author.run("remote", "add", "origin", str(remote.path))
    author.write("README.md", "base\n")
    author.commit("base")
    author.run("push", "--set-upstream", "origin", "main")

    author.run("switch", "-c", "feature")
    author.write("feature.txt", "one\n")
    author.commit("feat: first")
    author.write("feature.txt", "one\ntwo\n")
    old_reviewed_head = author.commit("feat: second")
    author.run("push", "--set-upstream", "origin", "feature")
    author.run("push", "origin", f"{old_reviewed_head}:refs/review-history/reviewed")

    author.run("switch", "main")
    author.write("main.txt", "upstream\n")
    author.commit("upstream")
    author.run("push", "origin", "main")
    author.run("switch", "feature")
    author.run("rebase", "main")
    rebased_commits = author.run("rev-list", "--reverse", "main..feature").stdout.splitlines()
    author.write("review-fix.txt", "addressed\n")
    current_head = author.commit("fix: address review")
    author.run("push", "--force-with-lease", "origin", "feature")

    checkout = git_sandbox_factory.clone(remote, "rebase-checkout")
    checkout.run("fetch", "origin", "feature:refs/remotes/origin/feature")
    assert (
        checkout.run(
            "cat-file",
            "-e",
            f"{old_reviewed_head}^{{commit}}",
            check=False,
        ).returncode
        != 0
    )
    monkeypatch.chdir(checkout.path)
    current_commits = (
        _commit("feat: first", oid=rebased_commits[0]),
        _commit("feat: second", oid=rebased_commits[1]),
        _commit("fix: address review", oid=current_head),
    )
    reviews = (
        {
            "commit_id": old_reviewed_head,
            "submitted_at": "2026-09-03T10:00:00Z",
        },
    )

    base_sha = _base_sha_for_latest_review([], reviews, (), current_commits)

    assert base_sha == rebased_commits[1]
    assert checkout.run("cat-file", "-e", f"{old_reviewed_head}^{{commit}}").returncode == 0


def test_review_commit_fetch_timeout_fails_closed(monkeypatch: MonkeyPatch) -> None:
    from review_workflow import classify as review

    def timeout(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[1:3] == ["cat-file", "-e"]:
            return subprocess.CompletedProcess(args, 1, "", "missing")
        raise subprocess.TimeoutExpired(
            cmd="git fetch",
            timeout=1,
        )

    monkeypatch.setattr(review.subprocess, "run", timeout)

    assert review._ensure_review_commit_available("a" * 40) is False


def test_base_sha_recovers_an_anchor_across_a_non_utf8_diff(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Review recovery must preserve patch bytes that cannot be decoded as UTF-8."""
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("non-utf8-patch")
    repo.write("README.md", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "reviewed")
    repo.path.joinpath("legacy.txt").write_bytes(b"value=\xff\n")
    repo.run("add", "legacy.txt")
    old_reviewed_head = repo.commit("feat: preserve legacy bytes")

    repo.run("switch", "main")
    repo.write("main.txt", "upstream\n")
    repo.commit("upstream")
    repo.run("switch", "-c", "rebased")
    repo.run("cherry-pick", old_reviewed_head)
    rebased_head = repo.run("rev-parse", "HEAD").stdout.strip()
    monkeypatch.chdir(repo.path)

    reviews = (
        {
            "commit_id": old_reviewed_head,
            "submitted_at": "2026-09-03T10:00:00Z",
        },
    )

    assert (
        _base_sha_for_latest_review(
            [],
            reviews,
            (),
            (_commit("feat: preserve legacy bytes", oid=rebased_head),),
        )
        == rebased_head
    )


def test_base_sha_accepts_rebase_across_a_change_in_the_patch_context_window(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Changed context alters patch identity without changing the reviewed edit."""
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("context-window-rebase")
    base_contents = "".join(f"line-{number}\n" for number in range(1, 21))
    repo.write("settings.conf", base_contents)
    repo.commit("base")

    repo.run("switch", "-c", "reviewed")
    repo.write("settings.conf", base_contents.replace("line-12\n", "line-12-reviewed\n"))
    old_reviewed_head = repo.commit("feat: change line 12")

    repo.run("switch", "main")
    # Three lines away: far enough that the rebase merges without a conflict,
    # close enough that the reviewed hunk quotes it as context.
    repo.write("settings.conf", base_contents.replace("line-9\n", "line-9-upstream\n"))
    repo.commit("upstream: change line 9")
    repo.run("switch", "-c", "rebased")
    repo.run("cherry-pick", old_reviewed_head)
    rebased_head = repo.run("rev-parse", "HEAD").stdout.strip()
    monkeypatch.chdir(repo.path)

    reviews = (
        {
            "commit_id": old_reviewed_head,
            "submitted_at": "2026-09-03T10:00:00Z",
        },
    )

    assert (
        _base_sha_for_latest_review(
            [],
            reviews,
            (),
            (_commit("feat: change line 12", oid=rebased_head),),
        )
        == rebased_head
    )


def test_base_sha_rejects_a_rebase_that_resurrected_a_reverted_change(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """The review covers the final tree, not an intermediate commit that still contained the debug file."""
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("resurrected-reverted-change")
    repo.write("README.md", "base\n")
    repo.write("shared.txt", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "reviewed")
    repo.write("debug.txt", "temporary probe\n")
    old_first = repo.commit("feat: add a debug probe")
    repo.path.joinpath("debug.txt").unlink()
    repo.run("add", "-u")
    repo.write("shared.txt", "reviewed\n")
    old_reviewed_head = repo.commit("feat: drop the probe and edit shared")

    repo.run("switch", "main")
    repo.write("shared.txt", "upstream\n")
    repo.commit("upstream: edit the same line")
    repo.run("switch", "-c", "rebased")
    repo.run("cherry-pick", old_first)
    rebased_first = repo.run("rev-parse", "HEAD").stdout.strip()
    # The second commit conflicted on shared.txt, and the resolution kept the
    # probe the reviewed series had deleted.
    repo.write("shared.txt", "upstream\nreviewed\n")
    rebased_head = repo.commit("feat: drop the probe and edit shared")
    assert repo.path.joinpath("debug.txt").exists()
    monkeypatch.chdir(repo.path)

    reviews = (
        {
            "commit_id": old_reviewed_head,
            "submitted_at": "2026-09-03T10:00:00Z",
        },
    )
    current_commits = (
        _commit("feat: add a debug probe", oid=rebased_first),
        _commit("feat: drop the probe and edit shared", oid=rebased_head),
    )

    assert _base_sha_for_latest_review([], reviews, (), current_commits) is None


def test_base_sha_rejects_a_branch_that_dropped_a_reviewed_commit(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """A shorter series cannot inherit approval by matching only a prefix of the reviewed history."""
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("dropped-reviewed-commit")
    repo.write("README.md", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "reviewed")
    repo.write("first.txt", "first\n")
    old_first = repo.commit("feat: first")
    repo.write("second.txt", "second\n")
    old_reviewed_head = repo.commit("feat: second")

    repo.run("switch", "main")
    repo.write("main.txt", "upstream\n")
    repo.commit("upstream")
    repo.run("switch", "-c", "rebased")
    # "feat: second" was dropped during the rebase; only the first survives.
    repo.run("cherry-pick", old_first)
    rebased_first = repo.run("rev-parse", "HEAD").stdout.strip()
    monkeypatch.chdir(repo.path)

    reviews = (
        {
            "commit_id": old_reviewed_head,
            "submitted_at": "2026-09-03T10:00:00Z",
        },
    )

    assert (
        _base_sha_for_latest_review(
            [],
            reviews,
            (),
            (_commit("feat: first", oid=rebased_first),),
        )
        is None
    )


def test_base_sha_rejects_whitespace_changed_rebase(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("whitespace-changed-rebase")
    repo.write("example.py", "def value():\n    return 1\n")
    repo.commit("base")

    repo.run("switch", "-c", "reviewed")
    repo.write("example.py", "def value():\n    return 2\n")
    old_reviewed_head = repo.commit("feat: change value")

    repo.run("switch", "main")
    repo.write("main.txt", "upstream\n")
    repo.commit("upstream")
    repo.run("switch", "-c", "rewritten")
    repo.write("example.py", "def value():\n        return 2\n")
    rewritten_head = repo.commit("feat: change value")
    monkeypatch.chdir(repo.path)

    reviews = (
        {
            "commit_id": old_reviewed_head,
            "submitted_at": "2026-09-03T10:00:00Z",
        },
    )

    assert (
        _base_sha_for_latest_review(
            [],
            reviews,
            (),
            (_commit("feat: change value", oid=rewritten_head),),
        )
        is None
    )


def test_base_sha_rejects_reordered_patch_series(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("reordered-rebase")
    repo.write("README.md", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "reviewed")
    repo.write("first.txt", "first\n")
    old_first = repo.commit("feat: first")
    repo.write("second.txt", "second\n")
    old_reviewed_head = repo.commit("feat: second")

    repo.run("switch", "main")
    repo.write("main.txt", "upstream\n")
    repo.commit("upstream")
    repo.run("switch", "-c", "reordered")
    repo.run("cherry-pick", old_reviewed_head)
    reordered_first = repo.run("rev-parse", "HEAD").stdout.strip()
    repo.run("cherry-pick", old_first)
    reordered_head = repo.run("rev-parse", "HEAD").stdout.strip()
    monkeypatch.chdir(repo.path)

    reviews = (
        {
            "commit_id": old_reviewed_head,
            "submitted_at": "2026-09-03T10:00:00Z",
        },
    )
    current_commits = (
        _commit("feat: second", oid=reordered_first),
        _commit("feat: first", oid=reordered_head),
    )

    assert _base_sha_for_latest_review([], reviews, (), current_commits) is None


def test_base_sha_can_use_latest_claude_approval_status() -> None:
    commits = (
        _commit("first", oid="first"),
        _commit("second", oid="second"),
    )
    statuses = (
        {
            "sha": "first",
            "context": "Review / verdict",
            "state": "success",
            "created_at": "2026-05-15T09:00:00Z",
        },
        {
            "sha": "second",
            "context": "Review / verdict",
            "state": "success",
            "created_at": "2026-05-15T10:00:00Z",
        },
    )

    assert _base_sha_for_latest_review([], (), statuses, commits) == "second"


def test_collected_claude_approval_statuses_include_commit_sha(monkeypatch) -> None:
    from review_workflow import classify as review

    commits = (_commit("reviewed", oid="reviewed"),)

    monkeypatch.setattr(
        review,
        "_gh_json",
        lambda args: [
            {
                "context": "Review / verdict",
                "state": "success",
                "created_at": "2026-05-15T10:00:00Z",
            }
        ],
    )

    assert review._pull_claude_approval_statuses("supertest-ai/supertest", commits) == (
        {
            "context": "Review / verdict",
            "state": "success",
            "created_at": "2026-05-15T10:00:00Z",
            "sha": "reviewed",
        },
    )


def test_commit_message_title_handles_empty_messages() -> None:
    assert _commit_message_title("") == ""
    assert _commit_message_title("first\n\nbody") == "first"


def test_message_has_hint_matches_multi_word_substrings() -> None:
    assert _message_has_hint("Merge main before review", ("merge main",))
    assert not _message_has_hint("merge the main branch", ("merge main",))


def test_message_has_hint_matches_single_word_tokens_not_substrings() -> None:
    assert _message_has_hint("fix the review issue", ("fix",))
    assert not _message_has_hint("refixing the review issue", ("fix",))


def test_anchor_recovers_an_amended_head_when_the_base_did_not_move(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """An unchanged base lets the caller compare complete trees without hiding amended content."""
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("amended-head")
    repo.write("README.md", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "feature")
    repo.write("feature.py", "def value():\n    return 1\n")
    reviewed_head = repo.commit("feat: add value")
    repo.write("feature.py", "def value():\n    return 2\n")
    repo.run("add", "-u")
    repo.run("commit", "--amend", "--no-edit")
    amended_head = repo.run("rev-parse", "HEAD").stdout.strip()
    monkeypatch.chdir(repo.path)

    commits = (_commit("feat: add value", oid=amended_head),)

    assert resolve_review_anchor(
        reviewed_head, commits, allow_orphaned_anchor=True
    ) == ReviewAnchor(sha=reviewed_head, in_history=False, established_by_replay=False)


def test_anchor_refuses_an_orphaned_head_unless_the_caller_opts_in(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """Callers that locate anchors only in the commit list cannot safely diff an orphaned anchor."""
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("amended-head-default")
    repo.write("README.md", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "feature")
    repo.write("feature.py", "value = 1\n")
    reviewed_head = repo.commit("feat: add value")
    repo.write("feature.py", "value = 2\n")
    repo.run("add", "-u")
    repo.run("commit", "--amend", "--no-edit")
    amended_head = repo.run("rev-parse", "HEAD").stdout.strip()
    monkeypatch.chdir(repo.path)

    commits = (_commit("feat: add value", oid=amended_head),)

    assert resolve_review_anchor(reviewed_head, commits) is None


def test_anchor_refuses_an_orphan_whose_base_moved(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """Diffing against the orphan would attribute upstream changes to the author."""
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("rebased-and-amended")
    repo.write("README.md", "base\n")
    repo.write("shared.txt", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "feature")
    repo.write("feature.py", "value = 1\n")
    reviewed_head = repo.commit("feat: add value")

    repo.run("switch", "main")
    repo.write("shared.txt", "upstream\n")
    repo.commit("upstream")
    repo.run("switch", "-c", "rebased")
    repo.write("feature.py", "value = 2\n")
    repo.run("add", "feature.py")
    rebased_head = repo.commit("feat: add value")
    monkeypatch.chdir(repo.path)

    commits = (_commit("feat: add value", oid=rebased_head),)

    assert resolve_review_anchor(reviewed_head, commits, allow_orphaned_anchor=True) is None


def test_anchor_recovers_an_amend_under_an_untouched_earlier_commit(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("amended-tip")
    repo.write("README.md", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "feature")
    repo.write("first.py", "first = 1\n")
    first = repo.commit("feat: first")
    repo.write("second.py", "second = 1\n")
    reviewed_head = repo.commit("feat: second")
    repo.write("second.py", "second = 2\n")
    repo.run("add", "-u")
    repo.run("commit", "--amend", "--no-edit")
    amended_head = repo.run("rev-parse", "HEAD").stdout.strip()
    monkeypatch.chdir(repo.path)

    commits = (
        _commit("feat: first", oid=first),
        _commit("feat: second", oid=amended_head),
    )

    assert resolve_review_anchor(
        reviewed_head, commits, allow_orphaned_anchor=True
    ) == ReviewAnchor(sha=reviewed_head, in_history=False, established_by_replay=False)


def test_base_sha_replays_a_branch_that_opens_with_an_empty_commit(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("empty-opening-commit")
    repo.write("README.md", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "reviewed")
    repo.run("commit", "--allow-empty", "-m", "chore: open the branch")
    repo.write("feature.py", "value = 1\n")
    old_reviewed_head = repo.commit("feat: add value")

    repo.run("switch", "main")
    repo.write("upstream.txt", "upstream\n")
    repo.commit("upstream")
    repo.run("switch", "-c", "rebased")
    old_empty = repo.run("rev-parse", "reviewed~1").stdout.strip()
    repo.run("cherry-pick", "--allow-empty", old_empty)
    rebased_empty = repo.run("rev-parse", "HEAD").stdout.strip()
    repo.run("cherry-pick", old_reviewed_head)
    rebased_head = repo.run("rev-parse", "HEAD").stdout.strip()
    monkeypatch.chdir(repo.path)

    reviews = (
        {
            "commit_id": old_reviewed_head,
            "submitted_at": "2026-09-03T10:00:00Z",
        },
    )
    current_commits = (
        _commit("chore: open the branch", oid=rebased_empty),
        _commit("feat: add value", oid=rebased_head),
    )

    assert _base_sha_for_latest_review([], reviews, (), current_commits) == rebased_head


def test_base_sha_rejects_an_empty_commit_paired_with_real_work(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """An empty reviewed commit cannot approve newly added content."""
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("empty-paired-with-work")
    repo.write("README.md", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "reviewed")
    repo.run("commit", "--allow-empty", "-m", "chore: open the branch")
    old_reviewed_head = repo.run("rev-parse", "HEAD").stdout.strip()

    repo.run("switch", "main")
    repo.write("upstream.txt", "upstream\n")
    repo.commit("upstream")
    repo.run("switch", "-c", "rewritten")
    # The empty commit came back carrying work nobody reviewed.
    repo.write("smuggled.py", "value = 1\n")
    rewritten_head = repo.commit("chore: open the branch")
    monkeypatch.chdir(repo.path)

    reviews = (
        {
            "commit_id": old_reviewed_head,
            "submitted_at": "2026-09-03T10:00:00Z",
        },
    )

    assert (
        _base_sha_for_latest_review(
            [],
            reviews,
            (),
            (_commit("chore: open the branch", oid=rewritten_head),),
        )
        is None
    )


def test_empty_commit_detection_separates_the_shapes_that_yield_no_patch(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """An absent patch can mean an empty commit or a merge that changed the reviewed tree."""
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    from review_workflow import classify as review

    repo = git_sandbox_factory.create("empty-commit-detection")
    repo.write("README.md", "base\n")
    root = repo.commit("base")

    repo.run("switch", "-c", "side")
    repo.write("side.py", "side = 1\n")
    repo.commit("feat: side work")

    repo.run("switch", "main")
    repo.write("feature.py", "value = 1\n")
    ordinary = repo.commit("feat: add value")
    repo.run("commit", "--allow-empty", "-m", "chore: open the branch")
    empty = repo.run("rev-parse", "HEAD").stdout.strip()
    repo.run("merge", "--no-ff", "-m", "merge: bring in side", "side")
    merge = repo.run("rev-parse", "HEAD").stdout.strip()
    repo.run("switch", "-c", "ours-merge", ordinary)
    repo.run("merge", "--no-ff", "-s", "ours", "-m", "merge: keep ours", "side")
    ours_merge = repo.run("rev-parse", "HEAD").stdout.strip()
    monkeypatch.chdir(repo.path)

    assert review._is_empty_commit(empty) is True
    # Carries what it merged, so it is not a no-op however absent its patch is.
    assert review._is_empty_commit(merge) is False
    # Tree identical to its first parent, and still not a no-op: the series
    # being replayed carries its side parent's commits, which were applied on
    # the way here. Skipping this would leave their content in the index while
    # the reviewed head never held it.
    assert review._is_empty_commit(ours_merge) is False
    assert review._is_empty_commit(ordinary) is False
    # No parent to be unchanged against.
    assert review._is_empty_commit(root) is False


def test_base_sha_rejects_a_merge_that_dropped_what_the_replay_applied(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """Skipping the merge would retain side-branch content that the reviewed tree excluded."""
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    repo = git_sandbox_factory.create("merge-dropped-side")
    repo.write("README.md", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "side")
    repo.write("side.py", "side = 1\n")
    repo.commit("feat: side work")

    repo.run("switch", "main")
    repo.run("switch", "-c", "reviewed")
    repo.write("feature.py", "value = 1\n")
    repo.commit("feat: add value")
    # `-s ours` keeps the first parent's tree: the reviewed head ships no side.py.
    repo.run("merge", "--no-ff", "-s", "ours", "-m", "merge: bring in side", "side")
    old_reviewed_head = repo.run("rev-parse", "HEAD").stdout.strip()
    assert "side.py" not in repo.run("ls-tree", "--name-only", old_reviewed_head).stdout

    repo.run("switch", "main")
    repo.write("upstream.txt", "upstream\n")
    repo.commit("upstream")
    repo.run("switch", "-c", "rewritten")
    # Flattened linear rewrite that KEEPS the side change the merge dropped,
    # shaped to line up with the three commits the replay walks.
    repo.write("side.py", "side = 1\n")
    rewritten_side = repo.commit("feat: side work")
    repo.write("feature.py", "value = 1\n")
    rewritten_value = repo.commit("feat: add value")
    repo.run("commit", "--allow-empty", "-m", "chore: open the branch")
    rewritten_head = repo.run("rev-parse", "HEAD").stdout.strip()
    monkeypatch.chdir(repo.path)

    reviews = (
        {
            "commit_id": old_reviewed_head,
            "submitted_at": "2026-09-03T10:00:00Z",
        },
    )
    current_commits = (
        _commit("feat: side work", oid=rewritten_side),
        _commit("feat: add value", oid=rewritten_value),
        _commit("chore: open the branch", oid=rewritten_head),
    )

    assert _base_sha_for_latest_review([], reviews, (), current_commits) is None
