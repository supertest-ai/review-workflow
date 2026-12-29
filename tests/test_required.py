from __future__ import annotations

from types import SimpleNamespace

import pytest
from conftest import review_decision
from review_workflow import required


@pytest.fixture(autouse=True)
def _ordinary_pr_has_no_native_authority(monkeypatch) -> None:
    monkeypatch.setattr(
        required,
        "verify_declared_pr_native_authority",
        lambda repository, pr_number, head_sha, **kwargs: SimpleNamespace(
            status="absent", reason="required packet declaration is absent"
        ),
    )


def _review(*, state: str, body: str, commit_id: str = "head") -> dict[str, object]:
    return {
        "user": {"login": "github-actions"},
        "state": state,
        "body": body,
        "commit_id": commit_id,
    }


@pytest.mark.parametrize(
    ("reviews", "expected"),
    [
        ([_review(state="COMMENTED", body=required.APPROVED_REVIEW_BODY)], "approve"),
        (
            [_review(state="CHANGES_REQUESTED", body=required.CHANGES_REQUESTED_REVIEW_BODY)],
            "changes-requested",
        ),
        ([_review(state="COMMENTED", body=required.APPROVED_REVIEW_BODY, commit_id="old")], None),
        ([_review(state="CHANGES_REQUESTED", body="An unrelated review.")], None),
        (
            [
                {
                    **_review(state="COMMENTED", body=required.APPROVED_REVIEW_BODY),
                    "user": {"login": "jkp"},
                }
            ],
            None,
        ),
        (
            [
                _review(state="COMMENTED", body=required.APPROVED_REVIEW_BODY),
                _review(state="CHANGES_REQUESTED", body=required.CHANGES_REQUESTED_REVIEW_BODY),
            ],
            "changes-requested",
        ),
        (
            [
                _review(state="CHANGES_REQUESTED", body=required.CHANGES_REQUESTED_REVIEW_BODY),
                _review(state="COMMENTED", body=required.APPROVED_REVIEW_BODY),
            ],
            "approve",
        ),
    ],
)
def test_only_the_latest_bot_verdict_for_this_head_is_usable(reviews, expected) -> None:
    assert required.review_verdict_for_head(reviews, "head") == expected


@pytest.mark.parametrize(
    ("state", "body", "expected"),
    [
        ("COMMENTED", required.APPROVED_REVIEW_BODY, "pass"),
        ("CHANGES_REQUESTED", required.CHANGES_REQUESTED_REVIEW_BODY, "fail"),
    ],
)
def test_current_head_review_decides_the_gate_without_classifying(
    monkeypatch, state, body, expected
) -> None:
    monkeypatch.setattr(
        required, "list_reviews", lambda *args, **kwargs: [_review(state=state, body=body)]
    )

    def unexpected_classification(*args: object, **kwargs: object) -> None:
        pytest.fail("A current-head review must decide before classification")

    monkeypatch.setattr(required, "classify_review", unexpected_classification)

    assert required.evaluate("supertest-ai/supertest", "1558", "head").status == expected


def test_evaluate_passes_when_classifier_says_no_review(monkeypatch) -> None:
    monkeypatch.setattr(
        required,
        "list_reviews",
        lambda repository, pr_number, timeout_seconds=None: [],
    )
    monkeypatch.setattr(
        required,
        "list_commit_statuses",
        lambda repository, head_sha, timeout_seconds=None: [],
    )
    monkeypatch.setattr(
        required,
        "classify_review",
        lambda repository, pr_number, head_sha: review_decision(
            "no_review", reason="latest bot review approved this head"
        ),
    )

    result = required.evaluate("supertest-ai/supertest", "1558", "head")

    assert result.status == "pass"


def test_evaluate_passes_on_exact_pr_native_authority(monkeypatch) -> None:
    authority_calls: list[dict[str, object]] = []

    def verify_authority(
        repository: str, pr_number: int, head_sha: str, **kwargs: object
    ) -> SimpleNamespace:
        authority_calls.append({"repository": repository})
        return SimpleNamespace(status="valid", reason="exact PR-native local-review authority")

    monkeypatch.setattr(required, "list_reviews", lambda *args, **kwargs: [])
    monkeypatch.setattr(required, "list_commit_statuses", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        required,
        "verify_declared_pr_native_authority",
        verify_authority,
    )
    monkeypatch.setattr(
        required,
        "classify_review",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("classifier should not run after exact authority")
        ),
    )

    result = required.evaluate("supertest-ai/supertest", "1648", "head")

    assert result.status == "pass"
    assert authority_calls == [{"repository": "supertest-ai/supertest"}]


def test_evaluate_fails_on_invalid_declared_pr_native_authority(monkeypatch) -> None:
    monkeypatch.setattr(required, "list_reviews", lambda *args, **kwargs: [])
    monkeypatch.setattr(required, "list_commit_statuses", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        required,
        "verify_declared_pr_native_authority",
        lambda repository, pr_number, head_sha, **kwargs: SimpleNamespace(
            status="invalid", reason="PR-native authority mismatch"
        ),
    )

    result = required.evaluate("supertest-ai/supertest", "1648", "head")

    assert result.status == "fail"
    assert "mismatch" in result.reason


def test_evaluate_passes_when_current_head_has_approval_status(monkeypatch) -> None:
    monkeypatch.setattr(
        required,
        "list_reviews",
        lambda repository, pr_number, timeout_seconds=None: [],
    )
    monkeypatch.setattr(
        required,
        "list_commit_statuses",
        lambda repository, head_sha, timeout_seconds=None: [
            {
                "context": required.APPROVED_STATUS_CONTEXT,
                "state": "success",
                "created_at": "2026-05-16T10:00:00Z",
            }
        ],
    )
    monkeypatch.setattr(
        required,
        "classify_review",
        lambda repository, pr_number, head_sha: (_ for _ in ()).throw(
            AssertionError("classifier should not run after an approval status")
        ),
    )

    result = required.evaluate("supertest-ai/supertest", "1558", "head")

    assert result.status == "pass"


def test_approval_status_exists_rejects_latest_non_success_status() -> None:
    assert not required.approval_status_exists(
        [
            {
                "context": required.APPROVED_STATUS_CONTEXT,
                "state": "success",
                "created_at": "2026-05-16T10:00:00Z",
            },
            {
                "context": required.APPROVED_STATUS_CONTEXT,
                "state": "failure",
                "created_at": "2026-05-16T10:01:00Z",
            },
        ]
    )


def test_evaluate_waits_on_ignored_label_event(monkeypatch) -> None:
    monkeypatch.setattr(
        required,
        "list_reviews",
        lambda repository, pr_number, timeout_seconds=None: [],
    )
    monkeypatch.setattr(
        required,
        "list_commit_statuses",
        lambda repository, head_sha, timeout_seconds=None: [],
    )
    monkeypatch.setattr(
        required,
        "classify_review",
        lambda repository, pr_number, head_sha: review_decision(
            "ignored_event", reason="unrelated label-only PR event ignored"
        ),
    )

    result = required.evaluate("supertest-ai/supertest", "1558", "head")

    assert result.status == "wait"
