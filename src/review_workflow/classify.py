from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, cast

from review_workflow import required_marker
from review_workflow.contract import LOCAL_APPROVAL_STATUS_CONTEXT, run_gh
from review_workflow.git_environment import clean_git_env
from review_workflow.local_markers import (
    LOCAL_HEAD_MARKER,
    LOCAL_RUN_MARKER,
    LOCAL_SUMMARY_MARKER,
    LOCAL_VERDICT_MARKER,
)

# routing imports pydantic, and CI's PR-native authority check imports this
# module from the trusted base with a bare python3 that has none
# (scripts/ci-review-cache-recovery.sh), so the routing imports stay deferred.
if TYPE_CHECKING:
    from review_workflow.routing import LocalConvergenceRouting, RoutingRule

ReviewMode = Literal["first", "follow_up", "escalated", "no_review", "ignored_event"]
ReviewIntent = Literal["implementation-discovery", "implementation-convergence"]
"""The reason a review runs, either discovering findings on a fresh head or converging on a fix."""
ReviewVerdict = Literal["approve", "changes-requested"]
AuthorityStatus = Literal["absent", "valid", "invalid"]

LARGE_DIFF_CHANGED_LINES = 20_000
FORCED_FULL_REVIEW_REASON = "full review forced by workflow dispatch input"
BOT_LOGINS = {"github-actions", "github-actions[bot]"}
REVIEW_VERDICT_STATUS_CONTEXT = "Review / verdict"
REVIEW_APPROVAL_STATUS_CONTEXTS = {
    REVIEW_VERDICT_STATUS_CONTEXT,
    LOCAL_APPROVAL_STATUS_CONTEXT,
}
TRUSTED_LOCAL_REVIEW_AUTHOR_ASSOCIATIONS = {"COLLABORATOR", "MEMBER", "OWNER"}
LOCAL_HEAD_RE = re.compile(rf"<!--\s*{re.escape(LOCAL_HEAD_MARKER)}:\s*([0-9a-fA-F]+)\s*-->")
LOCAL_VERDICT_RE = re.compile(
    rf"<!--\s*{re.escape(LOCAL_VERDICT_MARKER)}:\s*(approve|changes-requested)\s*-->"
)
FULL_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
PR_NATIVE_AUTHORITY_PREFIX = "<!-- review-workflow-pr-native-authority:v1 "
PR_NATIVE_AUTHORITY_RE = re.compile(
    r"^[ \t]*<!-- review-workflow-pr-native-authority:v1 "
    r"repo=([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+) pr=([1-9][0-9]*) "
    r"head=([a-f0-9]{40}) base=([a-f0-9]{40}) policy=(default|full) "
    r"verdict=(approve|changes-requested) task=([a-f0-9]{8}) "
    r"packet=([a-f0-9]{64}) -->[ \t]*$",
    re.MULTILINE,
)
REVIEW_COMMIT_FETCH_TIMEOUT_SECONDS = 30

FOLLOW_UP_HINTS: tuple[str, ...] = (
    "address",
    "fix",
    "fixup",
    "format",
    "lint",
    "merge main",
    "remove unused",
    "review",
    "ruff",
    "test fix",
    "ty",
)

MECHANICAL_CHANGE_HINTS: tuple[str, ...] = (
    "format",
    "lint",
    "prettier",
    "ruff",
)

ESCALATION_HINTS: tuple[str, ...] = (
    "add",
    "api",
    "architecture",
    "contract",
    "feat",
    "implement",
    "introduce",
    "migrate",
    "new",
    "pydantic",
    "redesign",
    "refactor",
    "rework",
    "schema",
)


@dataclass(frozen=True)
class ReviewChangedFile:
    filename: str
    status: str
    additions: int = 0
    deletions: int = 0


@dataclass(frozen=True)
class ReviewCommit:
    oid: str
    message: str
    committed_at: str


@dataclass(frozen=True)
class LocalReview:
    """The newest trusted local review comment for a head."""

    verdict: ReviewVerdict
    head_sha: str
    created_at: str


@dataclass(frozen=True)
class AuthorityCandidateMetadata:
    comment_id: str
    actor_login: str
    normalized_association: str
    timestamp: str
    marker_presence: bool
    input_shape: str


@dataclass(frozen=True)
class AuthorityVerification:
    """Whether the original PR carries exact authenticated local-review authority."""

    status: AuthorityStatus
    reason: str
    candidates: tuple[AuthorityCandidateMetadata, ...] = ()


@dataclass(frozen=True)
class ReviewDecision:
    mode: ReviewMode
    reason: str
    specialists: tuple[str, ...]
    prior_bot_inline_comments: int
    prior_bot_pr_comments: int
    latest_bot_verdict: ReviewVerdict | None
    latest_bot_activity: str | None
    base_sha: str | None
    head_sha: str
    files: tuple[ReviewChangedFile, ...]
    commits_since_review: tuple[ReviewCommit, ...]
    compare_capped: bool = False
    review_intent: ReviewIntent | None = None

    def __post_init__(self) -> None:
        if self.review_intent is None:
            object.__setattr__(self, "review_intent", _review_intent(self.mode, self.reason))

    @property
    def new_files(self) -> tuple[ReviewChangedFile, ...]:
        return tuple(file for file in self.files if file.status == "added")

    @property
    def new_code_files(self) -> tuple[ReviewChangedFile, ...]:
        return tuple(file for file in self.new_files if not is_test_file(file.filename))

    @property
    def test_only_change(self) -> bool:
        return bool(self.files) and all(is_test_file(file.filename) for file in self.files)

    @property
    def production_additions(self) -> int:
        return sum(file.additions for file in self.files if not is_test_file(file.filename))

    @property
    def additions(self) -> int:
        return sum(file.additions for file in self.files)

    @property
    def deletions(self) -> int:
        return sum(file.deletions for file in self.files)

    @property
    def changed_lines(self) -> int:
        return self.additions + self.deletions


def is_test_file(path: str) -> bool:
    normalized = path.replace("\\", "/")
    name = normalized.rsplit("/", 1)[-1]
    parts = normalized.split("/")
    return (
        "tests" in parts
        or "test" in parts
        or normalized.endswith((".feature", ".spec.ts", ".spec.tsx", ".test.ts", ".test.tsx"))
        or name.startswith("test_")
        or name.endswith("_test.py")
        or "/fixtures/" in normalized
        or "/__fixtures__/" in normalized
        or "/__snapshots__/" in normalized
    )


def classify_review(
    *,
    prior_bot_inline_comments: int,
    prior_bot_pr_comments: int,
    latest_bot_activity: str | None,
    base_sha: str | None,
    head_sha: str,
    files: tuple[ReviewChangedFile, ...],
    latest_bot_verdict: ReviewVerdict | None = None,
    commits_since_review: tuple[ReviewCommit, ...] = (),
    compare_capped: bool = False,
    force_full: bool = False,
    ignored_label_event: bool = False,
    routing: LocalConvergenceRouting | None = None,
) -> ReviewDecision:
    full_specialists = _full_specialists_for_files(files, routing)
    if force_full:
        return _decision(
            "escalated",
            FORCED_FULL_REVIEW_REASON,
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
            specialists=full_specialists,
        )

    if ignored_label_event:
        return _decision(
            "ignored_event",
            "unrelated label-only PR event ignored by Claude review",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
        )

    prior_reviews = prior_bot_inline_comments > 0 or prior_bot_pr_comments > 0
    if not prior_reviews:
        return _decision(
            "first",
            "no prior bot review found",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
            specialists=full_specialists,
        )

    if base_sha is None:
        return _decision(
            "escalated",
            "prior bot review exists but no reviewed commit anchor could be found",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
            specialists=full_specialists,
        )

    if compare_capped:
        return _decision(
            "escalated",
            "compare API returned 300 files, which may be capped; escalating conservatively",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
            specialists=full_specialists,
        )

    changed_lines = sum(file.additions + file.deletions for file in files)
    if changed_lines >= LARGE_DIFF_CHANGED_LINES:
        return _decision(
            "escalated",
            f"{changed_lines} changed lines reaches GitHub's large-diff threshold; "
            "running full specialist review",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
            specialists=full_specialists,
        )

    additions = sum(file.additions for file in files)
    production_additions = sum(file.additions for file in files if not is_test_file(file.filename))
    new_code_files = tuple(
        file for file in files if file.status == "added" and not is_test_file(file.filename)
    )

    if not files:
        if latest_bot_verdict == "approve":
            return _decision(
                "no_review",
                "latest bot review approved this head and no file changes were found since",
                prior_bot_inline_comments,
                prior_bot_pr_comments,
                latest_bot_verdict,
                latest_bot_activity,
                base_sha,
                head_sha,
                files,
                commits_since_review,
                compare_capped,
            )
        return _decision(
            "follow_up",
            "no file changes since prior review",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
            specialists=full_specialists,
        )

    if additions == 0:
        return _decision(
            "follow_up",
            "only deletions since prior review",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
            specialists=full_specialists,
        )

    if new_code_files:
        names = ", ".join(file.filename for file in new_code_files[:5])
        return _decision(
            "escalated",
            f"new production files added since prior review: {names}",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
            specialists=full_specialists,
        )

    if files and all(is_test_file(file.filename) for file in files):
        return _decision(
            "follow_up",
            "only test files changed since prior review",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
        )

    if production_additions >= 200:
        return _decision(
            "escalated",
            f"{production_additions} production additions since prior review",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
            specialists=full_specialists,
        )

    messages = [commit.message for commit in commits_since_review]
    if messages and any(_message_has_hint(message, ESCALATION_HINTS) for message in messages):
        return _decision(
            "escalated",
            "commit messages since prior review suggest new feature, refactor, schema, or API work",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
            specialists=full_specialists,
        )

    if latest_bot_verdict == "approve" and len(files) <= 3 and production_additions <= 20:
        return _decision(
            "follow_up",
            "latest bot review approved the baseline and only tiny in-place "
            "changes were found since",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
        )

    if not messages or all(_message_has_hint(message, FOLLOW_UP_HINTS) for message in messages):
        return _decision(
            "follow_up",
            "small in-place changes since prior review with targeted-fix commit messages",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
        )

    return _decision(
        "escalated",
        "small in-place changes but commit intent was ambiguous; escalating conservatively",
        prior_bot_inline_comments,
        prior_bot_pr_comments,
        latest_bot_verdict,
        latest_bot_activity,
        base_sha,
        head_sha,
        files,
        commits_since_review,
        compare_capped,
        specialists=full_specialists,
    )


def classify_local_convergence(
    *,
    prior_bot_inline_comments: int,
    prior_bot_pr_comments: int,
    latest_bot_activity: str | None,
    base_sha: str,
    head_sha: str,
    files: tuple[ReviewChangedFile, ...],
    latest_bot_verdict: ReviewVerdict | None = None,
    commits_since_review: tuple[ReviewCommit, ...] = (),
    compare_capped: bool = False,
    routing: LocalConvergenceRouting | None = None,
    anchor_in_history: bool = True,
) -> ReviewDecision:
    """Classify a local review-loop continuation from a prior local review.

    :param anchor_in_history: whether the anchor is a commit this branch still
        contains. It is not after an amend, and then the commit subjects are
        not evidence about the delta: :code:`git commit --amend` keeps the
        subject of the commit being rewritten, so a message describing the
        reviewed work is retained by a commit whose new content nobody has
        read. Message-based suppression is withheld in that case.
    """

    from review_workflow.routing import LocalConvergenceRouting

    routing = routing or LocalConvergenceRouting()
    full_specialists = _full_specialists_for_files(files, routing)
    paths = tuple(file.filename for file in files)
    matched_rules = routing.matching_rules(paths)
    messages = [commit.message for commit in commits_since_review]
    if not files and not commits_since_review:
        # Reachable only for an anchor the replay proved equal to the head: the
        # planner refuses an unproven one, so an empty delta here means the
        # branch carries exactly the content the prior review read.
        return _decision(
            "no_review",
            f"local review loop continuing from prior local review at {base_sha[:12]}; "
            "the head carries the reviewed content unchanged",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
        )
    if compare_capped:
        return _decision(
            "escalated",
            f"local review loop continuing from prior local review at {base_sha[:12]}; "
            "compare was capped, so running full specialist review",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
            specialists=full_specialists,
        )

    no_review_rule = _no_review_rule(matched_rules)
    if no_review_rule is not None:
        return _decision(
            "no_review",
            f"local review loop continuing from prior local review at {base_sha[:12]}; "
            f"matched no-review routing rule: {no_review_rule.name}",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
        )

    full_reason = _local_convergence_full_review_reason(
        files=files,
        compare_capped=compare_capped,
        routing=routing,
        matched_rules=matched_rules,
    )
    if full_reason is not None:
        return _decision(
            "escalated",
            f"local review loop continuing from prior local review at {base_sha[:12]}; "
            f"{full_reason}",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
            specialists=full_specialists,
        )

    if (
        messages
        and anchor_in_history
        and all(_message_has_hint(message, MECHANICAL_CHANGE_HINTS) for message in messages)
        and not _has_new_production_files(files)
    ):
        return _decision(
            "no_review",
            f"local review loop continuing from prior local review at {base_sha[:12]}; "
            "only mechanical formatting/lint commits changed the head",
            prior_bot_inline_comments,
            prior_bot_pr_comments,
            latest_bot_verdict,
            latest_bot_activity,
            base_sha,
            head_sha,
            files,
            commits_since_review,
            compare_capped,
        )

    specialists = _local_convergence_specialists(
        files=files,
        routing=routing,
        matched_rules=matched_rules,
    )
    rule_names = ", ".join(rule.name for rule in matched_rules) or "default"
    return _decision(
        "escalated",
        f"local review loop continuing from prior local review at {base_sha[:12]}; "
        f"running targeted specialists: {', '.join(specialists)}; "
        f"matched routing rules: {rule_names}",
        prior_bot_inline_comments,
        prior_bot_pr_comments,
        latest_bot_verdict,
        latest_bot_activity,
        base_sha,
        head_sha,
        files,
        commits_since_review,
        compare_capped,
        specialists=specialists,
    )


def _local_convergence_full_review_reason(
    *,
    files: tuple[ReviewChangedFile, ...],
    compare_capped: bool,
    routing: LocalConvergenceRouting,
    matched_rules: tuple[RoutingRule, ...],
) -> str | None:
    if compare_capped:
        return "compare was capped, so running full specialist review"
    if len(files) >= routing.max_files_before_full:
        return f"{len(files)} files changed, so running full specialist review"
    changed_lines = sum(file.additions + file.deletions for file in files)
    if changed_lines >= routing.max_changed_lines_before_full:
        return f"{changed_lines} changed lines, so running full specialist review"
    production_additions = sum(file.additions for file in files if not is_test_file(file.filename))
    if production_additions >= routing.max_production_additions_before_full:
        return f"{production_additions} production additions, so running full specialist review"
    new_code_files = _new_production_files(files)
    if new_code_files and routing.new_production_files == "full":
        names = ", ".join(file.filename for file in new_code_files[:5])
        return f"new production files added ({names}), so running full specialist review"
    matched_rule_names = {rule.name for rule in matched_rules}
    for rule in routing.full_review_rules:
        if rule.matches(matched_rule_names):
            return f"{rule.reason}, so running full specialist review"
    return None


def _local_convergence_specialists(
    *,
    files: tuple[ReviewChangedFile, ...],
    routing: LocalConvergenceRouting,
    matched_rules: tuple[RoutingRule, ...],
) -> tuple[str, ...]:
    if files and all(is_test_file(file.filename) for file in files):
        return ("tests",)
    return routing.specialists_for(matched_rules)


def _no_review_rule(matched_rules: tuple[RoutingRule, ...]) -> RoutingRule | None:
    return next((rule for rule in matched_rules if not rule.specialists), None)


def _has_new_production_files(files: tuple[ReviewChangedFile, ...]) -> bool:
    return bool(_new_production_files(files))


def _new_production_files(files: tuple[ReviewChangedFile, ...]) -> tuple[ReviewChangedFile, ...]:
    return tuple(
        file for file in files if file.status == "added" and not is_test_file(file.filename)
    )


def _decision(
    mode: ReviewMode,
    reason: str,
    prior_bot_inline_comments: int,
    prior_bot_pr_comments: int,
    latest_bot_verdict: ReviewVerdict | None,
    latest_bot_activity: str | None,
    base_sha: str | None,
    head_sha: str,
    files: tuple[ReviewChangedFile, ...],
    commits_since_review: tuple[ReviewCommit, ...],
    compare_capped: bool,
    *,
    specialists: tuple[str, ...] | None = None,
) -> ReviewDecision:
    from review_workflow.routing import DEFAULT_FULL_SPECIALISTS

    review_intent = _review_intent(mode, reason)
    selected_specialists = (
        specialists
        if specialists is not None
        else DEFAULT_FULL_SPECIALISTS
        if mode in {"first", "escalated"}
        else ()
    )
    return ReviewDecision(
        mode=mode,
        review_intent=review_intent,
        reason=reason,
        specialists=selected_specialists,
        prior_bot_inline_comments=prior_bot_inline_comments,
        prior_bot_pr_comments=prior_bot_pr_comments,
        latest_bot_verdict=latest_bot_verdict,
        latest_bot_activity=latest_bot_activity,
        base_sha=base_sha,
        head_sha=head_sha,
        files=files,
        commits_since_review=commits_since_review,
        compare_capped=compare_capped,
    )


def _full_specialists_for_files(
    files: tuple[ReviewChangedFile, ...],
    routing: LocalConvergenceRouting | None,
) -> tuple[str, ...]:
    from review_workflow.routing import DEFAULT_FULL_SPECIALISTS

    if routing is None or not files or "design" not in routing.full_specialists:
        return DEFAULT_FULL_SPECIALISTS if routing is None else routing.full_specialists
    matched_rules = routing.matching_rules(tuple(file.filename for file in files))
    if any("design" in rule.specialists for rule in matched_rules):
        return routing.full_specialists
    return tuple(specialist for specialist in routing.full_specialists if specialist != "design")


def _review_intent(mode: ReviewMode, reason: str) -> ReviewIntent:
    if mode == "first":
        return "implementation-discovery"
    if mode == "escalated" and reason == FORCED_FULL_REVIEW_REASON:
        return "implementation-discovery"
    return "implementation-convergence"


def _message_has_hint(message: str, hints: tuple[str, ...]) -> bool:
    normalized = message.lower()
    tokens = set(re.findall(r"[a-z0-9_-]+", normalized))
    return any(hint in normalized if " " in hint else hint in tokens for hint in hints)


def _is_ignored_label_event(event_action: str | None, event_label: str | None) -> bool:
    del event_label
    return event_action == "labeled"


def classify_review_from_github(
    repo: str,
    pr_number: int,
    head_sha: str,
    *,
    event_name: str | None = None,
    event_action: str | None = None,
    is_draft: bool = False,
    remote_review_requested: bool = False,
    force_full_override: bool = False,
    routing: LocalConvergenceRouting | None = None,
) -> ReviewDecision:
    from review_workflow.routing import load_local_convergence_routing

    if _should_skip_remote_review(
        event_name=event_name,
        event_action=event_action,
        is_draft=is_draft,
        remote_review_requested=remote_review_requested,
        force_full_override=force_full_override,
    ):
        return _decision(
            "no_review",
            _remote_skip_reason(event_name),
            0,
            0,
            None,
            None,
            head_sha,
            head_sha,
            (),
            (),
            False,
        )

    inline_comments = (
        cast(
            "list[dict[str, Any]]",
            _gh_json(
                [
                    "api",
                    f"repos/{repo}/pulls/{pr_number}/comments",
                    "--paginate",
                    "--jq",
                    (
                        '[.[] | select(.user.login == "github-actions[bot]" '
                        'or .user.login == "github-actions")]'
                    ),
                ]
            ),
        )
        or []
    )
    raw_issue_comments = _pull_issue_comments(repo, pr_number)
    raw_pr_comments = [
        comment
        for comment in raw_issue_comments
        if str(comment.get("user", {}).get("login", "")) in BOT_LOGINS
    ]
    pr_comments = tuple(
        comment
        for comment in raw_pr_comments
        if "<!-- claude-review-summary -->" in str(comment.get("body", ""))
    )
    local_review = _latest_local_review_for_head(raw_issue_comments, head_sha)
    reviews = _pull_reviews(repo, pr_number)
    latest_bot_verdict = _latest_review_verdict(pr_comments)
    commits = _pull_commits(repo, pr_number)
    commit_statuses = _pull_review_approval_statuses(repo, commits)
    local_status = _latest_local_status_for_head(
        repo=repo,
        statuses=commit_statuses,
        head_sha=head_sha,
    )
    local_review_approved = _local_review_approved(
        local_review=local_review,
        local_status=local_status,
    )

    latest_bot_activity = _latest_timestamp(
        [
            *(comment.get("created_at") for comment in inline_comments),
            *(comment.get("created_at") for comment in pr_comments),
            *([local_review.created_at] if local_review else []),
            *([local_status["created_at"]] if local_status else []),
            *(review.get("submitted_at") for review in reviews),
            *(status.get("created_at") for status in commit_statuses),
        ]
    )

    prior_reviews = bool(inline_comments or pr_comments)
    base_sha = _base_sha_for_latest_review(inline_comments, reviews, commit_statuses, commits)
    commits_since_review = _commits_after_base(commits, base_sha)
    ignored_label_event = _is_ignored_label_event(event_action, None)

    if local_review_approved and not force_full_override and not ignored_label_event:
        return _decision(
            "no_review",
            "local review approved current head; skipping duplicate remote review",
            len(inline_comments),
            len(pr_comments),
            latest_bot_verdict,
            latest_bot_activity,
            head_sha,
            head_sha,
            (),
            (),
            False,
        )

    files: tuple[ReviewChangedFile, ...] = ()
    compare_capped = False
    if base_sha:
        compare = (
            cast(
                "dict[str, Any]", _gh_json(["api", f"repos/{repo}/compare/{base_sha}...{head_sha}"])
            )
            or {}
        )
        raw_files = compare.get("files", [])
        files = tuple(
            ReviewChangedFile(
                filename=str(file.get("filename", "")),
                status=str(file.get("status", "")),
                additions=int(file.get("additions") or 0),
                deletions=int(file.get("deletions") or 0),
            )
            for file in raw_files
        )
        compare_capped = len(raw_files) >= 300
    elif not prior_reviews:
        files = _pull_pr_files(repo, pr_number)

    return classify_review(
        prior_bot_inline_comments=len(inline_comments),
        prior_bot_pr_comments=len(pr_comments),
        latest_bot_verdict=latest_bot_verdict,
        latest_bot_activity=latest_bot_activity,
        base_sha=base_sha,
        head_sha=head_sha,
        files=files,
        commits_since_review=commits_since_review,
        compare_capped=compare_capped,
        force_full=force_full_override,
        ignored_label_event=ignored_label_event,
        routing=routing or load_local_convergence_routing(),
    )


def _should_skip_remote_review(
    *,
    event_name: str | None,
    event_action: str | None,
    is_draft: bool,
    remote_review_requested: bool,
    force_full_override: bool,
) -> bool:
    if force_full_override:
        return False
    if remote_review_requested:
        return False
    if event_name == "issue_comment":
        return True
    return event_name == "pull_request" and is_draft and event_action != "ready_for_review"


def _remote_skip_reason(event_name: str | None) -> str:
    if event_name == "issue_comment":
        return "PR comment did not request remote review with @review"
    return "draft PR remote review skipped until @review comment or ready_for_review"


def _pull_pr_files(repo: str, pr_number: int) -> tuple[ReviewChangedFile, ...]:
    try:
        raw_files = (
            cast(
                "list[dict[str, Any]]",
                _gh_json(["api", f"repos/{repo}/pulls/{pr_number}/files", "--paginate"]),
            )
            or []
        )
    except Exception:
        return ()
    return tuple(
        ReviewChangedFile(
            filename=str(file.get("filename", "")),
            status=str(file.get("status", "")),
            additions=int(file.get("additions") or 0),
            deletions=int(file.get("deletions") or 0),
        )
        for file in raw_files
    )


def _pull_commits(repo: str, pr_number: int) -> tuple[ReviewCommit, ...]:
    raw_commits = (
        cast(
            "list[dict[str, Any]]",
            _gh_json(["api", f"repos/{repo}/pulls/{pr_number}/commits", "--paginate"]),
        )
        or []
    )
    return tuple(
        ReviewCommit(
            oid=str(commit.get("sha", "")),
            message=_commit_message_title(str(commit.get("commit", {}).get("message", ""))),
            committed_at=str(commit.get("commit", {}).get("committer", {}).get("date", "")),
        )
        for commit in raw_commits
    )


def _commit_message_title(message: str) -> str:
    return (message.splitlines() or [""])[0]


def _pull_issue_comments(
    repo: str, pr_number: int, *, timeout_seconds: float | None = None
) -> list[dict[str, Any]]:
    comments = (
        cast(
            "list[dict[str, Any]]",
            _gh_json_with_timeout(
                [
                    "api",
                    f"repos/{repo}/issues/{pr_number}/comments",
                    "--paginate",
                ],
                timeout_seconds,
            ),
        )
        or []
    )
    return comments


def _pull_reviews(repo: str, pr_number: int) -> tuple[dict[str, Any], ...]:
    raw_reviews = (
        cast(
            "list[dict[str, Any]]",
            _gh_json(["api", f"repos/{repo}/pulls/{pr_number}/reviews", "--paginate"]),
        )
        or []
    )
    return tuple(
        review
        for review in raw_reviews
        if str(review.get("user", {}).get("login", "")) in BOT_LOGINS
        and "Claude review verdict:" in str(review.get("body", ""))
    )


def _pull_claude_approval_statuses(
    repo: str, commits: tuple[ReviewCommit, ...]
) -> tuple[dict[str, Any], ...]:
    return tuple(
        status
        for status in _pull_review_approval_statuses(repo, commits)
        if str(status.get("context") or "") == REVIEW_VERDICT_STATUS_CONTEXT
    )


def _pull_review_approval_statuses(
    repo: str, commits: tuple[ReviewCommit, ...]
) -> tuple[dict[str, Any], ...]:
    statuses: list[dict[str, Any]] = []
    for commit in commits:
        raw_statuses = (
            cast(
                "list[dict[str, Any]]",
                _gh_json(["api", f"repos/{repo}/commits/{commit.oid}/statuses"]),
            )
            or []
        )
        for status in raw_statuses:
            context = str(status.get("context") or "")
            if context not in REVIEW_APPROVAL_STATUS_CONTEXTS:
                continue
            status_with_sha = {**status, "sha": commit.oid}
            if context == REVIEW_VERDICT_STATUS_CONTEXT:
                if str(status.get("state") or "") != "success":
                    continue
                statuses.append(status_with_sha)
                continue
            # v0 trust model: local-verdict statuses are spend-control evidence,
            # not a branch-protection boundary. In this repo a writer could
            # already bypass review by merging directly, so the useful bar here
            # is avoiding stale, failed, or untrusted accidental skip signals
            # without building a full attestation system in this slice.
            if not _trusted_local_status_creator(repo, status_with_sha):
                continue
            statuses.append(status_with_sha)
    return tuple(statuses)


def _latest_local_status_for_head(
    *,
    repo: str,
    statuses: tuple[dict[str, Any], ...],
    head_sha: str,
) -> dict[str, Any] | None:
    matching = [
        status
        for status in statuses
        if str(status.get("context") or "") == LOCAL_APPROVAL_STATUS_CONTEXT
        and str(status.get("sha") or "") == head_sha
    ]
    if not matching:
        return None
    latest = max(
        matching, key=lambda status: _timestamp_sort_key(str(status.get("created_at") or ""))
    )
    return latest


def _local_review_approved(
    *,
    local_review: LocalReview | None,
    local_status: dict[str, Any] | None,
) -> bool:
    evidence: list[tuple[str, ReviewVerdict]] = []
    if local_review is not None:
        evidence.append((local_review.created_at, local_review.verdict))
    if local_status is not None:
        status_state = str(local_status.get("state") or "")
        evidence.append(
            (
                str(local_status.get("created_at") or ""),
                "approve" if status_state == "success" else "changes-requested",
            )
        )
    if not evidence:
        return False
    _, verdict = max(evidence, key=lambda item: _timestamp_sort_key(item[0]))
    return verdict == "approve"


def _trusted_local_status_creator(repo: str, status: dict[str, Any]) -> bool:
    creator = status.get("creator")
    login = creator.get("login") if isinstance(creator, dict) else None
    if login in BOT_LOGINS:
        return True
    if not isinstance(login, str) or not login:
        return False
    try:
        permission = (
            cast(
                "dict[str, Any]",
                _gh_json(["api", f"repos/{repo}/collaborators/{login}/permission"]),
            )
            or {}
        )
    except (RuntimeError, subprocess.CalledProcessError):
        return False
    return str(permission.get("permission") or "") in {"admin", "maintain", "write"}


def _base_sha_for_latest_review(
    inline_comments: list[dict[str, Any]],
    reviews: tuple[dict[str, Any], ...],
    statuses: tuple[dict[str, Any], ...],
    commits: tuple[ReviewCommit, ...],
) -> str | None:
    known_commits = {commit.oid for commit in commits}
    anchors: list[tuple[str, str]] = []
    for review in reviews:
        commit_id = str(review.get("commit_id") or "")
        submitted_at = str(review.get("submitted_at") or "")
        if commit_id and submitted_at:
            anchors.append((submitted_at, commit_id))
    for status in statuses:
        commit_id = str(status.get("sha") or "")
        created_at = str(status.get("created_at") or "")
        if str(status.get("state") or "") == "success" and commit_id and created_at:
            anchors.append((created_at, commit_id))
    for comment in inline_comments:
        # ``original_commit_id`` is the commit the reviewer read. GitHub
        # re-points a surviving comment's ``commit_id`` at the current head, so
        # anchoring on that makes base == head after a force-push: the compare
        # returns an empty diff, which reads as "nothing changed since the last
        # review" and lets a stale verdict stand for code nobody reviewed.
        commit_id = str(comment.get("original_commit_id") or comment.get("commit_id") or "")
        created_at = str(comment.get("created_at") or "")
        if commit_id and created_at:
            anchors.append((created_at, commit_id))
    if not anchors:
        return None
    reviewed_sha = max(anchors, key=lambda item: _timestamp_sort_key(item[0]))[1]
    anchor = resolve_review_anchor(reviewed_sha, commits, known_commits=known_commits)
    return None if anchor is None else anchor.sha


@dataclass(frozen=True)
class ReviewAnchor:
    """The commit a review diffs against, and how this history came to hold it.

    Both facts beyond the SHA are things only the resolver knows, and neither
    survives being re-derived from the SHA downstream.

    :param in_history: whether this branch still contains the anchor. An
        amended one is deliberately absent, and a classifier reasoning from
        commit messages needs to know: an amend keeps the subject of the commit
        it rewrote, so those messages describe work already reviewed rather
        than the change being classified.
    :param established_by_replay: whether the reviewed series was replayed onto
        this history and reproduced it. That is what separates an anchor equal
        to the head — every commit on the branch proved to carry reviewed
        content — from a caller simply handing back the head, which proves
        nothing and must still be reviewed in full.
    """

    sha: str
    in_history: bool
    established_by_replay: bool


def resolve_review_anchor(
    candidate_sha: str,
    commits: tuple[ReviewCommit, ...],
    *,
    known_commits: set[str] | None = None,
    allow_orphaned_anchor: bool = False,
) -> ReviewAnchor | None:
    """The commit a review may diff against, given what it last reviewed.

    Four outcomes: the candidate is still in this history and is used as-is; it
    was amended in place and the caller can diff an orphan, so the orphan is
    used; it was orphaned by a rebase but this history replays from what was
    reviewed, so the replayed commit is used; or none holds and the caller must
    review in full.

    :param allow_orphaned_anchor: whether the caller can diff against a commit
        this history no longer contains. Callers that ask git for the diff can;
        the GitHub classifier cannot, because it locates the base inside an
        API-supplied commit list and reads a base it does not find as nothing
        having changed — which would hand a stale verdict to amended code.

    Public because the answer does not depend on where the candidate came
    from. A pull request reads it from GitHub review anchors and a local
    branch reads it from the run ledger, but "is this still the history I
    reviewed" is one question — and when only one caller asked it, the other
    diffed against orphaned commits without noticing.
    """

    if not candidate_sha:
        return None
    if known_commits is None:
        known_commits = {commit.oid for commit in commits}
    if candidate_sha in known_commits:
        return ReviewAnchor(sha=candidate_sha, in_history=True, established_by_replay=False)
    # An amend is tried before the replay because a reword reaches both: the
    # replay would answer with the current head, and the amend is the more
    # precise account of what happened.
    if allow_orphaned_anchor and _is_amended_in_place(candidate_sha, commits):
        return ReviewAnchor(sha=candidate_sha, in_history=False, established_by_replay=False)
    replayed = _replayed_rebase_anchor(candidate_sha, commits)
    if replayed is None:
        return None
    return ReviewAnchor(sha=replayed, in_history=True, established_by_replay=True)


def _is_amended_in_place(candidate_sha: str, commits: tuple[ReviewCommit, ...]) -> bool:
    """Whether this history rewrote the candidate without moving its base.

    An amend is what an author does to answer a review finding, and it leaves
    the base alone — which is what makes the orphan a sound thing to diff
    against. The reviewer read the candidate's whole net diff from that base,
    so the current head is that content plus the difference between the two
    heads, and nothing can hide between them.

    A moved base means a rebase instead, and there the orphan is not sound:
    diffing against it would report everything :code:`main` landed in the
    meantime as the author's own work. Those keep the replay.
    """

    if not commits or not FULL_COMMIT_SHA_RE.fullmatch(candidate_sha):
        return False
    first_commit = commits[0].oid
    if not FULL_COMMIT_SHA_RE.fullmatch(first_commit):
        return False
    if not _ensure_review_commit_available(candidate_sha):
        return False
    current_base = _git_output_or_none(["rev-parse", f"{first_commit}^"])
    if current_base is None:
        return False
    return _git_command_succeeds(["merge-base", "--is-ancestor", current_base, candidate_sha])


def _replayed_rebase_anchor(
    reviewed_sha: str,
    commits: tuple[ReviewCommit, ...],
) -> str | None:
    """Map an orphaned review SHA onto the rebased commit carrying its content.

    A force-push may replace every commit object while preserving what the
    reviewer read. Replaying the historical patches onto the current base and
    requiring each resulting tree to equal its rebased counterpart proves that,
    and proves it more exactly than comparing the patches themselves:
    :code:`git patch-id` hashes context lines, so a rebase across a main commit
    inside the reviewed hunk's own context window mints a different ID for an
    unchanged result, and it ignores hunk positions, so the same edit applied
    somewhere else collides.

    The whole reviewed series has to replay, not a prefix of it. A review
    attests to the net diff of the head it read, never to the intermediate
    trees along the way: if one reviewed commit adds something a later one
    takes back out, that content was never in what the reviewer saw. Anchoring
    on the earlier commit after a conflict resurrected it would leave it behind
    the convergence diff, approved by a review that never contained it.

    Any missing object, merge commit, amended patch, reorder, dropped commit,
    or hand-resolved conflict fails the replay and returns no anchor, so the
    caller keeps the existing full-review fallback. An empty commit is the one
    commit with no patch that does not fail: it changed nothing, so replaying
    it is a no-op.
    """

    if not commits or not FULL_COMMIT_SHA_RE.fullmatch(reviewed_sha):
        return None
    current_tip = commits[-1].oid
    if not FULL_COMMIT_SHA_RE.fullmatch(current_tip):
        return None
    if not _ensure_review_commit_available(reviewed_sha):
        return None
    merge_base = _git_output_or_none(["merge-base", reviewed_sha, current_tip])
    if merge_base is None:
        return None
    old_series = _git_output_or_none(["rev-list", "--reverse", f"{merge_base}..{reviewed_sha}"])
    if old_series is None:
        return None
    old_commits = tuple(line for line in old_series.splitlines() if line)
    if not old_commits or len(old_commits) > len(commits):
        return None
    current_prefix = tuple(commit.oid for commit in commits[: len(old_commits)])
    if not _replayed_series_matches(old_commits, current_prefix):
        return None
    return commits[len(old_commits) - 1].oid


def _ensure_review_commit_available(commit_sha: str) -> bool:
    if _git_command_succeeds(["cat-file", "-e", f"{commit_sha}^{{commit}}"]):
        return True
    if not _git_command_succeeds(
        ["fetch", "--no-tags", "--no-write-fetch-head", "origin", commit_sha],
        timeout_seconds=REVIEW_COMMIT_FETCH_TIMEOUT_SECONDS,
    ):
        return False
    return _git_command_succeeds(["cat-file", "-e", f"{commit_sha}^{{commit}}"])


def _replayed_series_matches(
    historical_commits: tuple[str, ...],
    current_commits: tuple[str, ...],
) -> bool:
    """Whether the historical patches reproduce these current commits exactly.

    Each historical patch is applied to a scratch index seeded with the current
    base, and the tree it writes must equal the current commit's own. The
    three-way apply absorbs context that moved underneath the patch; the tree
    comparison is what refuses anything the author actually changed, whitespace
    included, because a differing byte is a differing blob.

    Two kinds of commit yield no patch, and only one is a no-op. An empty
    commit has none because it changed nothing, so replaying it changes
    nothing either and the tree comparison after it still decides. A merge has
    none because the combined diff is suppressed, and it proves nothing: the
    series being replayed is :code:`rev-list` output, so its side parent's
    commits were applied on the way here, and skipping the merge would leave
    their content in the index while the reviewed head's tree never held it.
    Merges fail, whatever their own tree says.
    """

    if not historical_commits or len(historical_commits) != len(current_commits):
        return False
    current_base = _git_output_or_none(["rev-parse", f"{current_commits[0]}^"])
    if current_base is None:
        return False
    with tempfile.TemporaryDirectory(prefix="review-workflow-index-") as directory:
        env = _noninteractive_git_env()
        env["GIT_INDEX_FILE"] = f"{directory}/index"
        read_tree = subprocess.run(
            ["git", "read-tree", current_base],
            check=False,
            capture_output=True,
            env=env,
        )
        if read_tree.returncode != 0:
            return False
        for historical_commit, current_commit in zip(
            historical_commits, current_commits, strict=True
        ):
            patch = _git_bytes_or_none(
                [
                    "show",
                    "--pretty=format:",
                    "--no-ext-diff",
                    "--no-color",
                    "--no-renames",
                    "--full-index",
                    "--binary",
                    historical_commit,
                ]
            )
            if patch:
                apply_patch = subprocess.run(
                    ["git", "apply", "--cached", "--3way"],
                    check=False,
                    capture_output=True,
                    input=patch,
                    env=env,
                )
                if apply_patch.returncode != 0:
                    return False
            elif not _is_empty_commit(historical_commit):
                return False
            replayed_tree = subprocess.run(
                ["git", "write-tree"],
                check=False,
                capture_output=True,
                text=True,
                env=env,
            )
            current_tree = _git_output_or_none(["rev-parse", f"{current_commit}^{{tree}}"])
            if (
                replayed_tree.returncode != 0
                or current_tree is None
                or replayed_tree.stdout.strip() != current_tree
            ):
                return False
    return True


def _is_empty_commit(commit_sha: str) -> bool:
    """Whether this commit changed nothing, the way a claim commit does.

    Exactly one parent, and a tree identical to it. Both conditions are
    load-bearing, and the parent count is the subtle one: a merge whose tree
    equals its first parent's still changed nothing *itself*, but the series
    being replayed is :code:`rev-list` output, which also carries the commits
    from its side parent. Those get applied, so skipping the merge leaves their
    content in the index while the reviewed head's tree never held it. A
    rewritten series that kept that content would then match an index nobody
    reviewed. A merge is never empty here, whatever its tree says.

    A root commit has no parent to be unchanged against, and is not empty.
    """

    parents = _git_output_or_none(["rev-list", "--parents", "-n", "1", commit_sha])
    if parents is None:
        return False
    fields = parents.split()
    if len(fields) != 2:
        return False
    tree = _git_output_or_none(["rev-parse", f"{commit_sha}^{{tree}}"])
    parent_tree = _git_output_or_none(["rev-parse", f"{fields[1]}^{{tree}}"])
    return tree is not None and tree == parent_tree


def _git_bytes_or_none(args: list[str]) -> bytes | None:
    result = subprocess.run(
        ["git", *args],
        check=False,
        capture_output=True,
        env=_noninteractive_git_env(),
    )
    return result.stdout if result.returncode == 0 else None


def _git_output_or_none(args: list[str]) -> str | None:
    result = subprocess.run(
        ["git", *args],
        check=False,
        capture_output=True,
        text=True,
        env=_noninteractive_git_env(),
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _git_command_succeeds(
    args: list[str],
    *,
    timeout_seconds: int | None = None,
) -> bool:
    try:
        result = subprocess.run(
            ["git", *args],
            check=False,
            capture_output=True,
            text=True,
            env=_noninteractive_git_env(),
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


def _noninteractive_git_env() -> dict[str, str]:
    env = clean_git_env()
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _commits_after_base(
    commits: tuple[ReviewCommit, ...], base_sha: str | None
) -> tuple[ReviewCommit, ...]:
    if base_sha is None:
        return ()
    for index, commit in enumerate(commits):
        if commit.oid == base_sha:
            return commits[index + 1 :]
    return ()


def _latest_timestamp(values: list[object]) -> str | None:
    timestamps = [value for value in values if isinstance(value, str) and value]
    if not timestamps:
        return None
    return max(timestamps, key=_timestamp_sort_key)


def _latest_review_verdict(comments: tuple[dict[str, Any], ...]) -> ReviewVerdict | None:
    for comment in sorted(
        comments,
        key=lambda item: _timestamp_sort_key(str(item.get("created_at", ""))),
        reverse=True,
    ):
        body = str(comment.get("body", ""))
        approve_index = body.find("<!-- claude-review-verdict: approve -->")
        changes_index = body.find("<!-- claude-review-verdict: changes-requested -->")
        if approve_index >= 0 and (changes_index < 0 or approve_index < changes_index):
            return "approve"
        if changes_index >= 0:
            return "changes-requested"
    return None


def _latest_local_review_for_head(
    comments: list[dict[str, Any]], head_sha: str
) -> LocalReview | None:
    matching: list[LocalReview] = []
    for comment in comments:
        body = str(comment.get("body") or "")
        if LOCAL_SUMMARY_MARKER not in body and LOCAL_RUN_MARKER not in body:
            continue
        if not is_trusted_local_review_author(comment):
            continue
        verdict = _local_review_verdict(body)
        local_head = _local_review_head(body)
        created_at = str(comment.get("created_at") or "")
        if verdict is None or local_head is None or local_head != head_sha or not created_at:
            continue
        matching.append(LocalReview(verdict=verdict, head_sha=local_head, created_at=created_at))
    if not matching:
        return None
    return max(matching, key=lambda item: _timestamp_sort_key(item.created_at))


def is_trusted_local_review_author(comment: dict[str, Any]) -> bool:
    body = str(comment.get("body") or "")
    if PR_NATIVE_AUTHORITY_RE.fullmatch(body):
        return True
    user = comment.get("user")
    login = user.get("login") if isinstance(user, dict) else None
    if login in BOT_LOGINS:
        return True
    association = str(comment.get("author_association") or "")
    return association in TRUSTED_LOCAL_REVIEW_AUTHOR_ASSOCIATIONS


def verify_pr_native_authority(
    repo: str,
    pr_number: int,
    *,
    head_sha: str,
    base_sha: str,
    policy: str,
    task_hash: str,
    packet_sha256: str,
    comments: list[dict[str, Any]] | None = None,
    timeout_seconds: float | None = None,
) -> AuthorityVerification:
    """Verify one exact local-review authority record on its original PR."""

    candidates = (
        [
            comment
            for comment in comments
            if PR_NATIVE_AUTHORITY_PREFIX in str(comment.get("body") or "")
        ]
        if comments is not None
        else [
            comment
            for comment in _pull_issue_comments(repo, pr_number, timeout_seconds=timeout_seconds)
            if PR_NATIVE_AUTHORITY_PREFIX in str(comment.get("body") or "")
        ]
    )
    metadata = tuple(_authority_candidate_metadata(comment) for comment in candidates)
    if not candidates:
        return AuthorityVerification("invalid", "PR-native authority is missing", metadata)
    expected = (
        repo,
        str(pr_number),
        head_sha,
        base_sha,
        policy,
        "approve",
        task_hash,
        packet_sha256,
    )
    exact_count = 0
    for candidate in candidates:
        body = str(candidate.get("body") or "")
        matches = list(PR_NATIVE_AUTHORITY_RE.finditer(body))
        if len(matches) != 1 or body.count(PR_NATIVE_AUTHORITY_PREFIX) != 1:
            return AuthorityVerification("invalid", "PR-native authority is malformed", metadata)
        if matches[0].groups() == expected:
            exact_count += 1
    if exact_count > 1:
        return AuthorityVerification("invalid", "PR-native authority is duplicate", metadata)
    if exact_count == 0:
        return AuthorityVerification("invalid", "PR-native authority identity mismatch", metadata)
    return AuthorityVerification("valid", "exact PR-native local-review authority", metadata)


def _authority_candidate_metadata(comment: dict[str, Any]) -> AuthorityCandidateMetadata:
    user = comment.get("user")
    login = user.get("login") if isinstance(user, dict) else None
    comment_id = comment.get("node_id") or comment.get("id") or ""
    return AuthorityCandidateMetadata(
        comment_id=str(comment_id),
        actor_login=str(login or ""),
        normalized_association=str(comment.get("author_association") or "").upper(),
        timestamp=str(comment.get("created_at") or ""),
        marker_presence=True,
        input_shape=str(comment.get("_authority_input_shape") or "comments"),
    )


def verify_declared_pr_native_authority(
    repo: str,
    pr_number: int,
    head_sha: str,
    *,
    timeout_seconds: float | None = None,
    body: str | None = None,
    comments: list[dict[str, Any]] | None = None,
) -> AuthorityVerification:
    """Verify the PR authority bound to its required packet declaration."""

    if body is None:
        payload = (
            cast(
                "dict[str, Any]",
                _gh_json_with_timeout(
                    ["api", f"repos/{repo}/pulls/{pr_number}"],
                    timeout_seconds,
                ),
            )
            or {}
        )
        body = str(payload.get("body") or "")
    candidates = list(required_marker.CANDIDATE_RE.finditer(body))
    if not candidates:
        return AuthorityVerification("absent", "required packet declaration is absent")
    declarations = list(required_marker.RE.finditer(body))
    if len(declarations) != 1 or len(candidates) != 1:
        return AuthorityVerification("invalid", "required packet declaration is malformed")
    # The declared tree is not compared here. It is bound where it can be
    # proven: the review step resolves the tree of this head itself and the
    # recovery guard compares the two, so a declaration naming another tree
    # fails there rather than on a value read out of the same declaration.
    declared_head, _declared_tree, base_sha, task_hash, packet_sha256 = declarations[0].groups()
    if declared_head != head_sha:
        return AuthorityVerification("invalid", "required packet declaration is stale")
    if comments is None:
        comments = _pull_issue_comments(repo, pr_number, timeout_seconds=timeout_seconds)
    default = verify_pr_native_authority(
        repo,
        pr_number,
        head_sha=head_sha,
        base_sha=base_sha,
        policy="default",
        task_hash=task_hash,
        packet_sha256=packet_sha256,
        comments=comments,
    )
    if default.status == "valid":
        return default
    full = verify_pr_native_authority(
        repo,
        pr_number,
        head_sha=head_sha,
        base_sha=base_sha,
        policy="full",
        task_hash=task_hash,
        packet_sha256=packet_sha256,
        comments=comments,
    )
    return full if full.status == "valid" else default


def _local_review_head(body: str) -> str | None:
    marker_match = LOCAL_HEAD_RE.search(body)
    if marker_match:
        return marker_match.group(1)
    visible_match = re.search(r"^Head:\s*`([0-9a-fA-F]+)`\s*$", body, re.MULTILINE)
    return visible_match.group(1) if visible_match else None


def _local_review_verdict(body: str) -> ReviewVerdict | None:
    marker_match = LOCAL_VERDICT_RE.search(body)
    if marker_match:
        return cast("ReviewVerdict", marker_match.group(1))
    visible_match = re.search(
        r"^## (?:Local )?Review - (approve|changes-requested)\s*$", body, re.MULTILINE
    )
    return cast("ReviewVerdict", visible_match.group(1)) if visible_match else None


def _timestamp_sort_key(value: str) -> datetime:
    if not value:
        return datetime.min.replace(tzinfo=UTC)
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _gh_json(args: list[str], *, timeout_seconds: float | None = None) -> object | None:
    output = run_gh(args, timeout_seconds=timeout_seconds)
    if not output.strip():
        return None
    try:
        return json.loads(output)
    except json.JSONDecodeError:
        values = [json.loads(line) for line in output.splitlines() if line.strip()]
        if all(isinstance(value, list) for value in values):
            merged: list[object] = []
            for value in values:
                merged.extend(value)
            return merged
        return values


def _gh_json_with_timeout(args: list[str], timeout_seconds: float | None) -> object | None:
    if timeout_seconds is None:
        return _gh_json(args)
    return _gh_json(args, timeout_seconds=timeout_seconds)
