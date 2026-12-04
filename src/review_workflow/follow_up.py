"""Prepare and post bounded Claude follow-up review artifacts."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from review_workflow import prompt as prompt_module
from review_workflow.classify import is_test_file
from review_workflow.contract import finding_comment_blocking, run_gh
from review_workflow.git_environment import clean_git_env
from review_workflow.renderers.github_pr import load_pr_risk_profile, risk_profile_bullets

if TYPE_CHECKING:
    from review_workflow.local_packet import ReviewContext

BOT_LOGINS = {"chatgpt-codex-connector", "github-actions", "github-actions[bot]"}
SUMMARY_PREFIX = "<!-- claude-review-summary -->"
MAX_DIFF_CHARS = 60_000
MAX_REVIEW_DELTA_CHARS = 40_000
MAX_REVIEW_TEST_DELTA_CHARS = 20_000
MAX_BODY_CHARS = 2_000
MAX_UNRESOLVED_THREADS = 12
MAX_HEAD_EVIDENCE_CHARS = 60_000
LOCAL_EXCERPT_LINES = 80
TRACE_EXCERPT_LINES = 180
FLOW_SENSITIVE_RE = re.compile(
    r"\b("
    r"async|await|thread|executor|shutdown|signal|process|subprocess|"
    r"race|lifecycle|transaction|auth|permission|caller|callee|flow|"
    r"timeout|cancel|cancellation|ack|nack|lease|pub/sub|pubsub"
    r")\b",
    re.IGNORECASE,
)
LEGACY_P3_BADGE_RE = re.compile(r"!\[P3 Badge\]", re.IGNORECASE)


class FollowUpDecision(BaseModel):
    """A prior thread the follow-up reviewer did not resolve, and why."""

    model_config = ConfigDict(extra="forbid", strict=True)

    item_id: str
    reason: str


class FollowUpAnswer(BaseModel):
    """The follow-up reviewer's whole answer."""

    model_config = ConfigDict(extra="forbid", strict=True)

    verdict: Literal["approve", "changes-requested"]
    overall_assessment: str
    resolved_item_ids: list[str]
    unresolved: list[FollowUpDecision]
    needs_full_review: list[FollowUpDecision]


class PrSummary(BaseModel):
    """The pull request fields :code:`gh pr view` reports and a review packet carries."""

    model_config = ConfigDict(serialize_by_alias=True)

    title: str
    body: str
    base_ref_name: str = Field(alias="baseRefName")
    head_ref_name: str = Field(alias="headRefName")
    base_ref_oid: str = Field(alias="baseRefOid")
    head_ref_oid: str = Field(alias="headRefOid")


class ThreadComment(BaseModel):
    """One comment of an open review thread, bounded for the follow-up prompt."""

    author: str | None
    body: str
    created_at: str | None
    url: str | None
    path: str | None
    line: int | None


class HeadEvidence(BaseModel):
    """What the current head shows where a thread points."""

    kind: Literal["unavailable", "bounded_trace", "local_excerpt"]
    flow_sensitive: bool
    file_exists_at_head: bool
    reason: str | None = None
    source_sha: str | None = None
    path: str | None = None
    max_lines: int | None = None
    excerpt_start_line: int | None = None
    excerpt_end_line: int | None = None
    excerpt: str | None = None


class ThreadItem(BaseModel):
    """An open prior bot review thread, as the follow-up reviewer sees it."""

    item_id: str
    path: str | None
    line: int | None
    is_outdated: bool
    first_comment_url: str | None
    first_comment_body: str
    comments: list[ThreadComment]
    head_evidence: HeadEvidence | None = None


class DecidedThread(ThreadItem):
    """A thread the follow-up left open, with why."""

    reason: str


class EvidencePlan(BaseModel):
    """Whether the bounded head evidence for the open threads fits the follow-up caps."""

    head_evidence_viable: bool
    head_evidence_reason: str
    max_unresolved_threads: int
    max_head_evidence_chars: int
    head_evidence_chars: int
    head_sha: str | None = None


class FollowUpPlan(EvidencePlan):
    """The contents of follow-up-plan.json: the evidence plan and whether a follow-up is viable."""

    viable: bool
    reason: str


class ReviewDeltaUnavailable(BaseModel):
    """Why no delta since the prior reviewed head could be built."""

    available: Literal[False]
    reason: str
    base_sha: str | None
    head_sha: str | None


class ReviewDeltaAvailable(BaseModel):
    """What changed since the prior reviewed head."""

    available: Literal[True]
    base_sha: str
    head_sha: str
    changed_files: list[str]
    changed_test_files: list[str]
    diff: str
    diff_truncated: bool
    test_diff: str
    test_diff_truncated: bool


ReviewDelta = Annotated[
    ReviewDeltaUnavailable | ReviewDeltaAvailable, Field(discriminator="available")
]


class FollowUpContext(BaseModel):
    """The contents of follow-up-context.json, everything the follow-up reviewer reads."""

    pr: PrSummary
    pr_number: int
    head_sha: str
    base_sha: str | None
    classifier_reason: str
    unresolved_threads: list[ThreadItem]
    thread_ids: dict[str, str]
    evidence_plan: EvidencePlan
    review_delta_since_prior_review: ReviewDelta
    diff: str
    diff_truncated: bool


@dataclass(frozen=True, slots=True)
class DecisionValidation:
    """A follow-up answer checked against the threads it was asked about."""

    resolved_items: list[ThreadItem]
    unresolved_items: list[DecidedThread]
    needs_full_review_items: list[DecidedThread]
    validation_errors: list[str]
    thread_ids: dict[str, str]


def run_git(args: list[str]) -> str:
    result = subprocess.run(
        ["git", *args],
        check=True,
        capture_output=True,
        text=True,
        env=clean_git_env(),
    )
    return result.stdout


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: limit - 80].rstrip() + "\n\n[truncated for bounded follow-up review]"


def _first_bot_comment(thread: dict[str, Any]) -> dict[str, Any] | None:
    comments = thread.get("comments", {}).get("nodes", [])
    if not isinstance(comments, list) or not comments:
        return None
    first = comments[0]
    if not isinstance(first, dict):
        return None
    if _author_login(first) not in BOT_LOGINS:
        return None
    return first


def _author_login(comment: dict[str, Any]) -> str | None:
    author = comment.get("author")
    return author.get("login") if isinstance(author, dict) else None


def _thread_path(thread: dict[str, Any], first: dict[str, Any]) -> str | None:
    value = thread.get("path") or first.get("path")
    return str(value) if value else None


def _thread_line(thread: dict[str, Any], first: dict[str, Any]) -> int | None:
    value = thread.get("line") or first.get("line") or first.get("originalLine")
    return int(value) if isinstance(value, int) else None


def _thread_is_blocking(first: dict[str, Any]) -> bool:
    body = str(first.get("body") or "")
    blocking = finding_comment_blocking(body)
    if blocking is not None:
        return blocking
    # Compatibility evidence: unresolved GitHub threads emitted before the
    # explicit marker rollout still coexist with marker-aware follow-up runs.
    # Remove this fallback and its legacy-P3 test once every such PR is closed
    # or has received a marker-aware full review; that is the cleanup stage.
    return not (LEGACY_P3_BADGE_RE.search(body) or "Architectural opinion:" in body)


def _thread_items(
    threads: list[dict[str, Any]],
) -> tuple[list[ThreadItem], dict[str, str]]:
    items: list[ThreadItem] = []
    thread_ids: dict[str, str] = {}
    for thread in threads:
        if thread.get("isResolved"):
            continue
        first = _first_bot_comment(thread)
        if first is None:
            continue
        comments = thread.get("comments", {}).get("nodes", [])
        comments = comments if isinstance(comments, list) else []
        # An advisory thread nobody answered carries no more weight than when it
        # was written, so it stays skipped. One that was replied to is a
        # different thing: a reply is how a person says "this one does matter",
        # and dropping the thread before reading past its first comment made
        # that escalation invisible to the only reader it was aimed at.
        if not _thread_is_blocking(first) and len(comments) <= 1:
            continue
        item_id = f"T{len(items) + 1}"
        visible_comments: list[ThreadComment] = []
        for comment in comments:
            if not isinstance(comment, dict):
                continue
            visible_comments.append(
                ThreadComment(
                    author=_author_login(comment),
                    body=_truncate(str(comment.get("body") or ""), MAX_BODY_CHARS),
                    created_at=comment.get("createdAt"),
                    url=comment.get("url"),
                    path=comment.get("path"),
                    line=comment.get("line") or comment.get("originalLine"),
                )
            )
        items.append(
            ThreadItem(
                item_id=item_id,
                path=_thread_path(thread, first),
                line=_thread_line(thread, first),
                is_outdated=bool(thread.get("isOutdated")),
                first_comment_url=first.get("url"),
                first_comment_body=_truncate(str(first.get("body") or ""), MAX_BODY_CHARS),
                comments=visible_comments,
            )
        )
        thread_ids[item_id] = str(thread["id"])
    return items, thread_ids


def _is_flow_sensitive(item: ThreadItem) -> bool:
    text_parts = [item.first_comment_body, *(comment.body for comment in item.comments)]
    return bool(FLOW_SENSITIVE_RE.search("\n".join(text_parts)))


def _safe_repo_relative_path(raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    relative = Path(str(raw_path))
    if relative.is_absolute() or ".." in relative.parts:
        return None
    return relative


def _line_excerpt_at_ref(
    repo_root: Path,
    head_sha: str,
    relative_path: Path,
    *,
    line: int | None,
    max_lines: int,
    flow_sensitive: bool,
) -> HeadEvidence:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "show",
            f"{head_sha}:{relative_path.as_posix()}",
        ],
        capture_output=True,
        text=True,
        errors="replace",
        env=clean_git_env(),
    )
    evidence = HeadEvidence(
        kind="bounded_trace" if flow_sensitive else "local_excerpt",
        flow_sensitive=flow_sensitive,
        file_exists_at_head=result.returncode == 0,
        max_lines=max_lines,
        source_sha=head_sha,
    )
    if result.returncode != 0:
        evidence.reason = "file missing or unreadable at PR head SHA"
        return evidence
    start, end, excerpt = _line_excerpt_from_lines(
        result.stdout.splitlines(), line=line, max_lines=max_lines
    )
    evidence.excerpt_start_line = start
    evidence.excerpt_end_line = end
    evidence.excerpt = excerpt
    return evidence


def _ensure_commit_available(repo_root: Path, head_sha: str) -> bool:
    result = subprocess.run(
        ["git", "-C", str(repo_root), "cat-file", "-e", f"{head_sha}^{{commit}}"],
        capture_output=True,
        text=True,
        env=clean_git_env(),
    )
    if result.returncode == 0:
        return True
    fetch = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "fetch",
            "--no-tags",
            "origin",
            head_sha,
        ],
        capture_output=True,
        text=True,
        env=clean_git_env(),
    )
    if fetch.returncode != 0:
        return False
    result = subprocess.run(
        ["git", "-C", str(repo_root), "cat-file", "-e", f"{head_sha}^{{commit}}"],
        capture_output=True,
        text=True,
        env=clean_git_env(),
    )
    return result.returncode == 0


def _line_excerpt_from_lines(
    lines: list[str],
    *,
    line: int | None,
    max_lines: int,
) -> tuple[int, int, str]:
    if not lines:
        return 1, 0, ""

    anchor = line if isinstance(line, int) and line > 0 else 1
    anchor = min(anchor, len(lines))
    half = max_lines // 2
    start = max(1, anchor - half)
    end = min(len(lines), start + max_lines - 1)
    start = max(1, end - max_lines + 1)
    excerpt = "\n".join(f"{lineno}: {lines[lineno - 1]}" for lineno in range(start, end + 1))
    return start, end, excerpt


def _attach_head_evidence(
    items: list[ThreadItem],
    *,
    head_sha: str,
    repo_root: Path | None = None,
) -> tuple[list[ThreadItem], EvidencePlan]:
    """Attach bounded current-HEAD evidence to unresolved review threads.

    Follow-up review is intentionally tool-less. This deterministic packet gives
    the model enough current-state evidence to assess stale/outdated threads
    without handing it the repository or an unbounded git diff.
    """
    root = repo_root or Path.cwd()
    evidence_chars = 0
    evidence_plan = EvidencePlan(
        head_evidence_viable=True,
        head_evidence_reason="bounded HEAD evidence fits follow-up caps",
        max_unresolved_threads=MAX_UNRESOLVED_THREADS,
        max_head_evidence_chars=MAX_HEAD_EVIDENCE_CHARS,
        head_evidence_chars=0,
    )
    if len(items) > MAX_UNRESOLVED_THREADS:
        evidence_plan.head_evidence_viable = False
        evidence_plan.head_evidence_reason = (
            f"{len(items)} unresolved threads exceeds bounded follow-up cap "
            f"of {MAX_UNRESOLVED_THREADS}"
        )
        return items, evidence_plan

    evidence_plan.head_sha = head_sha
    if not _ensure_commit_available(root, head_sha):
        evidence_plan.head_evidence_viable = False
        evidence_plan.head_evidence_reason = (
            f"PR head SHA {head_sha} is not available locally and could not "
            "be fetched for bounded follow-up evidence"
        )
        return items, evidence_plan

    updated: list[ThreadItem] = []
    for item in items:
        flow_sensitive = _is_flow_sensitive(item)
        max_lines = TRACE_EXCERPT_LINES if flow_sensitive else LOCAL_EXCERPT_LINES
        relative_path = _safe_repo_relative_path(item.path)
        if relative_path is None:
            evidence = HeadEvidence(
                kind="unavailable",
                flow_sensitive=flow_sensitive,
                file_exists_at_head=False,
                reason="thread path is missing or outside the repository",
            )
        else:
            evidence = _line_excerpt_at_ref(
                root,
                head_sha,
                relative_path,
                line=item.line,
                max_lines=max_lines,
                flow_sensitive=flow_sensitive,
            )
            evidence.path = item.path or ""
        evidence_chars += len(
            json.dumps(evidence.model_dump(mode="json", exclude_unset=True), sort_keys=True)
        )
        updated.append(item.model_copy(update={"head_evidence": evidence}))

    evidence_plan.head_evidence_chars = evidence_chars
    if evidence_chars > MAX_HEAD_EVIDENCE_CHARS:
        evidence_plan.head_evidence_viable = False
        evidence_plan.head_evidence_reason = (
            f"bounded HEAD evidence is {evidence_chars:,} bytes, over "
            f"the {MAX_HEAD_EVIDENCE_CHARS:,}-byte cap"
        )
    return updated, evidence_plan


def _fetch_threads(owner: str, name: str, pr_number: int) -> list[dict[str, Any]]:
    query = """
    query($owner: String!, $name: String!, $number: Int!) {
      repository(owner: $owner, name: $name) {
        pullRequest(number: $number) {
          reviewThreads(first: 100) {
            nodes {
              id
              isResolved
              isOutdated
              path
              line
              comments(first: 50) {
                nodes {
                  author { login }
                  body
                  createdAt
                  url
                  path
                  line
                  originalLine
                }
              }
            }
          }
        }
      }
    }
    """
    data = json.loads(
        run_gh(
            [
                "api",
                "graphql",
                "-f",
                f"query={query}",
                "-f",
                f"owner={owner}",
                "-f",
                f"name={name}",
                "-F",
                f"number={pr_number}",
            ]
        )
    )
    try:
        nodes = data["data"]["repository"]["pullRequest"]["reviewThreads"]["nodes"]
    except (KeyError, TypeError) as exc:
        raise RuntimeError(
            f"GitHub GraphQL response did not include review threads for PR #{pr_number}."
        ) from exc
    return [node for node in nodes if isinstance(node, dict)]


def prepare_context(context: ReviewContext, output: Path) -> None:
    payload = _build_follow_up_context(context)
    output.write_text(payload.model_dump_json(indent=2, exclude_unset=True))


def _build_follow_up_context(context: ReviewContext) -> FollowUpContext:
    repo = context.repo
    pr_number = context.pr_number
    if pr_number is None:
        raise ValueError("a follow-up review needs the pull request it follows up")
    threads = _fetch_threads(context.repo_owner, context.repo_name, pr_number)
    items, thread_ids = _thread_items(threads)
    items, evidence_plan = _attach_head_evidence(items, head_sha=context.head_sha)
    pr = PrSummary.model_validate_json(
        run_gh(
            [
                "pr",
                "view",
                str(pr_number),
                "--repo",
                repo,
                "--json",
                "title,body,baseRefName,headRefName,baseRefOid,headRefOid",
            ]
        )
    )
    # A local follow-up judges a head that is not pushed yet.
    pr.head_ref_oid = context.head_sha
    diff = _pr_diff(pr_number, repo, pr)
    review_delta = _review_delta_since_prior_review(context)
    return FollowUpContext(
        pr=pr,
        pr_number=pr_number,
        head_sha=context.head_sha,
        base_sha=context.base_sha,
        classifier_reason=context.reason,
        unresolved_threads=items,
        thread_ids=thread_ids,
        evidence_plan=evidence_plan,
        review_delta_since_prior_review=review_delta,
        diff=_truncate(diff, MAX_DIFF_CHARS),
        diff_truncated=len(diff) > MAX_DIFF_CHARS,
    )


def _review_delta_since_prior_review(
    context: ReviewContext,
) -> ReviewDeltaUnavailable | ReviewDeltaAvailable:
    base_sha = context.base_sha or ""
    head_sha = context.head_sha
    if not base_sha:
        return ReviewDeltaUnavailable(
            available=False,
            reason="no prior reviewed head was available",
            base_sha=None,
            head_sha=head_sha,
        )
    if not head_sha:
        return ReviewDeltaUnavailable(
            available=False,
            reason="no current head SHA was available",
            base_sha=base_sha,
            head_sha=None,
        )
    root = Path.cwd()
    if not _ensure_commit_available(root, base_sha) or not _ensure_commit_available(root, head_sha):
        return ReviewDeltaUnavailable(
            available=False,
            reason="prior reviewed head or current head could not be read locally",
            base_sha=base_sha,
            head_sha=head_sha,
        )
    try:
        changed_files = _changed_files_between(base_sha, head_sha)
        test_files = [path for path in changed_files if is_test_file(path)]
        full_delta = run_git(["diff", "--no-ext-diff", "--no-color", f"{base_sha}...{head_sha}"])
        test_delta = (
            run_git(
                [
                    "diff",
                    "--no-ext-diff",
                    "--no-color",
                    f"{base_sha}...{head_sha}",
                    "--",
                    *test_files,
                ]
            )
            if test_files
            else ""
        )
    except subprocess.CalledProcessError as exc:
        return ReviewDeltaUnavailable(
            available=False,
            reason=f"git diff failed while building review delta: {exc}",
            base_sha=base_sha,
            head_sha=head_sha,
        )

    return ReviewDeltaAvailable(
        available=True,
        base_sha=base_sha,
        head_sha=head_sha,
        changed_files=changed_files,
        changed_test_files=test_files,
        diff=_truncate(full_delta, MAX_REVIEW_DELTA_CHARS),
        diff_truncated=len(full_delta) > MAX_REVIEW_DELTA_CHARS,
        test_diff=_truncate(test_delta, MAX_REVIEW_TEST_DELTA_CHARS),
        test_diff_truncated=len(test_delta) > MAX_REVIEW_TEST_DELTA_CHARS,
    )


def _changed_files_between(base_sha: str, head_sha: str) -> list[str]:
    output = run_git(
        [
            "diff",
            "--name-only",
            "--find-renames",
            f"{base_sha}...{head_sha}",
        ]
    )
    return [line.strip() for line in output.splitlines() if line.strip()]


def _pr_diff(pr_number: int, repo: str, pr: PrSummary) -> str:
    """Fetch the PR's diff using PR-style merge-base (three-dot) semantics.

    :code:`gh pr diff` and GitHub's "Files changed" view both compute
    :code:`base...head` (i.e. :code:`head` against the merge-base of base
    and head), so the diff shows ONLY what the PR adds. A naive two-dot
    :code:`git diff base_oid head_oid` would include upstream changes that
    happened on base AFTER the PR forked, making the diff look like
    the PR reverts them — that pollutes follow-up review context with
    files the PR never touched.

    The fetch also has to deliver :code:`baseRefOid` itself, not just the
    base branch tip, because :code:`baseRefOid` can be older than tip
    when base has advanced since the PR opened. A :code:`--depth=1` of
    :code:`refs/heads/{base_ref}` only brings the tip; :code:`git diff` then
    fails with a missing-object error on the older :code:`baseRefOid`.
    Fetching the OID by SHA via :code:`refs/commits/{base_oid}` (mapping
    to a local :code:`refs/remotes/origin/_base-{base_oid}` ref) covers
    that case explicitly.
    """
    base_ref = pr.base_ref_name
    base_oid = pr.base_ref_oid
    head_oid = pr.head_ref_oid
    if not (base_ref and base_oid and head_oid):
        return run_gh(["pr", "diff", str(pr_number), "--repo", repo])

    # Fetch without ``--depth``. Supplying a depth against a full checkout
    # creates ``.git/shallow`` and silently makes every linked worktree
    # shallow, which in turn forces Moon's affected checks to run every lane.
    # The exact base OID refspec covers a base branch that advanced after the
    # PR opened; ``+`` allows non-fast-forward updates and ``--no-tags`` avoids
    # unrelated tag traffic.
    run_git(
        [
            "fetch",
            "--no-tags",
            "origin",
            f"+refs/heads/{base_ref}:refs/remotes/origin/{base_ref}",
            f"+{base_oid}:refs/remotes/origin/_base-{base_oid}",
            f"+refs/pull/{pr_number}/head:refs/remotes/pull/{pr_number}/head",
        ]
    )
    # Three-dot diff: head against merge-base(base, head). Matches
    # ``gh pr diff`` and GitHub's "Files changed" tab semantics.
    return run_git(["diff", "--no-ext-diff", "--no-color", f"{base_oid}...{head_oid}"])


def plan_context(context: ReviewContext, output: Path) -> None:
    """Write the follow-up plan; it is viable when its bounded HEAD evidence is."""
    evidence_plan = _build_follow_up_context(context).evidence_plan
    follow_up_plan = FollowUpPlan(
        **evidence_plan.model_dump(exclude_unset=True),
        viable=evidence_plan.head_evidence_viable,
        reason=evidence_plan.head_evidence_reason,
    )
    output.write_text(follow_up_plan.model_dump_json(indent=2, exclude_unset=True))


def build_prompt(
    context: ReviewContext, follow_up_context_path: Path, rules: prompt_module.RepositoryRules
) -> str:
    follow_up_context = FollowUpContext.model_validate_json(follow_up_context_path.read_text())
    return _build_prompt_from_payload(context, follow_up_context, rules)


def _build_prompt_from_payload(
    context: ReviewContext, follow_up_context: FollowUpContext, rules: prompt_module.RepositoryRules
) -> str:
    model_payload = follow_up_context.model_dump(
        mode="json", exclude_unset=True, exclude={"thread_ids"}
    )
    return (
        "You are the bounded follow-up pass for Claude Code Review.\n"
        "\n"
        "You cannot inspect the repository, call tools, fetch GitHub data, post comments, "
        "or resolve threads. Use only the compact follow-up context below.\n"
        "\n"
        "Your job is to decide whether prior bot review threads are fixed by the supplied "
        "bounded evidence: the delta since the prior reviewed head, latest PR diff, "
        "current-HEAD thread excerpts, changed tests, and valid author rationale. Do not "
        "do a fresh full review. Do not raise new findings in code that was not already "
        "represented by a prior thread.\n"
        "\n"
        "For each unresolved thread:\n"
        "- mark it resolved only when the supplied bounded evidence clearly fixes the issue "
        "or the conversation contains a sound rationale\n"
        "- keep it unresolved only when the current-HEAD evidence or latest diff still "
        "demonstrates the issue\n"
        "- use needs_full_review when the bounded evidence is insufficient to judge a "
        "flow-sensitive or cross-file issue\n"
        "- never treat 'file not in latest diff' as evidence that a thread is unresolved; "
        "use the current-HEAD evidence for unchanged files\n"
        "- if the direct fix or regression test is outside the original comment hunk, use "
        "review_delta_since_prior_review and changed_test_files to decide whether the "
        "thread is fixed before requesting full review\n"
        "- a thread that asks for a test the repository rules forbid (a pinned literal the code "
        "defines, a third-party or framework guarantee, a failure that is already loud, a "
        "structural assertion) is answered by those rules: resolve it and name the rule in "
        "overall_assessment\n"
        "- an author reply citing a repository rule that the requested change would break is a "
        "sound rationale\n"
        "- refer to threads by item_id, first_comment_url, and path:line only; never invent or "
        "emit raw GitHub GraphQL thread IDs\n"
        "\n"
        "Answer with one JSON object matching this JSON Schema:\n"
        f"{json.dumps(FollowUpAnswer.model_json_schema())}\n"
        "\n"
        "overall_assessment is a short paragraph. An unresolved reason names the specific "
        "remaining issue; a needs_full_review reason says why the bounded evidence is "
        "insufficient.\n"
        "If all actionable prior bot threads are fixed or validly answered, verdict must be approve.\n"
        "If any actionable prior bot thread remains unresolved or needs full review, verdict "
        "must be changes-requested.\n"
        "\n"
        f"{prompt_module.rules_section(rules)}\n"
        "REVIEW CONTEXT:\n"
        f"{json.dumps({'mode': context.mode, 'reason': context.reason}, indent=2, sort_keys=True)}\n"
        "\n"
        "COMPACT FOLLOW-UP CONTEXT:\n"
        f"{json.dumps(model_payload, indent=2, sort_keys=True)}\n"
    )


def _resolve_thread(thread_id: str) -> None:
    query = """
    mutation($threadId: ID!) {
      resolveReviewThread(input: {threadId: $threadId}) {
        thread { id isResolved }
      }
    }
    """
    data = json.loads(
        run_gh(["api", "graphql", "-f", f"query={query}", "-f", f"threadId={thread_id}"])
    )
    try:
        resolved = data["data"]["resolveReviewThread"]["thread"]["isResolved"]
    except (KeyError, TypeError) as exc:
        raise RuntimeError(
            f"GitHub GraphQL response did not confirm resolution for `{thread_id}`."
        ) from exc
    if resolved is not True:
        raise RuntimeError(f"GitHub did not resolve review thread `{thread_id}`.")


def _post_summary(repository: str, pr_number: str, body: str) -> None:
    run_gh(["pr", "comment", pr_number, "--repo", repository, "--body", body])


def _summary_body(
    *,
    pr_number: str,
    context: ReviewContext,
    result: FollowUpAnswer,
    resolved: list[ThreadItem],
    unresolved: list[DecidedThread],
    needs_full_review: list[DecidedThread],
    failed_resolutions: list[str],
) -> str:
    verdict = _verdict(result, unresolved, needs_full_review, failed_resolutions)
    state = "all threads resolved" if verdict == "approve" else "threads need attention"
    lines = [
        SUMMARY_PREFIX,
        f"<!-- claude-review-verdict: {verdict} -->",
        "",
        f"## Follow-up review - {state}, {verdict}",
    ]
    # The same section the first-round renderer emits. A follow-up round is
    # still a review, and the profile is what its verdict is weighed against —
    # dropping it here left every round after the first arguing about severity
    # with the standard missing from the page.
    profile_lines = risk_profile_bullets(context.risk_profile)
    if profile_lines:
        lines.extend(["", "### Risk profile", "", *profile_lines])
    assessment_lines = _assessment_lines(result.overall_assessment)
    if assessment_lines:
        lines.extend(["", "### Assessment", "", *assessment_lines])
    lines.extend(["", "### Thread status", ""])
    lines.extend(
        _thread_status_table(
            resolved=resolved,
            unresolved=unresolved,
            needs_full_review=needs_full_review,
        )
    )
    if failed_resolutions:
        lines.extend(["", "### Follow-up Posting Issues", ""])
        for failure in failed_resolutions:
            lines.append(f"- {failure}")
    lines.extend(
        [
            "",
            "<sub>Follow-up used compact prior-thread context, latest PR diff, "
            "and bounded current-HEAD evidence for each open thread.</sub>",
        ]
    )
    return "\n".join(lines)


def _thread_status_table(
    *,
    resolved: list[ThreadItem],
    unresolved: list[DecidedThread],
    needs_full_review: list[DecidedThread],
) -> list[str]:
    rows = ["| Finding | Status |", "| --- | --- |"]
    if not resolved and not unresolved and not needs_full_review:
        rows.append("| None | :white_check_mark: No prior bot threads were open. |")
        return rows
    for item in resolved:
        rows.append(f"| {_table_cell(_finding_label(item))} | :white_check_mark: Resolved |")
    for item in unresolved:
        rows.append(
            f"| {_table_cell(_finding_label(item))} | :x: Open - {_table_cell(item.reason)} |"
        )
    for item in needs_full_review:
        rows.append(
            f"| {_table_cell(_finding_label(item))} | :warning: Needs full review - {_table_cell(item.reason)} |"
        )
    return rows


def _finding_label(item: ThreadItem) -> str:
    title = _finding_title(item.first_comment_body)
    location = _format_location(item)
    url = item.first_comment_url
    if url:
        title = f"[{title}]({url})"
    return f"{title}<br><sub>{location}</sub>"


def _finding_title(body: str) -> str:
    for line in body.splitlines():
        cleaned = _strip_markdown(line)
        if cleaned:
            return cleaned
    return "Prior review thread"


def _strip_markdown(value: str) -> str:
    cleaned = re.sub(r"<!--.*?-->", "", value)
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", cleaned)
    cleaned = re.sub(r"</?sub>", "", cleaned)
    cleaned = re.sub(r"[*_`]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or ""


def _format_location(item: ThreadItem) -> str:
    path = item.path or "unknown"
    line = item.line
    return f"`{path}:{line}`" if line else f"`{path}`"


def _table_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", "<br>")


def _assessment_lines(value: object) -> list[str]:
    text = str(value or "").strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9`_])", text)
    if len(sentences) > 1:
        return [f"- {sentence.strip()}" for sentence in sentences if sentence.strip()]
    return textwrap.wrap(text, width=100) or [text]


def _verdict(
    result: FollowUpAnswer,
    unresolved: list[DecidedThread],
    needs_full_review: list[DecidedThread],
    failed_resolutions: list[str],
) -> str:
    if unresolved or needs_full_review or failed_resolutions:
        return "changes-requested"
    return result.verdict


def validate_follow_up_result_decisions(
    follow_up_context: FollowUpContext,
    result: FollowUpAnswer,
) -> DecisionValidation:
    items_by_id = {item.item_id: item for item in follow_up_context.unresolved_threads}
    thread_ids = follow_up_context.thread_ids
    unresolved_reasons = {
        item.item_id: item.reason or "Still unresolved."
        for item in result.unresolved
        if item.item_id
    }
    full_review_reasons = {
        item.item_id: item.reason or "Bounded follow-up evidence was insufficient."
        for item in result.needs_full_review
        if item.item_id
    }
    validation_errors: list[str] = []
    for item_id in sorted(set(unresolved_reasons) - set(items_by_id)):
        validation_errors.append(f"Unknown unresolved item `{item_id}`.")
    for item_id in sorted(set(full_review_reasons) - set(items_by_id)):
        validation_errors.append(f"Unknown needs_full_review item `{item_id}`.")
    resolved_ids = set(result.resolved_item_ids)
    for item_id in sorted(resolved_ids - set(items_by_id)):
        validation_errors.append(f"Unknown resolved item `{item_id}`.")
    for item_id in sorted(resolved_ids & set(unresolved_reasons)):
        validation_errors.append(f"Item `{item_id}` was both resolved and unresolved.")
    for item_id in sorted(resolved_ids & set(full_review_reasons)):
        validation_errors.append(f"Item `{item_id}` was both resolved and needs_full_review.")
    for item_id in sorted(set(unresolved_reasons) & set(full_review_reasons)):
        validation_errors.append(f"Item `{item_id}` was both unresolved and needs_full_review.")
    for item_id in items_by_id:
        if (
            item_id not in resolved_ids
            and item_id not in unresolved_reasons
            and item_id not in full_review_reasons
        ):
            unresolved_reasons[item_id] = "No follow-up decision was returned."
    if validation_errors:
        for item_id in sorted(resolved_ids & set(items_by_id)):
            unresolved_reasons.setdefault(
                item_id,
                "Skipped resolution because follow-up result was invalid.",
            )

    resolved_items: list[ThreadItem] = []
    if not validation_errors:
        for item_id in sorted(resolved_ids - set(unresolved_reasons) - set(full_review_reasons)):
            if item_id in items_by_id:
                resolved_items.append(items_by_id[item_id])
    unresolved_items = _decided(items_by_id, unresolved_reasons)
    full_review_items = _decided(items_by_id, full_review_reasons)

    return DecisionValidation(
        resolved_items=resolved_items,
        unresolved_items=unresolved_items,
        needs_full_review_items=full_review_items,
        validation_errors=validation_errors,
        thread_ids=thread_ids,
    )


def _decided(items_by_id: dict[str, ThreadItem], reasons: dict[str, str]) -> list[DecidedThread]:
    decided: list[DecidedThread] = []
    for item_id, reason in reasons.items():
        if item_id in items_by_id:
            item = items_by_id[item_id]
            decided.append(DecidedThread(**item.model_dump(exclude_unset=True), reason=reason))
    return decided


def post_follow_up(context: ReviewContext, follow_up_context_path: Path, result_path: Path) -> None:
    repository = env("REPOSITORY")
    pr_number = env("PR_NUMBER")
    follow_up_context = FollowUpContext.model_validate_json(follow_up_context_path.read_text())
    result = FollowUpAnswer.model_validate_json(result_path.read_text())
    # The context the workflow writes carries no risk profile, so the section
    # the summary renders for it was never reachable in production. The
    # first-round renderer reads the profile off the PR body at this same
    # point; a follow-up round is weighed against the same standard, so it
    # reads it the same way rather than requiring the context to grow a field.
    if not context.risk_profile:
        profile = load_pr_risk_profile(repository, pr_number)
        if profile:
            context = context.model_copy(update={"risk_profile": profile})
    decision_validation = validate_follow_up_result_decisions(follow_up_context, result)
    validation_errors = decision_validation.validation_errors
    thread_ids = decision_validation.thread_ids

    resolved_items = []
    failed_resolutions = list(validation_errors)
    if not validation_errors:
        for item in decision_validation.resolved_items:
            item_id = item.item_id
            thread_id = thread_ids.get(item_id)
            if thread_id is None:
                failed_resolutions.append(f"Missing thread ID for resolved item `{item_id}`.")
                continue
            try:
                _resolve_thread(thread_id)
                resolved_items.append(item)
            except subprocess.CalledProcessError as exc:
                failed_resolutions.append(
                    f"{item.first_comment_url}: {(exc.stderr or exc.stdout).strip()}"
                )
            except RuntimeError as exc:
                failed_resolutions.append(f"{item.first_comment_url}: {exc}")
    unresolved_items = decision_validation.unresolved_items
    full_review_items = decision_validation.needs_full_review_items
    body = _summary_body(
        pr_number=pr_number,
        context=context,
        result=result,
        resolved=resolved_items,
        unresolved=unresolved_items,
        needs_full_review=full_review_items,
        failed_resolutions=failed_resolutions,
    )
    _post_summary(repository, pr_number, body)
    print(body)


def env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        print(f"Missing required environment variable: {name}")
        sys.exit(1)
    return value
