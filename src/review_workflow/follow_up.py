from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from review_workflow import prompt as prompt_module
from review_workflow.classify import is_test_file
from review_workflow.contract import finding_comment_blocking, run_gh
from review_workflow.git_environment import clean_git_env

if TYPE_CHECKING:
    from review_workflow.local_packet import ReviewContext

BOT_LOGINS = {"chatgpt-codex-connector", "github-actions", "github-actions[bot]"}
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
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={
            "description": "A prior thread the follow-up reviewer did not resolve, and why."
        },
    )

    item_id: str
    reason: str


class FollowUpAnswer(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={"description": "The follow-up reviewer's whole answer."},
    )

    verdict: Literal["approve", "changes-requested"]
    overall_assessment: str
    resolved_item_ids: list[str]
    unresolved: list[FollowUpDecision]
    needs_full_review: list[FollowUpDecision]


class PrSummary(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True)

    title: str
    body: str
    base_ref_name: str = Field(alias="baseRefName")
    head_ref_name: str = Field(alias="headRefName")
    base_ref_oid: str = Field(alias="baseRefOid")
    head_ref_oid: str = Field(alias="headRefOid")


class ThreadComment(BaseModel):
    author: str | None
    body: str
    created_at: str | None
    url: str | None
    path: str | None
    line: int | None


class HeadEvidence(BaseModel):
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
    item_id: str
    path: str | None
    line: int | None
    is_outdated: bool
    first_comment_url: str | None
    first_comment_body: str
    comments: list[ThreadComment]
    head_evidence: HeadEvidence | None = None


class DecidedThread(ThreadItem):
    reason: str


class EvidencePlan(BaseModel):
    head_evidence_viable: bool
    head_evidence_reason: str
    max_unresolved_threads: int
    max_head_evidence_chars: int
    head_evidence_chars: int
    head_sha: str | None = None


class FollowUpPlan(EvidencePlan):
    viable: bool
    reason: str


class ReviewDeltaUnavailable(BaseModel):
    available: Literal[False]
    reason: str
    base_sha: str | None
    head_sha: str | None


class ReviewDeltaAvailable(BaseModel):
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
    # Constraint: open PRs still hold review threads posted before the blocking marker; remove this fallback and its legacy-P3 test once none remain.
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
        has_reply = len(comments) > 1
        if not _thread_is_blocking(first) and not has_reply:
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
    # Constraint: a local follow-up reviews a head that is not pushed yet, so GitHub's headRefOid is stale.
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
    base_ref = pr.base_ref_name
    base_oid = pr.base_ref_oid
    head_oid = pr.head_ref_oid
    if not (base_ref and base_oid and head_oid):
        return run_gh(["pr", "diff", str(pr_number), "--repo", repo])

    # Constraint: `git fetch --depth` in a full checkout writes .git/shallow, which makes every linked worktree shallow and Moon's affected checks run every lane.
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
    # Constraint: the three-dot diff matches `gh pr diff` and GitHub's Files changed tab.
    return run_git(["diff", "--no-ext-diff", "--no-color", f"{base_oid}...{head_oid}"])


def plan_context(context: ReviewContext, output: Path) -> None:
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


def validate_follow_up_result_decisions(
    follow_up_context: FollowUpContext,
    result: FollowUpAnswer,
) -> DecisionValidation:
    items_by_id = {item.item_id: item for item in follow_up_context.unresolved_threads}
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
    resolved_ids = set(result.resolved_item_ids)
    validation_errors = _decision_errors(
        known_ids=set(items_by_id),
        resolved_ids=resolved_ids,
        unresolved_ids=set(unresolved_reasons),
        full_review_ids=set(full_review_reasons),
    )
    for item_id in items_by_id:
        if item_id not in resolved_ids | unresolved_reasons.keys() | full_review_reasons.keys():
            unresolved_reasons[item_id] = "No follow-up decision was returned."

    resolved_items: list[ThreadItem] = []
    if validation_errors:
        for item_id in sorted(resolved_ids & set(items_by_id)):
            unresolved_reasons.setdefault(
                item_id,
                "Skipped resolution because follow-up result was invalid.",
            )
    else:
        for item_id in sorted(resolved_ids - set(unresolved_reasons) - set(full_review_reasons)):
            if item_id in items_by_id:
                resolved_items.append(items_by_id[item_id])

    return DecisionValidation(
        resolved_items=resolved_items,
        unresolved_items=_decided(items_by_id, unresolved_reasons),
        needs_full_review_items=_decided(items_by_id, full_review_reasons),
        validation_errors=validation_errors,
        thread_ids=follow_up_context.thread_ids,
    )


def _decision_errors(
    *,
    known_ids: set[str],
    resolved_ids: set[str],
    unresolved_ids: set[str],
    full_review_ids: set[str],
) -> list[str]:
    return [
        *(
            f"Unknown unresolved item `{item_id}`."
            for item_id in sorted(unresolved_ids - known_ids)
        ),
        *(
            f"Unknown needs_full_review item `{item_id}`."
            for item_id in sorted(full_review_ids - known_ids)
        ),
        *(f"Unknown resolved item `{item_id}`." for item_id in sorted(resolved_ids - known_ids)),
        *(
            f"Item `{item_id}` was both resolved and unresolved."
            for item_id in sorted(resolved_ids & unresolved_ids)
        ),
        *(
            f"Item `{item_id}` was both resolved and needs_full_review."
            for item_id in sorted(resolved_ids & full_review_ids)
        ),
        *(
            f"Item `{item_id}` was both unresolved and needs_full_review."
            for item_id in sorted(unresolved_ids & full_review_ids)
        ),
    ]


def _decided(items_by_id: dict[str, ThreadItem], reasons: dict[str, str]) -> list[DecidedThread]:
    decided: list[DecidedThread] = []
    for item_id, reason in reasons.items():
        if item_id in items_by_id:
            item = items_by_id[item_id]
            decided.append(DecidedThread(**item.model_dump(exclude_unset=True), reason=reason))
    return decided
