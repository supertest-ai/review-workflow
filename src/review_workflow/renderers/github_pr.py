from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from review_workflow import contract
from review_workflow.local_markers import (
    CACHE_HASH_MARKER,
    FROM_CACHE_MARKER,
    LOCAL_HEAD_MARKER,
    LOCAL_SUMMARY_MARKER,
    LOCAL_VERDICT_MARKER,
    REPORT_SCHEMA_MARKER,
    REPORT_SOURCE_MARKER,
)
from review_workflow.report import DiffPosition, Finding, SpecialistResult, UnpostedFinding

if TYPE_CHECKING:
    from collections.abc import Sequence

    from review_workflow.follow_up import DecidedThread
    from review_workflow.run_artifact import DismissedFinding

SUMMARY_PREFIX = "<!-- claude-review-summary -->"
PRIORITY_RANK = {"P0": 4, "P1": 3, "P2": 2, "P3": 1}
SEVERITY_RANK = {"critical": 4, "high": 3, "medium": 2, "low": 1}
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9_`])")
RISK_PROFILE_MARKER = "<!-- risk-profile:v1 -->"
RISK_PROFILE_FIELDS = {
    "Risk tier": "risk_tier",
    "Worst credible failure": "worst_credible_failure",
    "Blast radius": "blast_radius",
    "Detection": "detection",
    "Recovery": "recovery",
    "Verification budget": "verification_budget",
    "Scope-growth trigger": "scope_growth_trigger",
}
RISK_PROFILE_REQUIRED_FIELDS = {
    "risk_tier",
    "worst_credible_failure",
    "verification_budget",
}
RISK_PROFILE_VALUE_CHARS = 300


@dataclass(slots=True)
class RenderContext:
    """The facts about a review that its summary comment reports.

    Not frozen: :func:`publish` fills in the risk profile it reads off the PR.
    """

    repo: str | None
    pr_number: int | None
    head_sha: str | None
    mode: str | None
    review_intent: str | None
    review_driver: str | None
    review_origin: str | None
    specialists: list[str]
    risk_profile: dict[str, str] | None = None
    skipped_specialists: dict[str, str] = field(default_factory=dict)


def build_summary(
    *,
    context: RenderContext,
    results: dict[str, SpecialistResult],
    findings: tuple[Finding, ...],
    missing: list[str],
    unparseable: list[str],
    posted: int,
    skipped: int,
    unposted: list[UnpostedFinding],
    failed: list[str],
    dismissed_findings: tuple[DismissedFinding, ...] = (),
    synthesis: dict[str, Any] | None = None,
    source: str = "remote",
    from_cache: bool = False,
    cache_hash: str | None = None,
    verdict: str | None = None,
    follow_up_unresolved: tuple[DecidedThread, ...] = (),
    follow_up_needs_full_review: tuple[DecidedThread, ...] = (),
) -> str:
    blocking_count = sum(1 for finding in findings if finding.blocking)
    # ``verdict`` is the authoritative packet verdict when the caller supplies
    # it (the local-post path passes ``summary["verdict"]``). Follow-up packets
    # carry no findings, so a findings-only recompute would always read
    # ``approve`` even when open threads make the real verdict
    # changes-requested — the contradiction the formal PR Review then exposes
    # (#2368). Fall back to the findings/synthesis recompute only when no
    # authoritative verdict is given.
    if verdict is None:
        verdict = "changes-requested" if blocking_count or missing or unparseable else "approve"
        if synthesis and synthesis.get("verdict") == "changes-requested":
            verdict = "changes-requested"

    lines = [
        SUMMARY_PREFIX,
        f"<!-- claude-review-verdict: {verdict} -->",
    ]
    if source == "local":
        lines.extend(
            [
                LOCAL_SUMMARY_MARKER,
                f"<!-- {REPORT_SCHEMA_MARKER}: 1 -->",
                f"<!-- {REPORT_SOURCE_MARKER}: local -->",
                f"<!-- {LOCAL_HEAD_MARKER}: {context.head_sha or 'unknown'} -->",
                f"<!-- {LOCAL_VERDICT_MARKER}: {verdict} -->",
                "<!-- review-workflow-renderer: github-pr -->",
                f"<!-- {FROM_CACHE_MARKER}: {str(from_cache).lower()} -->",
            ]
        )
        if from_cache and cache_hash:
            lines.append(f"<!-- {CACHE_HASH_MARKER}: {cache_hash} -->")
    lines.extend(
        [
            "",
            _summary_title(context, source) + ("  ⚡" if from_cache else ""),
            "",
            (
                f"Verdict: **{verdict}**. "
                f"{blocking_count} blocking finding(s), {len(findings)} active finding(s), "
                f"{len(dismissed_findings)} dismissed finding(s)."
            ),
        ]
    )
    risk_profile = risk_profile_bullets(context.risk_profile)
    if risk_profile:
        lines.extend(["", "### Risk profile", "", *risk_profile])
    provenance = review_provenance(context=context, from_cache=from_cache, verdict=verdict)
    if provenance:
        lines.extend(["", "### Review provenance", "", *provenance])
    assessment = assessment_bullets(synthesis.get("overall_assessment") if synthesis else "")
    if assessment:
        lines.extend(["", "### Assessment", "", *assessment])
    outcomes = specialist_outcome_rows(context.specialists, results, context.skipped_specialists)
    if outcomes:
        lines.extend(["", "### Specialists", "", *outcomes])
    if follow_up_unresolved or follow_up_needs_full_review:
        lines.extend(
            [
                "",
                "### Follow-Up Thread Status",
                "",
                *follow_up_thread_rows(
                    unresolved=follow_up_unresolved,
                    needs_full_review=follow_up_needs_full_review,
                ),
            ]
        )
    lines.extend(
        [
            "",
            (
                f"Inline comments: {posted} posted, {skipped} already present, "
                f"{len(unposted)} not inline-postable, {len(failed)} failed."
            ),
            "",
            "### Blocking Findings",
            "",
            *finding_rows(findings, blocking=True),
            "",
            "### Non-Blocking Findings",
            "",
            *finding_rows(findings, blocking=False),
        ]
    )
    if dismissed_findings:
        lines.extend(
            ["", "### Dismissed Findings", "", *dismissed_finding_rows(dismissed_findings)]
        )
    if missing or unparseable or failed:
        lines.extend(["", "### Aggregation Issues", ""])
        for specialist in missing:
            lines.append(f"- Missing compact result for `{specialist}`.")
        for specialist in unparseable:
            lines.append(f"- Compact result for `{specialist}` was unparseable.")
        for failure in failed:
            lines.append(f"- Failed to post inline comment: {failure}")
    if unposted:
        lines.extend(["", "### Inline Comment Notes", ""])
        for item in unposted:
            lines.append(
                "- Could not attach inline comment for "
                f"`{item.finding.file}:{item.finding.line}`: {item.reason}"
            )
    return "\n".join(lines)


def specialist_outcome_rows(
    specialists: Sequence[str],
    results: dict[str, SpecialistResult],
    skipped: dict[str, str],
) -> list[str]:
    """One line per specialist: what it concluded, or why it did not run."""

    rows: list[str] = []
    for name in specialists:
        result = results.get(name)
        if result is None:
            outcome = "no result"
        elif result.status == "cannot_review":
            outcome = "refused: " + " ".join((result.reason or "").split())
        elif result.status == "unparseable":
            outcome = "unparseable result"
        elif result.findings:
            blocking = sum(1 for finding in result.findings if finding.blocking)
            outcome = f"{len(result.findings)} finding(s), {blocking} blocking"
        else:
            outcome = "passed"
        rows.append(f"- `{name}`: {outcome}")
    rows.extend(f"- `{name}`: skipped, {reason}" for name, reason in skipped.items())
    return rows


def review_provenance(*, context: RenderContext, from_cache: bool, verdict: str) -> list[str]:
    """Explain a cache hit without overstating the history it preserves.

    The cached packet records the final pass, not every prior fix iteration.
    Surface the producer and final-pass coverage that we can prove, while only
    using the stronger "converged locally" wording for an approved packet that
    was actually produced outside GitHub Actions.
    """

    if not from_cache:
        return []

    origin = context.review_origin or "unknown"
    if origin == "local" and verdict == "approve":
        lines = [
            "Review converged locally during development. CI restored the approved "
            "packet from Moon's remote cache, so it did not repeat the model-backed review."
        ]
    elif origin == "local":
        lines = [
            "This review ran locally during development. CI restored the packet from "
            "Moon's remote cache instead of repeating the model-backed review."
        ]
    else:
        lines = ["CI restored a previously completed review from Moon's remote cache."]

    details: list[str] = []
    driver = context.review_driver
    if driver:
        details.append(f"`{driver}` driver")
    intent = (context.review_intent or "").replace("-", " ")
    if intent:
        details.append(intent)
    specialists = [item for item in context.specialists if item]
    if specialists:
        details.append(", ".join(f"`{item}`" for item in specialists))
    if details:
        lines.append("Final pass: " + " · ".join(details) + ".")
    return lines


def publish(
    *,
    repository: str,
    pr_number: str,
    head_sha: str,
    context: RenderContext,
    results: dict[str, SpecialistResult],
    findings: tuple[Finding, ...],
    missing: list[str],
    unparseable: list[str],
    dismissed_findings: tuple[DismissedFinding, ...] = (),
    synthesis: dict[str, Any] | None = None,
    source: str = "remote",
    from_cache: bool = False,
    cache_hash: str | None = None,
    verdict: str | None = None,
    follow_up_unresolved: tuple[DecidedThread, ...] = (),
    follow_up_needs_full_review: tuple[DecidedThread, ...] = (),
) -> str:
    render_context = context.__replace__()
    if not render_context.risk_profile:
        profile = load_pr_risk_profile(repository, pr_number)
        if profile:
            render_context.risk_profile = profile
    existing = existing_inline_comments(repository, pr_number)
    positions = pr_diff_positions(repository, pr_number)
    posted = 0
    skipped = 0
    unposted: list[UnpostedFinding] = []
    failed: list[str] = []
    pending: list[tuple[Finding, DiffPosition]] = []
    seen = set(existing)
    for finding in findings:
        position = comment_position(finding, positions)
        if position is None:
            reason = (
                "line is not present in the PR diff, or maps to both sides "
                "without enough context to choose safely"
            )
            unposted.append(UnpostedFinding(finding=finding, reason=reason))
            continue
        key = (finding.file, position.side, position.line, finding.comment_body)
        if key in seen:
            skipped += 1
            continue
        seen.add(key)
        pending.append((finding, position))

    if pending:
        try:
            post_inline_review(
                repository=repository,
                pr_number=pr_number,
                head_sha=head_sha,
                comments=pending,
            )
            posted += len(pending)
        except subprocess.CalledProcessError:
            for finding, position in pending:
                try:
                    post_inline_comment(
                        repository=repository,
                        pr_number=pr_number,
                        head_sha=head_sha,
                        finding=finding,
                        position=position,
                    )
                    posted += 1
                except subprocess.CalledProcessError as exc:
                    failed.append(
                        f"{finding.file}:{finding.line}: {(exc.stderr or exc.stdout).strip()}"
                    )

    summary = build_summary(
        context=render_context,
        results=results,
        findings=findings,
        missing=missing,
        unparseable=unparseable,
        posted=posted,
        skipped=skipped,
        unposted=unposted,
        failed=failed,
        dismissed_findings=dismissed_findings,
        synthesis=synthesis,
        source=source,
        from_cache=from_cache,
        cache_hash=cache_hash,
        verdict=verdict,
        follow_up_unresolved=follow_up_unresolved,
        follow_up_needs_full_review=follow_up_needs_full_review,
    )
    post_summary(repository, pr_number, summary)
    return summary


def parse_risk_profile(body: str) -> dict[str, str]:
    """Extract the bounded :code:`risk-profile:v1` fields from a PR body."""

    marker_index = body.find(RISK_PROFILE_MARKER)
    if marker_index < 0:
        return {}
    section = body[marker_index + len(RISK_PROFILE_MARKER) :]
    profile: dict[str, str] = {}
    in_profile = False
    for raw_line in section.splitlines():
        line = raw_line.strip()
        if line == "## Risk profile":
            in_profile = True
            continue
        if in_profile and line.startswith("## "):
            break
        if not in_profile or not line.startswith("- "):
            continue
        label, separator, value = line[2:].partition(":")
        field = RISK_PROFILE_FIELDS.get(label.strip())
        normalized = " ".join(value.split())[:RISK_PROFILE_VALUE_CHARS]
        if separator and field and normalized:
            profile[field] = normalized
    if not RISK_PROFILE_REQUIRED_FIELDS.issubset(profile):
        return {}
    return profile


def load_pr_risk_profile(repository: str, pr_number: str) -> dict[str, str]:
    """Fetch optional PR risk metadata without making summary publication depend on it."""

    try:
        body = contract.run_gh(
            ["api", f"repos/{repository}/pulls/{pr_number}", "--jq", ".body"],
            timeout_seconds=20,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return {}
    return parse_risk_profile(body)


def risk_profile_bullets(value: object) -> list[str]:
    if not isinstance(value, dict):
        return []
    profile = {str(key): str(item) for key, item in value.items() if str(item).strip()}
    if not RISK_PROFILE_REQUIRED_FIELDS.issubset(profile):
        return []
    bullets = [
        f"- Tier: **{profile['risk_tier']}**",
        f"- Worst credible failure: {profile['worst_credible_failure']}",
    ]
    detection = profile.get("detection")
    recovery = profile.get("recovery")
    if detection or recovery:
        bullets.append(
            f"- Detection / recovery: {detection or 'unspecified'}; {recovery or 'unspecified'}"
        )
    bullets.append(f"- Verification budget: {profile['verification_budget']}")
    if profile.get("scope_growth_trigger"):
        bullets.append(f"- Scope-growth trigger: {profile['scope_growth_trigger']}")
    return bullets


def pr_diff_positions(
    repository: str, pr_number: str
) -> dict[tuple[str, int], tuple[DiffPosition, ...]]:
    files = contract.gh_paginated_list(f"repos/{repository}/pulls/{pr_number}/files?per_page=100")
    positions: dict[tuple[str, int], list[DiffPosition]] = {}
    for file in files:
        path = str(file.get("filename") or "")
        patch = file.get("patch")
        if not path or not isinstance(patch, str):
            continue
        for position in parse_patch_positions(path, patch):
            positions.setdefault((position.path, position.line), []).append(position)
    return {key: tuple(value) for key, value in positions.items()}


def parse_patch_positions(path: str, patch: str) -> tuple[DiffPosition, ...]:
    positions: list[DiffPosition] = []
    old_line = 0
    new_line = 0
    for raw_line in patch.splitlines():
        if raw_line.startswith("@@ "):
            old_line, new_line = _parse_hunk_header(raw_line)
            continue
        if not raw_line or raw_line.startswith("\\"):
            continue

        marker = raw_line[0]
        text = raw_line[1:]
        match marker:
            case " ":
                positions.append(DiffPosition(path=path, line=new_line, side="RIGHT", text=text))
                old_line += 1
                new_line += 1
            case "+":
                positions.append(DiffPosition(path=path, line=new_line, side="RIGHT", text=text))
                new_line += 1
            case "-":
                positions.append(DiffPosition(path=path, line=old_line, side="LEFT", text=text))
                old_line += 1
            case _:
                pass
    return tuple(positions)


def comment_position(
    finding: Finding,
    positions: dict[tuple[str, int], tuple[DiffPosition, ...]],
) -> DiffPosition | None:
    candidates = positions.get((finding.file, finding.line), ())
    if not candidates:
        return None

    sides = {candidate.side for candidate in candidates}
    if len(sides) == 1:
        return candidates[0]

    matching = [
        candidate for candidate in candidates if _position_text_matches_finding(candidate, finding)
    ]
    matching_sides = {candidate.side for candidate in matching}
    if len(matching_sides) == 1:
        return matching[0]
    # Fallback: when sides remain ambiguous, prefer RIGHT (the post-change
    # line). Reviewers cite NEW line numbers in their findings, so RIGHT is
    # almost always the intended side. Better to inline-comment on the new
    # line than gracefully degrade to a text-list note.
    right_candidates = [c for c in candidates if c.side == "RIGHT"]
    if right_candidates:
        return right_candidates[0]
    return None


def existing_inline_comments(repository: str, pr_number: str) -> set[tuple[str, str, int, str]]:
    comments = contract.gh_paginated_list(
        f"repos/{repository}/pulls/{pr_number}/comments?per_page=100"
    )
    existing: set[tuple[str, str, int, str]] = set()
    for comment in comments:
        if comment.get("user", {}).get("login") not in contract.BOT_LOGINS:
            continue
        side = str(comment.get("side") or "RIGHT")
        line = comment.get("line") or comment.get("original_line")
        if not line:
            continue
        existing.add((str(comment.get("path")), side, int(line), str(comment.get("body"))))
    return existing


def post_inline_review(
    *,
    repository: str,
    pr_number: str,
    head_sha: str,
    comments: Sequence[tuple[Finding, DiffPosition]],
) -> None:
    """Publish all mapped inline findings in a single COMMENT pull-request review."""
    payload = {
        "commit_id": head_sha,
        "event": "COMMENT",
        "comments": [
            {
                "path": finding.file,
                "line": position.line,
                "side": position.side,
                "body": finding.comment_body,
            }
            for finding, position in comments
        ],
    }
    contract.run_gh(
        [
            "api",
            "--method",
            "POST",
            f"repos/{repository}/pulls/{pr_number}/reviews",
            "--input",
            "-",
        ],
        input_text=json.dumps(payload),
    )


def post_inline_comment(
    *,
    repository: str,
    pr_number: str,
    head_sha: str,
    finding: Finding,
    position: DiffPosition,
) -> None:
    contract.run_gh(
        [
            "api",
            "--method",
            "POST",
            f"repos/{repository}/pulls/{pr_number}/comments",
            "-f",
            f"body={finding.comment_body}",
            "-f",
            f"commit_id={head_sha}",
            "-f",
            f"path={finding.file}",
            "-F",
            f"line={position.line}",
            "-f",
            f"side={position.side}",
        ]
    )


def post_summary(repository: str, pr_number: str, body: str) -> None:
    contract.run_gh(
        [
            "pr",
            "comment",
            pr_number,
            "--repo",
            repository,
            "--body",
            body,
        ]
    )


def assessment_bullets(assessment: object) -> list[str]:
    text = str(assessment or "").strip()
    if not text:
        return []
    paragraphs = [paragraph.strip() for paragraph in text.splitlines() if paragraph.strip()]
    sentences: list[str] = []
    for paragraph in paragraphs:
        sentences.extend(
            sentence.strip()
            for sentence in SENTENCE_BOUNDARY_RE.split(paragraph)
            if sentence.strip()
        )
    return [f"- {sentence}" for sentence in sentences]


def finding_rows(findings: tuple[Finding, ...], *, blocking: bool) -> list[str]:
    rows = ["| Priority | Specialist | File | Finding |", "|---|---|---|---|"]
    selected = [finding for finding in findings if finding.blocking is blocking]
    if not selected:
        return ["None."]
    for finding in selected:
        rows.append(
            "| {priority} | {specialist} | `{file}:{line}` | {title} |".format(
                priority=finding.priority,
                specialist=finding.specialist,
                file=finding.file,
                line=finding.line,
                title=finding.title.replace("|", "\\|"),
            )
        )
    return rows


def dismissed_finding_rows(dismissed_findings: Sequence[DismissedFinding]) -> list[str]:
    """The table of dismissed findings every review surface renders."""

    rows = [
        "| Priority | Specialist | File | Finding | Rationale |",
        "|---|---|---|---|---|",
    ]
    for dismissed in dismissed_findings:
        finding = dismissed.finding
        rows.append(
            f"| {_escape_table_cell(finding.priority)} | {_escape_table_cell(finding.specialist)} | `{_escape_table_cell(finding.file)}:{finding.line}` | {_escape_table_cell(finding.title or finding.issue)} | {_escape_table_cell(dismissed.rationale)} |"
        )
    return rows


def follow_up_thread_rows(
    *,
    unresolved: tuple[DecidedThread, ...],
    needs_full_review: tuple[DecidedThread, ...],
) -> list[str]:
    rows: list[str] = []
    for item in unresolved:
        rows.append(_follow_up_thread_row(item, "unresolved", "Still unresolved."))
    for item in needs_full_review:
        rows.append(
            _follow_up_thread_row(
                item, "needs full review", "Bounded follow-up evidence was insufficient."
            )
        )
    return rows


def _follow_up_thread_row(item: DecidedThread, status: str, default_reason: str) -> str:
    reason = (item.reason or default_reason).replace("\n", " ")
    location = _follow_up_thread_location(item)
    url = item.first_comment_url
    suffix = f" ([thread]({url}))" if url else ""
    return f"- {location} {status}: {reason}{suffix}"


def _follow_up_thread_location(item: DecidedThread) -> str:
    path = item.path or "unknown"
    line = item.line
    return f"`{path}:{line}`" if line else f"`{path}`"


def _escape_table_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _summary_title(context: RenderContext, source: str) -> str:
    label = "Review" if source == "local" else "Aggregate Review"
    return f"## {label} - PR #{context.pr_number}"


def _position_text_matches_finding(position: DiffPosition, finding: Finding) -> bool:
    haystack = f"{finding.title}\n{finding.issue}\n{finding.comment_body}".lower()
    words = {
        word.lower()
        for word in position.text.replace("`", " ").replace("(", " ").split()
        if len(word) >= 4 and any(character.isalpha() for character in word)
    }
    return any(word in haystack for word in words)


def _parse_hunk_header(header: str) -> tuple[int, int]:
    old_part, new_part = header.split(" ")[1:3]
    return _hunk_start(old_part), _hunk_start(new_part)


def _hunk_start(part: str) -> int:
    return int(part[1:].split(",", 1)[0])
