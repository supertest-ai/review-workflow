"""LLM-mediated triage of which specialist reviewers to engage.

Deciding who reviews a diff is a semantic question — path-based proxies
systematically miss the high-value catches (a "pure rendering" change
that leaks PII into a log; a config-only edit that flips a behavior).
This module runs a single cheap model call that reads the diff against
each candidate specialist's *semantic concern*, then answers with an
engage/skip verdict per specialist. The packet builder filters the
specialist list to the engaged subset, so non-engaged specialists are
never spawned.

The conservative default is skip. engage=true requires the model to
name a specific concern from the diff. Skipping a non-implicated
specialist costs nothing; engaging one that finds nothing burns tokens.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, ValidationError, with_config

from review_workflow.prompt import scoped_rules_section
from review_workflow.routing import CLARITY, DEFAULT_FULL_SPECIALISTS, DELTA

if TYPE_CHECKING:
    from review_workflow.local_packet import PrPayload, ReviewContext, ReviewDecisionRecord
    from review_workflow.prompt import RepositoryRules


class TriageParseError(ValueError):
    """Raised when a triage response can't be parsed into engagement verdicts."""


@with_config(ConfigDict(extra="forbid", strict=True))
@dataclass(frozen=True)
class TriageEntry:
    specialist: str
    engage: bool
    reason: str


class TriageAnswer(BaseModel):
    """The triage reviewer's whole answer."""

    model_config = ConfigDict(extra="forbid", strict=True)

    verdicts: list[TriageEntry]


class TriageAudit(BaseModel):
    """The contents of review-triage.json: which candidate specialists triage engaged, and why."""

    candidates: list[str]
    engaged: list[str]
    skipped: list[str]
    reasons: dict[str, str]
    model_invoked: bool | None = None
    reason: str | None = None
    driver: str | None = None


SPECIALIST_CONCERNS: dict[str, str] = {
    "security": (
        "untrusted input crossing a trust boundary; secrets or credentials "
        "appearing in new code paths; changes to what is persisted, logged, or "
        "returned; auth/authz decisions. Personal data carried where it does "
        "not belong is the compliance lens, not this one."
    ),
    "compliance": (
        "whether we may hold, move, log or keep the personal data the diff "
        "touches, as distinct from whether an attacker could reach it: a field, "
        "log line, trace attribute or outbound payload carrying personal data "
        "its reader does not need; a new store, bucket, export or third-party "
        "record that deleting an account cannot reach; user content "
        "flowing into evaluation, training or another customer's view; egress "
        "to a processor the diff does not name; a staff, support or debug path "
        "reading a person's data without recording who read it; an IAM grant or "
        "role wider than its caller needs."
    ),
    "behavior": (
        "base-vs-head regressions (an input where base succeeds and head fails or "
        "diverges unexpectedly); does the changed code do what the PR claims; "
        "logic errors, inverted conditions, off-by-one, wrong data flow; edge "
        "cases visible in the diff."
    ),
    "runtime": (
        "exceptions, crashes, null/empty cases, swallowed errors; async "
        "ordering, races, lifecycle, retries, timeouts; resource cleanup after "
        "partial failure; ownership of writable temporary paths and artifacts "
        "across concurrent runs or linked worktrees, including in tests and scripts."
    ),
    "schema": (
        "type and contract precision at API and module boundaries; "
        "request/response shapes; frontend/backend contract drift; Pydantic "
        "field choices, missing validators, inappropriate optionality."
    ),
    "tests": (
        "tests the diff adds, changes or deletes, judged against the repository's "
        "testing rules: pinned literals, third-party or framework behavior, structural "
        "assertions, over-mocked or self-referential tests; changed behavior whose "
        "regression would escape silently with nothing covering it."
    ),
    "economy": (
        "whether what the diff added earns its place: abstraction with one "
        "implementation, layers that only forward, options nobody varies, and "
        "comments or docstrings that restate the code, narrate history, or "
        "argue a rejected alternative — every finding deletes or collapses."
    ),
    "coherence": (
        "did the change land completely — a rename or replacement applied to "
        "some call sites but not all, code orphaned by the change, a removal "
        "that leaves infra, env samples, tasks, or alerts behind, work "
        "deferred to a bare TODO; code-level backwards-compatibility "
        "scaffolding (import shims, signature wrappers, legacy branches, "
        "compat flags) kept without named coexistence evidence, as distinct "
        "from legitimate compatibility with data already persisted or in "
        "flight; a change that violates or falsifies a rule in the scoped "
        "AGENTS.md or CLAUDE.md chain governing the files it touches, or "
        "establishes a local convention without recording it there; "
        "architecture docs and READMEs left contradicting the code, or a "
        "decision superseded without recording it."
    ),
    "architecture": (
        "documented architecture violations; cross-cutting concerns introduced "
        "without strategy; unnecessary coupling between previously independent "
        "components; functionality placed in the wrong component; the "
        "consumer could derive the same fact from inputs it already receives; "
        "state in the wrong place — a function reading or writing module-level "
        "mutable state, a side effect in a query-shaped function, per-request or "
        "per-session state held at module scope without a stated process "
        "boundary; dependency direction — class-name string matching or a "
        "hasattr ladder standing in for a type the code could import, a types "
        "or utility module reaching into a service or DI container."
    ),
    "design": (
        "frontend design system fidelity against the system the repository "
        "documents for the changed files; raw colors, edited primitives, "
        "hardcoded spacing instead of tokens."
    ),
}
"""The concerns each specialist reviewer engages on, keyed by specialist name."""


# Fail loud at import if SPECIALIST_CONCERNS drifts from the canonical list.
# A new specialist added to DEFAULT_FULL_SPECIALISTS without its concern lens
# would otherwise be silently skipped during triage — exactly the
# "fail loud on our mistakes" violation flagged in PR #1738 review.
_MISSING_CONCERNS = tuple(
    s for s in DEFAULT_FULL_SPECIALISTS if s != CLARITY and s not in SPECIALIST_CONCERNS
)
if _MISSING_CONCERNS:
    raise RuntimeError(
        f"triage.SPECIALIST_CONCERNS is missing entries for: {_MISSING_CONCERNS}. "
        "Add a concern lens describing what each specialist looks for, or "
        "remove the specialist from DEFAULT_FULL_SPECIALISTS."
    )
del _MISSING_CONCERNS


def candidates(decision: ReviewDecisionRecord) -> tuple[str, ...]:
    """The specialists triage decides on. Clarity, delta, and prior blocking owners stay fixed."""
    prior = decision.prior_review_context
    fixed = {CLARITY, DELTA, *(prior.blocking_finding_owners() if prior is not None else ())}
    return tuple(item for item in decision.specialists if item and item not in fixed)


def build_triage_prompt(
    *,
    context: ReviewContext,
    pr_payload: PrPayload | None,
    candidates: tuple[str, ...],
    rules: RepositoryRules,
) -> str:
    """Build the single-call triage prompt.

    The prompt enumerates each candidate specialist with its semantic
    concern (not file patterns) and asks for a :class:`TriageAnswer` naming
    every candidate. The repository's concerns replace a candidate's default lens.
    """

    repo = context.repo
    head_sha = context.head_sha
    pr_number = context.pr_number
    if pr_number is not None:
        target = f"PR #{pr_number}"
    else:
        target_label = context.branch or context.target_id or "unknown"
        target = f"branch `{target_label}`"

    title = ""
    body = ""
    diff = ""
    if pr_payload is not None:
        title = pr_payload.pr.title
        body = pr_payload.pr.body
        diff = pr_payload.diff

    lenses = {**SPECIALIST_CONCERNS, **rules.triage_concerns}
    unknown = tuple(specialist for specialist in candidates if specialist not in lenses)
    if unknown:
        raise ValueError(
            f"triage cannot describe specialists with no concern lens: {unknown}. "
            "Add them to SPECIALIST_CONCERNS or drop them from the candidate set."
        )
    concern_lines = "\n".join(f"- {specialist}: {lenses[specialist]}" for specialist in candidates)

    return f"""You are the triage step in a parallel code review pipeline.

REPO: {repo}
TARGET: {target}  (head: {head_sha})

REVIEW TITLE: {title}

REVIEW DESCRIPTION:
{body or "(no description)"}

REVIEW DIFF:
{diff or "(empty diff)"}

{scoped_rules_section(rules)}---

A set of specialist reviewers can be engaged on this diff. Each applies a different lens:

{concern_lines}

Your job: decide, for each specialist, whether the diff contains anything in that specialist's lens worth their review.

POLICY:
- The default for every specialist is engage=false. Skip is safe; running a specialist that finds nothing wastes tokens.
- engage=true is justified only when you can name a specific, concrete concern in the diff that maps to that specialist's lens. "Could conceivably be relevant" is not enough.
- The reason field must be one short sentence: when engage=true, point at the specific concern; when engage=false, name what was looked for and not found.

Answer with one JSON object matching this JSON Schema, with one verdict for each of {", ".join(candidates)}:

{json.dumps(TriageAnswer.model_json_schema())}
"""


def parse_triage_result(
    text: str,
    *,
    expected: tuple[str, ...] | None = None,
) -> dict[str, TriageEntry]:
    """Per-specialist engagement verdicts from a triage answer.

    When *expected* is supplied, missing specialists default to skip with a
    synthetic reason — never to silent engage.
    """

    try:
        answer = TriageAnswer.model_validate_json(text)
    except ValidationError as exc:
        raise TriageParseError(str(exc)) from exc
    result = {entry.specialist: entry for entry in answer.verdicts}
    for specialist in expected or ():
        if specialist not in result:
            result[specialist] = TriageEntry(
                specialist=specialist,
                engage=False,
                reason="missing from triage response; treating as skip",
            )
    return result


def apply_triage(
    *,
    decision: ReviewDecisionRecord,
    triage: dict[str, TriageEntry],
) -> ReviewDecisionRecord:
    """Filter :code:`decision.specialists` to the engaged subset plus fixed specialists.

    A no-op for non-specialist modes (follow_up, no_review, ignored_event).
    For first and escalated modes, returns a new decision with
    :code:`decision.specialists` narrowed to the engaged candidates plus every
    planned specialist triage does not decide on (original order preserved),
    and a :code:`decision.triage` audit payload recording every candidate's
    engage/skip outcome and reason.
    """

    if decision.mode not in {"first", "escalated"}:
        return decision

    triaged = list(candidates(decision))
    triaged_set = set(triaged)

    engaged: list[str] = []
    skipped: list[str] = []
    reasons: dict[str, str] = {}
    for specialist in triaged:
        entry = triage.get(specialist)
        if entry is None:
            skipped.append(specialist)
            reasons[specialist] = "no triage verdict; treating as skip"
            continue
        reasons[specialist] = entry.reason
        if entry.engage:
            engaged.append(specialist)
        else:
            skipped.append(specialist)

    engaged_set = set(engaged)
    selected = [
        item
        for item in decision.specialists
        if item and (item not in triaged_set or item in engaged_set)
    ]
    return decision.model_copy(
        update={
            "specialists": selected,
            "triage": TriageAudit(
                candidates=triaged, engaged=engaged, skipped=skipped, reasons=reasons
            ),
        }
    )
