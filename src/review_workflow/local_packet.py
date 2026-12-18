from __future__ import annotations

import shutil
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from review_workflow import clarity, diff_findings, follow_up, governance, routing
from review_workflow import prompt as prompt_module
from review_workflow.classify import (
    EscalationTrigger,
    ReviewIntent,
    ReviewMode,
    ReviewVerdict,
    _review_intent,
)
from review_workflow.extract_result import (
    NormalizedFinding,  # noqa: TC001 — pydantic resolves field annotations at class creation
)
from review_workflow.follow_up import (  # noqa: TC001 — pydantic resolves field annotations at class creation
    FollowUpPlan,
    PrSummary,
)
from review_workflow.routing import CLARITY, DEFAULT_FULL_SPECIALISTS, DELTA
from review_workflow.triage import (
    TriageAudit,  # noqa: TC001 — pydantic resolves field annotations at class creation
)

if TYPE_CHECKING:
    from review_workflow.classify import ReviewDecision

DEFAULT_PACKET_DIR = Path("/tmp/review-workflow-packet")

PacketKind = Literal["specialist", "follow_up", "none"]


class DiffStat(BaseModel):
    """Line and file totals of the change a decision classified."""

    files: int
    additions: int
    deletions: int
    changed_lines: int
    new_files: int
    new_code_files: int
    production_additions: int
    test_only_change: bool


class ChangedFileRecord(BaseModel):
    """One changed file as review-decision.json records it."""

    filename: str
    status: str
    additions: int
    deletions: int
    is_test: bool


class CommitRecord(BaseModel):
    """One commit since the last review as review-decision.json records it."""

    oid: str
    message: str
    committed_at: str


class RejectedPrior(BaseModel):
    """The recorded run a pass could not converge from."""

    run_id: str
    head_sha: str | None
    verdict: str | None
    completed_at: str


class PriorFinding(BaseModel):
    """A finding a prior run raised, carried into the next round with what became of it."""

    id: str
    specialist: str
    priority: str
    file: str
    line: int
    title: str
    issue: str
    blocking: bool
    disposition: Literal["open", "declined"]
    rationale: str | None = None


_OWNER_SPECIALISTS: frozenset[str] = (frozenset(DEFAULT_FULL_SPECIALISTS) - {CLARITY}) | {DELTA}


class PriorReviewContext(BaseModel):
    """The prior run a convergence pass continues from, as its decision records it."""

    run_id: str
    head_sha: str | None
    review_tree_sha: str | None
    verdict: str | None
    completed_at: str
    findings: list[PriorFinding]

    def blocking_finding_owners(self) -> tuple[str, ...]:
        """Specialists that own a blocking finding on a failed prior review."""
        if self.verdict != "changes-requested":
            return ()
        owners: list[str] = []
        for item in self.findings:
            if not item.blocking:
                continue
            specialist = item.specialist.strip()
            if specialist in _OWNER_SPECIALISTS and specialist not in owners:
                owners.append(specialist)
        return tuple(owners)


class ReviewDecisionRecord(BaseModel):
    """The contents of review-decision.json: a classified decision and what later steps added."""

    mode: ReviewMode
    review_intent: ReviewIntent
    reason: str
    specialists: list[str]
    prior_bot_inline_comments: int
    prior_bot_pr_comments: int
    latest_bot_verdict: ReviewVerdict | None
    latest_bot_activity: str | None
    base_sha: str | None
    head_sha: str
    compare_capped: bool
    diffstat: DiffStat
    files: list[ChangedFileRecord]
    commits_since_review: list[CommitRecord]
    follow_up_plan: FollowUpPlan | None = None
    baseline_miss_cause: str | None = None
    rejected_prior: RejectedPrior | None = None
    prior_review_context: PriorReviewContext | None = None
    triage: TriageAudit | None = None
    escalation_trigger: EscalationTrigger | None = None

    @classmethod
    def from_decision(cls, decision: ReviewDecision) -> ReviewDecisionRecord:
        """The record of a classified decision, before any later step adds to it."""

        record = cls(
            mode=decision.mode,
            review_intent=decision.review_intent or _review_intent(decision.mode),
            reason=decision.reason,
            specialists=list(decision.specialists),
            prior_bot_inline_comments=decision.prior_bot_inline_comments,
            prior_bot_pr_comments=decision.prior_bot_pr_comments,
            latest_bot_verdict=decision.latest_bot_verdict,
            latest_bot_activity=decision.latest_bot_activity,
            base_sha=decision.base_sha,
            head_sha=decision.head_sha,
            compare_capped=decision.compare_capped,
            diffstat=DiffStat(
                files=len(decision.files),
                additions=decision.additions,
                deletions=decision.deletions,
                changed_lines=decision.changed_lines,
                new_files=len(decision.new_files),
                new_code_files=len(decision.new_code_files),
                production_additions=decision.production_additions,
                test_only_change=decision.test_only_change,
            ),
            files=[
                ChangedFileRecord(
                    filename=file.filename,
                    status=file.status,
                    additions=file.additions,
                    deletions=file.deletions,
                    is_test="tests" in PurePosixPath(file.filename).parts[:-1],
                )
                for file in decision.files
            ],
            commits_since_review=[
                CommitRecord(
                    oid=commit.oid, message=commit.message, committed_at=commit.committed_at
                )
                for commit in decision.commits_since_review
            ],
        )
        if decision.escalation_trigger is not None:
            record.escalation_trigger = decision.escalation_trigger
        return record


class ReviewContext(BaseModel):
    """The contents of review-context.json: what a pass reviews and the decision behind it."""

    repo: str
    repo_owner: str
    repo_name: str
    pr_number: int | None
    target_id: str | None
    target_type: str | None
    branch: str | None
    base_sha: str | None
    branch_base_sha: str | None
    review_tree_sha: str | None
    head_sha: str
    mode: ReviewMode
    review_intent: ReviewIntent
    reason: str
    specialists: list[str]
    decision: ReviewDecisionRecord
    risk_profile: dict[str, str] | None = None


class PrPayload(BaseModel):
    """The contents of pr-payload.json: the reviewed change's metadata and diff."""

    pr: PrSummary
    pr_number: int | None
    head_sha: str
    diff: str


class PacketManifest(BaseModel):
    """The contents of manifest.json: what a packet reviews and where its prompts and results live.

    The directories and prompt paths are relative to the packet directory.
    """

    packet_version: int
    kind: PacketKind
    mode: ReviewMode
    review_intent: ReviewIntent
    reason: str
    repo: str | None
    pr_number: int | None
    target_id: str | None
    target_type: str | None
    branch: str | None
    base_sha: str | None
    branch_base_sha: str | None
    review_tree_sha: str | None
    head_sha: str
    output_dir: str
    prompts_dir: str
    results_dir: str
    prompt_paths: list[str]
    result_contract: str
    review_driver: str | None = None
    review_model: str | None = None
    review_effort: str | None = None
    review_origin: Literal["ci", "local"] | None = None
    same_tree_declines: list[PriorFinding] = []
    carried_declines: list[PriorFinding] = []
    decline_blocking_anchors: list[tuple[str, int]] = []
    decline_snapshot_invalid: bool = False
    # Read off the whole branch, not this pass's diff, so a convergence pass
    # and a packet restored from cache still carry them.
    diff_rule_findings: list[NormalizedFinding] = []
    # Kept out of prompt_paths so triage and model task builders never see them.
    command_specialists: list[str] = []
    # Declared command specialists this pass does not run, each with the reason.
    skipped_specialists: dict[str, str] = {}


def write_packet(
    *,
    context: ReviewContext,
    decision: ReviewDecisionRecord,
    pr_payload: PrPayload | None,
    output_dir: Path,
) -> PacketManifest:
    """Write an LLM-friendly local review packet without invoking a model."""

    if context.base_sha is None and pr_payload is not None:
        context = context.model_copy(update={"base_sha": pr_payload.pr.base_ref_oid})

    output_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir = output_dir / "prompts"
    results_dir = output_dir / "results"
    _clear_generated_packet_paths(output_dir, prompts_dir, results_dir)
    prompts_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    (output_dir / "review-context.json").write_text(
        context.model_dump_json(indent=2, exclude_unset=True)
    )
    (output_dir / "review-decision.json").write_text(
        decision.model_dump_json(indent=2, exclude_unset=True)
    )
    if pr_payload is not None:
        (output_dir / "pr-payload.json").write_text(pr_payload.model_dump_json(indent=2))

    mode = decision.mode
    prompt_paths: list[str] = []
    packet_kind: PacketKind = "none"

    match mode:
        case "first" | "escalated":
            packet_kind = "specialist"
            rules = prompt_module.repository_rules(
                context.head_sha, pr_payload.diff if pr_payload else ""
            )
            for specialist in _specialists(decision):
                if specialist == CLARITY:
                    batches = (
                        clarity.batches(clarity.targets(pr_payload.diff)) if pr_payload else []
                    )
                    for index, batch in enumerate(batches, start=1):
                        prompt_path = prompts_dir / f"{CLARITY}--{index}.md"
                        prompt_path.write_text(prompt_module.clarity_prompt(context, batch, rules))
                        prompt_paths.append(str(prompt_path))
                    continue
                rendered = prompt_module.specialist_prompt(context, specialist, pr_payload, rules)
                prompt_path = prompts_dir / f"{specialist}.md"
                prompt_path.write_text(rendered)
                prompt_paths.append(str(prompt_path))
        case "follow_up":
            packet_kind = "follow_up"
            follow_up_context_path = output_dir / "follow-up-context.json"
            follow_up.prepare_context(context, follow_up_context_path)
            rendered = follow_up.build_prompt(
                context,
                follow_up_context_path,
                prompt_module.repository_rules(
                    context.head_sha,
                    follow_up.FollowUpContext.model_validate_json(
                        follow_up_context_path.read_text()
                    ).diff,
                ),
            )
            prompt_path = prompts_dir / "follow-up.md"
            prompt_path.write_text(rendered)
            prompt_paths.append(str(prompt_path))
        case _:
            pass

    reviewed_ref = context.review_tree_sha or context.head_sha
    # The invariant a command specialist enforces must hold at every reviewed
    # tree, so follow-up and no-review passes run them too, matched against the
    # whole branch. No earlier result is carried forward. Only a pass that read
    # no change since the last one skips them.
    command_specialists, skipped_command_specialists = (
        _select_command_specialists(
            context.branch_base_sha,
            reviewed_ref,
            changed_since_last_pass=packet_kind != "none" or bool(decision.files),
        )
        if context.branch_base_sha
        else ([], {})
    )
    manifest = PacketManifest(
        packet_version=1,
        kind=packet_kind,
        mode=mode,
        review_intent=decision.review_intent,
        reason=decision.reason,
        repo=context.repo,
        pr_number=context.pr_number,
        target_id=context.target_id,
        target_type=context.target_type,
        branch=context.branch,
        base_sha=context.base_sha,
        branch_base_sha=context.branch_base_sha,
        # The content the packet attests to. The head is the commit it was taken on,
        # which for staged work is the commit it will sit on top of, so only
        # the tree identifies the reviewed content.
        review_tree_sha=context.review_tree_sha,
        head_sha=context.head_sha,
        output_dir=str(output_dir),
        prompts_dir="prompts",
        results_dir="results",
        prompt_paths=[str(Path(p).relative_to(output_dir)) for p in prompt_paths],
        result_contract=_result_contract(packet_kind),
        diff_rule_findings=diff_findings.between(context.branch_base_sha, reviewed_ref)
        if context.branch_base_sha
        else [],
        command_specialists=command_specialists,
    )
    if skipped_command_specialists:
        manifest.skipped_specialists = skipped_command_specialists
    (output_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2, exclude_unset=True)
    )
    (output_dir / "README.md").write_text(_readme(manifest))
    return manifest


def _clear_generated_packet_paths(output_dir: Path, prompts_dir: Path, results_dir: Path) -> None:
    for directory in (prompts_dir, results_dir):
        if directory.exists():
            shutil.rmtree(directory)
    for filename in (
        "follow-up-context.json",
        "local-summary.json",
        "local-summary.md",
        # The packet is rebuilt on a new head and the run may then stop before
        # finalize (a quota handoff does exactly that), so anything left here
        # would belong to the PREVIOUS head. The validation report is the
        # dangerous one — it is readable, and readable as an approve — and the
        # triage pair is the one nothing else clears once triage is skipped.
        "local-validation.json",
        "review-triage.json",
        "triage-result.json",
        "manifest.json",
        "pr-payload.json",
        "README.md",
        "review-run.json",
        "review-context.json",
        "review-decision.json",
        "usage.json",
    ):
        path = output_dir / filename
        if path.exists():
            path.unlink()


def _select_command_specialists(
    base: str, reviewed: str, *, changed_since_last_pass: bool
) -> tuple[list[str], dict[str, str]]:
    """The declared command specialists this pass runs, and why each other one does not."""
    specs = routing.load_repo_config_at(base).command_specialists
    if not specs:
        return [], {}
    if not changed_since_last_pass:
        return [], {spec.name: "nothing changed since the last review" for spec in specs}
    changed = tuple(governance.changed_paths(base, reviewed))
    selected = [spec.name for spec in specs if spec.matches(changed)]
    return selected, {
        spec.name: "no changed path matches its filters"
        for spec in specs
        if spec.name not in selected
    }


def _specialists(decision: ReviewDecisionRecord) -> list[str]:
    return [item for item in decision.specialists if item]


def _result_contract(kind: PacketKind) -> str:
    if kind == "specialist":
        return (
            "Each specialist writes the JSON object its prompt's result contract asks for "
            "to results/<specialist>.json."
        )
    if kind == "follow_up":
        return (
            "The follow-up reviewer writes the JSON object requested by prompts/follow-up.md "
            "to results/follow-up.json."
        )
    return "No model result is required for this packet."


def _readme(manifest: PacketManifest) -> str:
    mode = manifest.mode
    review_intent = manifest.review_intent
    target = _target_label(manifest)
    command_section = ""
    if manifest.command_specialists:
        command_lines = "\n".join(f"- `{name}`" for name in manifest.command_specialists)
        command_section = (
            "\n\n## Command Specialists\n\n"
            "Run `review-workflow local run-commands --packet-dir "
            f"{manifest.output_dir}` to execute these repo-owned gates and write their "
            f"results to `{manifest.results_dir}/<name>.json`:\n\n"
            f"{command_lines}"
        )
    if manifest.kind == "specialist":
        prompt_lines = "\n".join(f"- {path}" for path in manifest.prompt_paths)
        return f"""# Local Review Packet

Mode: `{mode}`
Review intent: `{review_intent}`
Reason: {manifest.reason}
Target: {target}
Head: `{manifest.head_sha}`

This packet is designed for an interactive local agent session. It does not
invoke a model from the CLI. Keep orchestration in the active chat session so
the agent runtime owns model usage.

## Run The Review

Spawn one reviewer per prompt below, in parallel where your agent environment
supports it. Give each reviewer only its prompt file and ask it to write the
JSON result to `{manifest.results_dir}/<specialist>.json`. Run each
`{CLARITY}--*` prompt on a small, fast model such as Claude Haiku. Its findings
are advisory unless they set `rule`.

{prompt_lines}{command_section}

After reviewers finish, read all files in `{manifest.results_dir}` and
categorize findings before changing code. Treat actionable findings the same
way as remote review findings.
"""
    if manifest.kind == "follow_up":
        return f"""# Local Follow-Up Review Packet

Mode: `{mode}`
Review intent: `{review_intent}`
Reason: {manifest.reason}
Target: {target}
Head: `{manifest.head_sha}`

Run a single focused follow-up reviewer with `prompts/follow-up.md`. Ask it to
write the requested JSON result to `{manifest.results_dir}/follow-up.json`.

This packet is bounded to prior review threads and current-head evidence. It is
not a fresh full review.{command_section}
"""
    return f"""# Local Review Packet

Mode: `{mode}`
Review intent: `{review_intent}`
Reason: {manifest.reason}
Target: {target}
Head: `{manifest.head_sha}`

No local model review is required for this classifier decision.{command_section}
"""


def _target_label(manifest: PacketManifest) -> str:
    if manifest.pr_number is not None:
        return f"{manifest.repo}#{manifest.pr_number}"
    branch = manifest.branch
    if branch:
        return f"{manifest.repo} branch `{branch}`"
    return manifest.repo or "unknown"
