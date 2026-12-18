from __future__ import annotations

import concurrent.futures
import contextlib
import fcntl
import functools
import hashlib
import io
import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time as _time
import uuid
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, NoReturn, cast

import click
from pydantic import ValidationError

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Sequence

from review_workflow import (
    antigravity,
    antigravity_qualify,
    breadcrumbs,
    classify,
    driver_quota,
    extract_result,
    follow_up,
    governance,
    ladder,
    local_approval,
    local_packet,
    local_run,
    local_summary,
    local_validate,
    planning,
    run_artifact,
)
from review_workflow import prompt as prompt_module
from review_workflow import required as required_module
from review_workflow import triage as triage_module
from review_workflow.classify import (
    ReviewChangedFile,
    ReviewCommit,
    ReviewDecision,
    classify_review,
    classify_review_from_github,
)
from review_workflow.contract import current_repository, resolve_repository, run_gh
from review_workflow.git_environment import clean_git_env
from review_workflow.local_packet import ReviewDecisionRecord
from review_workflow.routing import (
    CLARITY,
    DEFAULT_FULL_SPECIALISTS,
    LocalConvergenceRouting,
    load_repo_config,
    load_repo_config_at,
    parse_local_convergence_routing,
    specialist_of,
)

# ===========================================================================
# Exit code contract, in one sentence:
#   0 = the review ran; non-zero = it didn't.
# The verdict (approve / changes-requested) is NOT here. It lives in the
# packet, and every consumer already reads it there. A second channel for one
# fact only drifts from the first.
# Codes 11-13 and 15 all mean "the review tooling broke", never "the review
# found problems". A packet that reports no verdict at all is in this band by
# construction, and 13 outranks 11: it names the cause rather than the missing
# evidence that cause produced. 15 outranks 13 for the same reason: a driver
# with no quota left explains WHY the machinery produced nothing. Unlike the
# rest of the band, rerunning cannot help until the provider resets. 15 is
# also the one code in the band that still leaves a usable artifact: the
# packet needed no driver, so a verdict is reachable without one.
# ``EXIT_MEANINGS`` below is the single source: the ``--help`` epilog and the
# line every non-zero exit prints on the way out are both generated from it, so
# neither can go stale. That includes the exits Click owns (usage errors, and
# :class:`click.ClickException`) — see :class:`_NamedExitGroup`.
# ===========================================================================
EXIT_SUCCESS = 0
EXIT_COMMAND_FAILED = 1
EXIT_USAGE_ERROR = 2
EXIT_EVIDENCE_INCOMPLETE = 11
EXIT_TRUST_VIOLATION = 12
EXIT_SUBPROCESS_FAILURE = 13
EXIT_GATE_UNSATISFIED = 14
EXIT_DRIVER_QUOTA_EXHAUSTED = 15
EXIT_INTERRUPTED = 130

EXIT_MEANINGS: dict[int, str] = {
    EXIT_SUCCESS: "the review ran — read the verdict from the packet, not from here",
    # Every ``click.ClickException`` lands here, and their causes differ: bad
    # input, an unresolvable ref, an unavailable ``gh``. The seam cannot tell
    # them apart, so this names the OUTCOME; the ``Error:`` line above it names
    # the incident.
    EXIT_COMMAND_FAILED: "the command stopped before doing its job — see the error above",
    EXIT_USAGE_ERROR: "usage error — bad CLI arguments, nothing ran",
    EXIT_EVIDENCE_INCOMPLETE: (
        "evidence incomplete — reviewer output missing or malformed, no verdict was produced"
    ),
    EXIT_TRUST_VIOLATION: (
        "trust violation — a reviewer modified tracked source files, output not trusted"
    ),
    EXIT_SUBPROCESS_FAILURE: "reviewer machinery failed — no verdict was produced",
    EXIT_GATE_UNSATISFIED: "the required-review gate ran and was not satisfied",
    EXIT_DRIVER_QUOTA_EXHAUSTED: (
        "no review driver is usable (out of provider quota or not installed) — "
        "no driver verdict was produced"
    ),
    EXIT_INTERRUPTED: "interrupted (Ctrl-C or EOF) — nothing ran to completion",
}
"""One line per exit code, and the only place they are spelled out. The
:code:`--help` epilog and every failure path render from this mapping."""


def _exit_code_epilog() -> str:
    """Render the contract for :code:`--help`, straight from :data:`EXIT_MEANINGS`."""

    lines = "\n".join(f"  {code:<4}{meaning}" for code, meaning in sorted(EXIT_MEANINGS.items()))
    # Leading \b keeps Click from rewrapping the table into a paragraph.
    return f"\b\nExit codes:\n{lines}"


class _NamedExit(click.ClickException):
    """A failure that names its own exit code, plus where to read the evidence.

    Carrying it as a :class:`click.ClickException` rather than
    :class:`click.exceptions.Exit` lets :class:`_NamedExitGroup` render the
    meaning in one place for both our codes and Click's own.
    """

    def __init__(self, code: int, detail: str | None = None) -> None:
        super().__init__(EXIT_MEANINGS[code])
        self.exit_code = code
        self.detail = detail

    def show(self, file: IO[Any] | None = None) -> None:
        _echo_exit_meaning(self.exit_code, detail=self.detail)


def _echo_exit_meaning(code: int, *, detail: str | None = None) -> None:
    """Print the code's meaning at the point of contact, so a reader gets it
    without knowing to go look anywhere."""

    meaning = EXIT_MEANINGS.get(code)
    if meaning is None:
        return
    prefix = f"exit {code}:"
    click.echo(f"{prefix} {meaning}", err=True)
    if detail is not None:
        click.echo(f"{' ' * len(prefix)} {detail}", err=True)


def _exit(code: int, *, detail: str | None = None) -> NoReturn:
    raise _NamedExit(code, detail)


class _NamedExitGroup(click.Group):
    """Make every exit this CLI owns describe itself.

    Click handles usage errors (2) and :class:`click.ClickException` (1)
    internally and exits before returning, so :code:`standalone_mode=False` is the
    only seam that sees them. A bare :class:`SystemExit` raised inside a command
    passes through untouched; every code the contract covers is raised through
    :func:`_exit` instead.
    """

    def main(
        self,
        args: Sequence[str] | None = None,
        prog_name: str | None = None,
        complete_var: str | None = None,
        standalone_mode: bool = True,
        windows_expand_args: bool = True,
        # Mirrors ``click.Command.main`` exactly; narrowing either annotation
        # makes this an invalid override.
        **extra: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        """Run the CLI in non-standalone mode, then own the exit ourselves.

        Non-standalone is the only mode in which Click hands back its own
        usage/config failures instead of exiting on them. That lets
        :func:`_echo_exit_meaning` reach exits 1 and 2.
        """

        forwarded = {
            "args": args,
            "prog_name": prog_name,
            "complete_var": complete_var,
            "windows_expand_args": windows_expand_args,
            **extra,
        }
        if not standalone_mode:
            return super().main(standalone_mode=False, **forwarded)
        try:
            code = super().main(standalone_mode=False, **forwarded)
        except click.ClickException as exc:
            exc.show()
            if not isinstance(exc, _NamedExit):
                _echo_exit_meaning(exc.exit_code)
            sys.exit(exc.exit_code)
        except click.exceptions.Abort:
            # Reachable, and load-bearing: Click re-raises Abort in
            # non-standalone mode (``if not standalone_mode: raise``) and only
            # echoes "Aborted!" and exits 1 in standalone mode, so the interrupt
            # reaches us here rather than being consumed above.
            # Click exits 1 on an interrupt, which would give code 1 a second
            # meaning that ``--help`` could not state. 130 is the conventional
            # SIGINT code and keeps one meaning per code.
            click.echo("Aborted!", err=True)
            _echo_exit_meaning(EXIT_INTERRUPTED)
            sys.exit(EXIT_INTERRUPTED)
        if isinstance(code, int) and code:
            _echo_exit_meaning(code)
            sys.exit(code)
        sys.exit(0)


@click.group(
    cls=_NamedExitGroup,
    context_settings={"help_option_names": ["-h", "--help"]},
    epilog=_exit_code_epilog(),
)
def main() -> None:
    """Review workflow automation for agent PR reviews."""


@main.command()
@click.option("--repo", required=True)
@click.option("--repo-owner", required=True)
@click.option("--repo-name", required=True)
@click.option("--pr", "pr_number", required=True, type=int)
@click.option("--head", "head_sha", required=True)
@click.option("--event-name", default="")
@click.option("--event-action", default="")
@click.option("--draft", "is_draft", is_flag=True)
@click.option("--remote-review-requested", is_flag=True)
@click.option(
    "--decision-output", type=click.Path(path_type=Path), default=Path("review-decision.json")
)
@click.option(
    "--context-output", type=click.Path(path_type=Path), default=Path("review-context.json")
)
@click.option(
    "--follow-up-plan-output", type=click.Path(path_type=Path), default=Path("follow-up-plan.json")
)
@click.option(
    "--github-output",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional GitHub Actions output file. Defaults to $GITHUB_OUTPUT when set.",
)
def prepare(
    *,
    repo: str,
    repo_owner: str,
    repo_name: str,
    pr_number: int,
    head_sha: str,
    event_name: str,
    event_action: str,
    is_draft: bool,
    remote_review_requested: bool,
    decision_output: Path,
    context_output: Path,
    follow_up_plan_output: Path,
    github_output: Path | None,
) -> None:
    """Classify a PR review run and write workflow context artifacts."""

    decision = ReviewDecisionRecord.from_decision(
        classify_review_from_github(
            repo,
            pr_number,
            head_sha,
            event_name=event_name,
            event_action=event_action,
            is_draft=is_draft,
            remote_review_requested=remote_review_requested,
        )
    )
    context = _context_payload(
        repo=repo,
        repo_owner=repo_owner,
        repo_name=repo_name,
        pr_number=pr_number,
        head_sha=head_sha,
        decision=decision,
    )

    decision_output.write_text(decision.model_dump_json(indent=2, exclude_unset=True))
    context_output.write_text(context.model_dump_json(indent=2, exclude_unset=True))

    if decision.mode == "follow_up":
        follow_up.plan_context(context, follow_up_plan_output)
        plan = follow_up.FollowUpPlan.model_validate_json(follow_up_plan_output.read_text())
        if not plan.viable:
            specialists = list(DEFAULT_FULL_SPECIALISTS)
            reason = "bounded follow-up evidence unavailable: " + plan.reason
            decision.mode = "escalated"
            decision.reason = reason
            decision.specialists = specialists
            decision.follow_up_plan = plan
            decision_output.write_text(decision.model_dump_json(indent=2, exclude_unset=True))

            context = _context_payload(
                repo=repo,
                repo_owner=repo_owner,
                repo_name=repo_name,
                pr_number=pr_number,
                head_sha=head_sha,
                decision=decision,
            )
            context_output.write_text(context.model_dump_json(indent=2, exclude_unset=True))

    _write_github_outputs(github_output, decision)
    click.echo(decision.model_dump_json(indent=2, exclude_unset=True))


@main.command("prefetch-pr")
@click.option("--repo", required=True)
@click.option("--pr", "pr_number", required=True, type=int)
@click.option("--head", "head_sha", required=True)
@click.option("--output", type=click.Path(path_type=Path), default=Path("pr-payload.json"))
def prefetch_pr(*, repo: str, pr_number: int, head_sha: str, output: Path) -> None:
    """Fetch PR metadata and diff into the compact payload file.

    Uses the same diff-fetching fallback as the follow-up review path:
    when the PR's base/head OIDs are available, fetch the refs locally
    and :code:`git diff` between them. :code:`gh pr diff` is only used as a
    fallback when OIDs aren't available — it has an implicit upstream
    size cap that rejects very large diffs (for example, large subtree
    deletions). The cap doesn't apply to local git.
    """

    payload = _prefetch_pr_payload(repo=repo, pr_number=pr_number, head_sha=head_sha)
    output.write_text(payload.model_dump_json(indent=2))


@main.group()
def packet() -> None:
    """Build shared review packet layouts from prepared artifacts."""


@packet.command("build")
@click.option("--context", "context_path", required=True, type=click.Path(path_type=Path))
@click.option("--decision", "decision_path", required=True, type=click.Path(path_type=Path))
@click.option("--pr-payload", type=click.Path(path_type=Path), default=None)
@click.option("--output-dir", required=True, type=click.Path(path_type=Path))
def packet_build(
    *,
    context_path: Path,
    decision_path: Path,
    pr_payload: Path | None,
    output_dir: Path,
) -> None:
    """Write the package-owned packet directory for local or remote execution."""

    context = local_packet.ReviewContext.model_validate_json(context_path.read_text())
    decision = ReviewDecisionRecord.model_validate_json(decision_path.read_text())
    payload: local_packet.PrPayload | None = None
    if pr_payload is not None and pr_payload.exists():
        payload = local_packet.PrPayload.model_validate_json(pr_payload.read_text())

    manifest = local_packet.write_packet(
        context=context,
        decision=decision,
        pr_payload=payload,
        output_dir=output_dir,
    )
    click.echo(manifest.model_dump_json(indent=2, exclude_unset=True))


@main.group()
def local() -> None:
    """Converge local reviews on a branch, then post and check approval on a PR."""


@local.command("packet")
@click.option("--repo", required=True)
@click.option("--repo-owner", default="")
@click.option("--repo-name", default="")
@click.option("--pr", "pr_number", required=True, type=int)
@click.option("--head", "head_sha", default="")
@click.option("--base", "base_ref", default="origin/main", show_default=True)
@click.option("--event-action", default="synchronize")
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Review run directory. Defaults to a fresh "
        "review-workflow/<repo>/<target>/<worktree>/runs/<run> under the system temp directory."
    ),
)
def local_packet_command(
    *,
    repo: str,
    repo_owner: str,
    repo_name: str,
    pr_number: int,
    head_sha: str,
    base_ref: str,
    event_action: str,
    output_dir: Path | None,
) -> None:
    """Write an LLM-friendly packet for a local agent-controlled review."""

    resolved_head = head_sha or _pr_head_sha(repo, pr_number)
    packet_dir = output_dir or _default_local_review_dir(
        repo=repo,
        target=f"pr-{pr_number}",
        cwd=Path.cwd(),
        reviewed_oid=resolved_head,
    )
    manifest = _write_local_packet(
        repo=repo,
        repo_owner=repo_owner,
        repo_name=repo_name,
        pr_number=pr_number,
        head_sha=resolved_head,
        base_ref=base_ref,
        event_action=event_action,
        output_dir=packet_dir,
    )
    _record_latest_local_review_dir(packet_dir)
    click.echo(manifest.model_dump_json(indent=2, exclude_unset=True))


@local.command("run-commands")
@click.option(
    "--packet-dir",
    type=click.Path(path_type=Path),
    required=True,
)
@click.option(
    "--driver",
    "review_driver",
    type=click.Choice(ladder.DRIVERS),
    envvar="REVIEW_DRIVER",
    default=None,
    help="Use only this driver's rungs for REVIEW_PREFERRED and REVIEW_LIGHT_PREFERRED.",
)
@click.option("--claude-bin", default="claude", show_default=True)
@click.option("--codex-bin", default="codex", show_default=True)
@click.option("--antigravity-bin", default="agy", show_default=True)
def local_run_commands_command(
    *,
    packet_dir: Path,
    review_driver: local_run.DriverChoice | None,
    claude_bin: str,
    codex_bin: str,
    antigravity_bin: str,
) -> None:
    """Run the command specialists listed in a packet's manifest."""

    manifest = _load_packet_manifest(packet_dir)
    if manifest is None:
        raise click.ClickException(f"Missing or invalid manifest.json in {packet_dir}.")
    models = _load_ladder()
    exit_code = _run_command_specialists(
        manifest=manifest,
        packet_dir=packet_dir,
        cwd=Path.cwd(),
        models=models,
        driver=review_driver,
        claude_bin=claude_bin,
        codex_bin=codex_bin,
        antigravity_bin=antigravity_bin,
    )
    if exit_code:
        _exit(exit_code)


def _write_local_packet(
    *,
    repo: str,
    repo_owner: str = "",
    repo_name: str = "",
    pr_number: int,
    head_sha: str = "",
    reviewed_tree: str = "",
    base_ref: str,
    event_action: str = "synchronize",
    output_dir: Path,
) -> local_packet.PacketManifest:
    owner, name = _repo_parts(repo, repo_owner=repo_owner, repo_name=repo_name)
    resolved_head = head_sha or _pr_head_sha(repo, pr_number)
    branch_base = _recorded_branch_base(base_ref, head_sha=resolved_head)
    if branch_base is None:
        raise click.ClickException(
            f"Cannot resolve the merge base of {base_ref} and {resolved_head[:12]}, which the "
            f"diff rules are read from. Fetch {base_ref} or pass --base with a commit SHA."
        )
    decision = ReviewDecisionRecord.from_decision(
        classify_review_from_github(
            repo,
            pr_number,
            resolved_head,
            event_action=event_action,
            routing=_local_convergence_routing(branch_base=branch_base, reviewed=resolved_head),
        )
    )
    decision, convergence_diff = _apply_local_convergence_context(
        decision=decision,
        pr_number=pr_number,
        head_sha=resolved_head,
        base_ref=base_ref,
        branch_base=branch_base,
    )
    context = _context_payload(
        repo=repo,
        repo_owner=owner,
        repo_name=name,
        pr_number=pr_number,
        head_sha=resolved_head,
        decision=decision,
        base_sha=decision.base_sha if decision.prior_review_context is not None else None,
        branch_base_sha=branch_base,
        review_tree_sha=reviewed_tree or None,
    )
    if decision.mode == "follow_up":
        output_dir.mkdir(parents=True, exist_ok=True)
        follow_up_plan_output = output_dir / "follow-up-plan.json"
        follow_up.plan_context(context, follow_up_plan_output)
        plan = follow_up.FollowUpPlan.model_validate_json(follow_up_plan_output.read_text())
        if not plan.viable:
            decision.mode = "escalated"
            decision.reason = "bounded follow-up evidence unavailable: " + plan.reason
            decision.specialists = list(DEFAULT_FULL_SPECIALISTS)
            decision.follow_up_plan = plan
            context = _context_payload(
                repo=repo,
                repo_owner=owner,
                repo_name=name,
                pr_number=pr_number,
                head_sha=resolved_head,
                decision=decision,
                branch_base_sha=branch_base,
                review_tree_sha=reviewed_tree or None,
            )
    pr_payload: local_packet.PrPayload | None = None
    if decision.mode in {"first", "escalated"}:
        pr_payload = _prefetch_pr_payload(
            repo=repo,
            pr_number=pr_number,
            head_sha=resolved_head,
            diff=convergence_diff,
        )
    return local_packet.write_packet(
        context=context,
        decision=decision,
        pr_payload=pr_payload,
        output_dir=output_dir,
    )


def _apply_local_convergence_context(
    *,
    decision: ReviewDecisionRecord,
    pr_number: int,
    head_sha: str,
    base_ref: str,
    branch_base: str | None = None,
) -> tuple[ReviewDecisionRecord, str | None]:
    """Continue a pull request's review from the last head reviewed locally.

    :param base_ref: what this branch grew from, resolved only if a recorded
        prior turns up.
    """

    if decision.mode != "first":
        return decision, None
    prior = run_artifact.latest_artifact_for_pr(
        pr_number=pr_number, ledger_root=_ledger_root(), exclude_head=head_sha
    )
    no_baseline: list[str] = []
    plan = planning.plan_local_review_from_artifact(
        artifact=prior,
        # A pull request reviews its pushed head. Reviewers comment on that
        # commit and the verdict attaches to it, and nothing uncommitted can be
        # in it.
        reviewed_oid=head_sha,
        diff_loader=lambda anchor, reviewed: _load_local_diff(
            anchor,
            reviewed,
            head_sha=reviewed,
            # The prior's own head, because a tree anchor is no commit and
            # ``git log`` cannot walk from one.
            commits_from=(prior.head_sha or anchor) if prior else anchor,
        ),
        routing_loader=lambda: _local_convergence_routing(
            branch_base=(
                branch_base
                if branch_base is not None
                else _recorded_branch_base(base_ref, head_sha=head_sha)
            ),
            reviewed=head_sha,
        ),
        prior_bot_inline_comments=decision.prior_bot_inline_comments,
        prior_bot_pr_comments=decision.prior_bot_pr_comments,
        latest_bot_activity=decision.latest_bot_activity,
        compare_capped=decision.compare_capped,
        anchor_resolver=lambda candidate: _resolve_local_anchor(
            candidate=candidate,
            prior=prior,
            base_sha=_resolve_base_sha(base_ref, head_sha=head_sha),
            head_sha=head_sha,
            reviewed_oid=head_sha,
            on_no_baseline=no_baseline.append,
        ),
        on_no_baseline=no_baseline.append,
    )
    if plan is not None:
        diff = plan.rebased_diff
        if diff is None and plan.decision.mode in {"first", "escalated"}:
            diff = _git_output(
                ["diff", "--no-ext-diff", "--no-color", plan.review_base_sha, head_sha]
            )
        return plan.decision, diff
    return _record_no_baseline(decision, no_baseline, prior), None


# Keyed by ``baseline_miss_cause``. ``no_prior_review`` is absent: it is
# reported only when there is no prior at all, which returns before the lookup.
_NO_BASELINE_PROSE = {
    "prior_names_no_head": "the last recorded review names no reviewed head",
    "prior_reviewed_this_head": "the last recorded review at {head} already covered this head",
    "anchor_orphaned": ("the review at {head} could not be matched to this branch's history"),
    "rebase_prior_base_unknown": (
        "the review at {head} recorded no branch base, so the base's move past it "
        "cannot be told apart from the branch's work"
    ),
    "rebase_base_not_descendant": (
        "this branch's base does not descend from the base the review at {head} read"
    ),
    "rebase_compare_failed": (
        "git could not compare this branch's patches with the review at {head}"
    ),
    "rebase_file_lists_disagree": (
        "git listed different changed files than the patches of the review at {head} name"
    ),
    "rebase_every_patch_changed": (
        "the base moved past the review at {head}, and every file's patch changed since"
    ),
    "anchor_is_head_unproven": (
        "the review at {head} could not be proved to carry this head's content"
    ),
    "prior_reached_no_verdict": "the last recorded review at {head} reached no verdict",
}


def _record_no_baseline(
    decision: ReviewDecisionRecord,
    reasons: list[str],
    prior: run_artifact.LedgerEntry | None,
) -> ReviewDecisionRecord:
    """Say why this pass rediscovered the whole diff instead of converging."""

    if not reasons or decision.mode == "no_review":
        # Nothing was reviewed because nothing changed. That decision owns its
        # own reason, and no baseline would have altered it.
        return decision
    reason = reasons[0]
    decision.baseline_miss_cause = reason
    if prior is None:
        return decision
    decision.rejected_prior = local_packet.RejectedPrior(
        run_id=prior.run_id,
        head_sha=prior.head_sha,
        verdict=prior.verdict,
        completed_at=prior.completed_at,
    )
    # The classifier decided `first` without knowing a prior existed, so its
    # prose says none was found while the record beside it names one. Both the
    # run report and the prompt header read this line.
    decision.reason = _NO_BASELINE_PROSE[reason].format(head=(prior.head_sha or "unknown")[:12])
    return decision


def _write_branch_local_packet(
    *,
    repo: str,
    branch: str,
    target_id: str,
    base_sha: str,
    head_sha: str,
    reviewed_tree: str,
    output_dir: Path,
) -> local_packet.PacketManifest:
    owner, name = _repo_parts(repo, repo_owner="", repo_name="")
    prior = (
        None
        if branch == "(explicit-shas)"
        else run_artifact.latest_artifact_for_target(
            exclude_tree=reviewed_tree,
            branch=branch,
            ledger_root=_ledger_root(),
        )
    )
    no_baseline: list[str] = []
    plan = planning.plan_local_review_from_artifact(
        artifact=prior,
        reviewed_oid=reviewed_tree,
        diff_loader=lambda anchor, reviewed: _load_local_diff(
            anchor,
            reviewed,
            # Commits are the branch's own, so they come from the checkout's
            # head rather than from the diff endpoints: a tree has no history,
            # and the anchor on a convergence pass is the tree a prior pass
            # read. The commits that pass had not seen start at the head it was
            # taken on.
            head_sha=head_sha,
            commits_from=(prior.head_sha or base_sha) if prior else base_sha,
        ),
        routing_loader=lambda: _local_convergence_routing(
            branch_base=base_sha, reviewed=reviewed_tree
        ),
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=prior.completed_at if prior else None,
        anchor_resolver=lambda candidate: _resolve_local_anchor(
            candidate=candidate,
            prior=prior,
            base_sha=base_sha,
            head_sha=head_sha,
            reviewed_oid=reviewed_tree,
            on_no_baseline=no_baseline.append,
        ),
        on_no_baseline=no_baseline.append,
    )
    if plan is not None:
        review_base_sha = plan.review_base_sha
        decision = plan.decision
    else:
        review_base_sha = base_sha
        files = _local_changed_files(base_sha=base_sha, reviewed_tree=reviewed_tree)
        commits = _local_commits_since(base_sha=base_sha, head_sha=head_sha)
        if not files and not commits:
            decision = ReviewDecisionRecord.from_decision(
                ReviewDecision(
                    mode="no_review",
                    reason=f"branch `{branch}` has no changes from base {base_sha[:12]}",
                    specialists=(),
                    prior_bot_inline_comments=0,
                    prior_bot_pr_comments=0,
                    latest_bot_verdict=None,
                    latest_bot_activity=None,
                    base_sha=base_sha,
                    head_sha=head_sha,
                    files=(),
                    commits_since_review=(),
                )
            )
        else:
            decision = ReviewDecisionRecord.from_decision(
                classify_review(
                    prior_bot_inline_comments=0,
                    prior_bot_pr_comments=0,
                    latest_bot_activity=None,
                    base_sha=None,
                    head_sha=reviewed_tree,
                    files=files,
                    commits_since_review=commits,
                    routing=_local_convergence_routing(
                        branch_base=base_sha, reviewed=reviewed_tree
                    ),
                )
            )
            decision.base_sha = base_sha
        decision = _record_no_baseline(decision, no_baseline, prior)

    context = _context_payload(
        repo=repo,
        repo_owner=owner,
        repo_name=name,
        pr_number=None,
        head_sha=head_sha,
        decision=decision,
        target_id=target_id,
        target_type="branch",
        branch=branch,
        base_sha=review_base_sha,
        branch_base_sha=base_sha,
        review_tree_sha=reviewed_tree,
    )
    payload: local_packet.PrPayload | None = None
    if decision.mode in {"first", "escalated"}:
        diff = plan.rebased_diff if plan else None
        if diff is None:
            diff = _git_output(
                ["diff", "--no-ext-diff", "--no-color", review_base_sha, reviewed_tree]
            )
        payload = local_packet.PrPayload(
            pr=follow_up.PrSummary(
                title=f"Local branch review: {branch}",
                # A local branch has no pull-request body. Both the specialist
                # and triage prompts render this field as REVIEW DESCRIPTION. Without the commit messages a reviewer
                # cannot tell a deliberate deletion from an accidental one.
                # Staged work has no commit, so a first pass on it renders the
                # endpoints alone and the diff carries the whole account.
                body=_git_output(["log", "--reverse", "--format=%B", f"{base_sha}..{head_sha}"])
                or f"Base: {review_base_sha}\nTree: {reviewed_tree}",
                baseRefName=review_base_sha,
                headRefName=branch,
                baseRefOid=review_base_sha,
                headRefOid=reviewed_tree,
            ),
            pr_number=None,
            head_sha=head_sha,
            diff=diff,
        )
    return local_packet.write_packet(
        context=context,
        decision=decision,
        pr_payload=payload,
        output_dir=output_dir,
    )


def _load_local_diff(
    base_sha: str,
    reviewed_tree: str,
    *,
    head_sha: str,
    commits_from: str,
) -> tuple[tuple[ReviewChangedFile, ...], tuple[ReviewCommit, ...]]:
    if base_sha == reviewed_tree:
        # An anchor equal to what is being reviewed: nothing differs, and
        # commits carrying content already read are not a change to read.
        return (), ()
    return (
        _local_changed_files(base_sha=base_sha, reviewed_tree=reviewed_tree),
        _local_commits_since(base_sha=commits_from, head_sha=head_sha),
    )


def _resolve_local_anchor(
    *,
    candidate: str,
    prior: run_artifact.LedgerEntry | None,
    base_sha: str,
    head_sha: str,
    reviewed_oid: str,
    on_no_baseline: planning.NoBaselineReporter,
) -> classify.ReviewAnchor | planning.RebasedReview | None:
    """Resolve the anchor for a local review, in whatever this pass reviews.

    A pass that recorded a tree is answered in trees. One is sound to diff
    against exactly when it was read against the base this pass reads: both are
    whole trees, so their difference is everything that changed since that
    review and nothing else. Once the base has moved, that difference also
    carries whatever the base branch landed, which is not this branch's work.
    Compare the branch's patches per file when both branch bases are known.

    :code:`in_history` is false for a tree anchor because no tree is a commit
    here. That withholds commit-message suppression in
    :func:`review_workflow.classify.classify_local_convergence`, which is right
    for a stronger reason than an amend's: staged work has no commit at all, so
    no message describes it.

    A commit replay can recover the old base for a commit-only entry. File
    reuse still requires matching the patch and reviewed blob.
    """

    if not candidate:
        return None
    prior_tree = (prior.review_tree_sha if prior else None) or ""
    prior_base = (prior.branch_base_sha if prior else None) or ""
    if candidate == prior_tree:
        if prior_base == base_sha:
            return classify.ReviewAnchor(
                sha=candidate, in_history=False, established_by_replay=False
            )
        return _rebased_review(prior_base, candidate, base_sha, reviewed_oid, on_no_baseline)

    anchor = classify.resolve_review_anchor(
        candidate,
        _local_commits_since(base_sha=base_sha, head_sha=head_sha),
        allow_orphaned_anchor=True,
    )
    if prior_base and prior_base != base_sha and (anchor is None or anchor.established_by_replay):
        return _rebased_review(prior_base, candidate, base_sha, reviewed_oid, on_no_baseline)
    if anchor is not None and anchor.established_by_replay:
        # Older commit-only packets need a unique old branch base even when
        # replay succeeds, because replay does not attest to the new blobs.
        old_bases = _git_output(["merge-base", "--all", candidate, base_sha]).splitlines()
        if len(old_bases) != 1:
            return None
        return _rebased_review(old_bases[0], candidate, base_sha, reviewed_oid, on_no_baseline)
    if anchor is not None and anchor.in_history and _is_orphaned_base(base_sha, anchor.sha):
        # Main merged into the branch: the reviewed head is still in history.
        return _rebased_review(prior_base, candidate, base_sha, reviewed_oid, on_no_baseline)
    return anchor


def _rebased_review(
    old_base: str,
    old_tree: str,
    base: str,
    tree: str,
    on_no_baseline: planning.NoBaselineReporter,
) -> planning.RebasedReview | None:
    if not old_base:
        on_no_baseline("rebase_prior_base_unknown")
        return None
    changed: list[ReviewChangedFile] = []
    patches: list[str] = []
    unchanged: set[str] = set()
    try:
        follow_up.run_git(["merge-base", "--is-ancestor", old_base, base])
    except subprocess.CalledProcessError as error:
        # Exit 1 is git's answer "not an ancestor"; above 1 it could not answer.
        on_no_baseline(
            "rebase_base_not_descendant" if error.returncode == 1 else "rebase_compare_failed"
        )
        return None
    except (OSError, RuntimeError):
        on_no_baseline("rebase_compare_failed")
        return None
    try:
        old_paths, paths = [
            set(
                follow_up.run_git(
                    [
                        "diff",
                        "--name-only",
                        "-z",
                        "--no-renames",
                        "--ignore-submodules=none",
                        before,
                        after,
                    ]
                ).split("\0")[:-1]
            )
            for before, after in ((old_base, old_tree), (base, tree))
        ]
        old_files = _local_changed_files(base_sha=old_base, reviewed_tree=old_tree)
        files = _local_changed_files(base_sha=base, reviewed_tree=tree)
        old_status = {file.filename: file.status for file in old_files}
        status = {file.filename: file.status for file in files}
        if status.keys() != paths or old_status.keys() != old_paths:
            on_no_baseline("rebase_file_lists_disagree")
            return None
        shared_paths = old_paths & paths
        old_blobs = _reviewed_blobs(old_tree, shared_paths)
        blobs = _reviewed_blobs(tree, shared_paths)
        for file in files:
            path = file.filename
            patch = _review_file_patch(base, tree, path)
            if (
                old_status.get(path) == file.status
                and path in blobs
                and old_blobs.get(path) == blobs[path]
                and _patch_identity(_review_file_patch(old_base, old_tree, path))
                == _patch_identity(patch)
            ):
                unchanged.add(path)
            else:
                changed.append(file)
                patches.append(patch.decode())
    except (subprocess.CalledProcessError, OSError, RuntimeError, ValueError):
        on_no_baseline("rebase_compare_failed")
        return None
    if not unchanged:
        on_no_baseline("rebase_every_patch_changed")
        return None
    return planning.RebasedReview(
        base_sha=base, files=tuple(changed), diff="".join(patches), unchanged=frozenset(unchanged)
    )


def _reviewed_blobs(tree: str, paths: set[str]) -> dict[str, tuple[str, str]]:
    entries = follow_up.run_git(["ls-tree", "-r", "-z", "--full-tree", tree])
    blobs: dict[str, tuple[str, str]] = {}
    for entry in entries.split("\0")[:-1]:
        metadata, path = entry.split("\t", 1)
        mode, kind, oid = metadata.split()
        if kind == "blob" and path in paths:
            blobs[path] = (mode, oid)
    return blobs


def _review_file_patch(base: str, tree: str, path: str) -> bytes:
    return subprocess.check_output(
        [
            "git",
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--full-index",
            "--no-renames",
            "--ignore-submodules=none",
            "--submodule=short",
            base,
            tree,
            "--",
            f":(top,literal){path}",
        ],
        stderr=subprocess.PIPE,
        env=clean_git_env(),
    )


def _patch_identity(patch: bytes) -> tuple[bytes, tuple[bytes, ...]]:
    result = subprocess.check_output(
        ["git", "patch-id", "--verbatim"],
        input=patch,
        stderr=subprocess.PIPE,
        env=clean_git_env(),
    )
    ids = result.splitlines()
    if len(ids) != 1:
        raise ValueError("Expected a patch ID for exactly one file")
    # Patch IDs ignore hunk offsets, including a move to identical context.
    offsets = tuple(
        line.split(b" @@", 1)[0] for line in patch.split(b"\n") if line.startswith(b"@@ ")
    )
    return ids[0].split()[0], offsets


def _is_orphaned_base(base_sha: str, head_sha: str) -> bool:
    """Whether git says the base is definitively not an ancestor of the head.

    :code:`merge-base --is-ancestor` exits 1 for that answer and above 1 for a
    question it could not answer — an unreadable object, no repository. Only
    the definitive answer changes the comparison; anything else keeps the
    symmetric diff every caller has always got, because switching on a failed
    query would silently re-scope a review.
    """

    try:
        follow_up.run_git(["merge-base", "--is-ancestor", base_sha, head_sha])
    except subprocess.CalledProcessError as error:
        return error.returncode == 1
    except (RuntimeError, OSError):
        return False
    return False


def _local_changed_files(*, base_sha: str, reviewed_tree: str) -> tuple[ReviewChangedFile, ...]:
    """The files that differ between the base and the reviewed tree.

    Two endpoints, not a range: a tree has no history for a range to walk. The
    base is already the merge base this branch grew from, so comparing the two
    directly reports the branch's own work and nothing the base branch landed
    meanwhile.
    """

    numstat = _git_output(["diff", "--numstat", "--find-renames", base_sha, reviewed_tree])
    statuses = _git_output(["diff", "--name-status", "--find-renames", base_sha, reviewed_tree])
    status_lines = statuses.splitlines()
    status_filenames = {parts[-1] for line in status_lines if len(parts := line.split("\t")) >= 2}
    line_counts: dict[str, tuple[int, int]] = {}
    for line in numstat.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        filename = _numstat_filename(parts[-1], known_filenames=status_filenames)
        line_counts[filename] = (_int_stat(parts[0]), _int_stat(parts[1]))

    files: list[ReviewChangedFile] = []
    seen: set[str] = set()
    for line in status_lines:
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        raw_status = parts[0]
        filename = parts[-1]
        additions, deletions = line_counts.get(filename, (0, 0))
        files.append(
            ReviewChangedFile(
                filename=filename,
                status=_github_file_status(raw_status),
                additions=additions,
                deletions=deletions,
            )
        )
        seen.add(filename)

    for filename, (additions, deletions) in line_counts.items():
        if filename in seen:
            continue
        files.append(
            ReviewChangedFile(
                filename=filename,
                status="modified",
                additions=additions,
                deletions=deletions,
            )
        )
    return tuple(files)


def _local_commits_since(*, base_sha: str, head_sha: str) -> tuple[ReviewCommit, ...]:
    """The commits this branch added since the base, oldest first.

    The order is the contract, not a presentation choice. The replay walks a
    series against its counterpart by position and reads the last entry as the
    tip, and the pull-request classifier finds its base by scanning forward.
    Both are oldest-first, the order the GitHub API hands them. :code:`git log`
    defaults to newest-first, so this asks for the other one.
    """

    output = _git_output(
        ["log", "--reverse", "--format=%H%x00%s%x00%cI", f"{base_sha}..{head_sha}"],
    )
    commits: list[ReviewCommit] = []
    for line in output.splitlines():
        parts = line.split("\x00")
        if len(parts) != 3:
            continue
        commits.append(ReviewCommit(oid=parts[0], message=parts[1], committed_at=parts[2]))
    return tuple(commits)


def _local_convergence_routing(
    *, branch_base: str | None, reviewed: str
) -> LocalConvergenceRouting:
    # Read routing from the branch merge base, never from the working tree or a
    # prior reviewed commit on the same branch, so unmerged changes cannot relax
    # their own review. Without a branch base or a config file at it, fall back
    # to package defaults.
    if branch_base is None:
        return LocalConvergenceRouting()
    config = _git_output(["show", f"{branch_base}:.review-workflow.toml"])
    routing = (
        parse_local_convergence_routing(config) if config.strip() else LocalConvergenceRouting()
    )
    return governance.light_routing(routing, branch_base=branch_base, reviewed=reviewed)


def _git_output(args: list[str]) -> str:
    try:
        return follow_up.run_git(args)
    except (RuntimeError, subprocess.CalledProcessError):
        return ""


def _note_driver_quota(driver: str, log_paths: tuple[Path, ...]) -> bool:
    """Mark :code:`driver` out of commission if its own output says it is out of quota.

    Reads each log whole. The provider's line lands after unrelated startup
    noise, so the excerpt that reaches an error message routinely misses it.
    A missed line makes quota exhaustion look like a concurrency bug.
    """

    for path in log_paths:
        try:
            text = path.read_text()
        except OSError:
            continue
        block = driver_quota.detect(driver, text)
        if block is None:
            continue
        driver_quota.record(block, state_dir=driver_quota.state_dir())
        click.echo(f"[{driver}] out of provider quota until {block.reset_at}", err=True)
        return True
    return False


def _echo_driver_quota_block(block: driver_quota.QuotaBlock) -> None:
    click.echo(driver_quota.describe(block), err=True)
    path = driver_quota.state_path(block.driver, state_dir=driver_quota.state_dir())
    click.echo(f"To lift this mark early (the provider reset sooner): rm {path}", err=True)


def _load_ladder() -> ladder.Ladder:
    try:
        return ladder.load()
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


def _driver_unusable(
    name: str,
    *,
    claude_bin: str,
    codex_bin: str,
    antigravity_bin: str,
    blocks: list[driver_quota.QuotaBlock] | None = None,
) -> str | None:
    block = driver_quota.active_block(name, state_dir=driver_quota.state_dir())
    if block is not None:
        if blocks is not None:
            blocks.append(block)
        return f"out of quota until {block.reset_at:%Y-%m-%d %H:%M %Z}"
    if name == "codex" and os.environ.get("HARNESS_AGENT_DRIVER"):
        return None
    try:
        if name == "antigravity":
            antigravity.resolve_bin(antigravity_bin)
        else:
            _pinned_driver_bin(claude_bin if name == "claude" else codex_bin)
    except (antigravity.AntigravityPreflightError, click.ClickException) as exc:
        return f"its CLI is not installed ({exc})"
    return None


def _choose_rung(
    models: ladder.Ladder,
    driver: str | None,
    *,
    claude_bin: str,
    codex_bin: str,
    antigravity_bin: str,
    exclude: Collection[ladder.Rung] = (),
) -> tuple[ladder.Rung | None, driver_quota.QuotaBlock | None]:
    """The run's rung, else :data:`None` and the first quota mark that ruled a rung out.

    The run's rung is the first :code:`preferred` rung on :code:`driver` whose
    CLI is installed and whose driver carries no quota mark.
    """

    harness = bool(os.environ.get("HARNESS_AGENT_DRIVER"))
    if harness and exclude:
        # The harness names the Codex model it runs, so ladder failover does not apply.
        return None, None
    blocks: list[driver_quota.QuotaBlock] = []

    def unusable(name: str) -> str | None:
        return _driver_unusable(
            name,
            claude_bin=claude_bin,
            codex_bin=codex_bin,
            antigravity_bin=antigravity_bin,
            blocks=blocks,
        )

    # The harness reviews in Codex's place, with the model it names.
    rung, notes = ladder.first_usable(
        models.preferred,
        driver=driver or ("codex" if harness else None),
        unusable=unusable,
        exclude=exclude,
    )
    for note in notes:
        click.echo(note, err=True)
    if rung is not None and harness and rung.driver == "codex":
        rung = rung.__replace__(
            model=os.environ.get("HARNESS_CODEX_MODEL") or rung.model,
            effort=os.environ.get("HARNESS_CODEX_EFFORT") or rung.effort,
        )
    return rung, (blocks[0] if rung is None and blocks else None)


def _stamp_manifest_rung(
    manifest: local_packet.PacketManifest,
    packet_dir: Path,
    rung: ladder.Rung | None,
) -> None:
    """Record :code:`rung`'s driver, model and effort on :code:`manifest` and persist it."""

    if rung is None:
        manifest.review_model = None
        manifest.review_effort = None
        manifest.model_fields_set.discard("review_model")
        manifest.model_fields_set.discard("review_effort")
    else:
        manifest.review_driver = rung.driver
        manifest.review_model = rung.model
        manifest.review_effort = rung.effort
        if rung.effort is None:
            manifest.model_fields_set.discard("review_effort")
    (packet_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2, exclude_unset=True)
    )


def _acquire_local_packet(
    *,
    repo: str,
    target: ReviewTarget,
    head_sha: str,
    reviewed_tree: str,
    event_action: str,
    packet_dir: Path,
    driver_is_blocked: bool,
) -> local_packet.PacketManifest:
    """Build the review packet, or reuse the one already sitting there.

    Reuse only matters while the driver is blocked, and then it matters a lot:
    the standard invocation writes to a fixed :code:`./.review/run`, and
    :func:`~review_workflow.local_packet.write_packet` opens by removing
    :code:`results/`. A second run between the handoff and :code:`local finalize`
    would silently delete every hand-written result and reprint the same
    recipe. A packet for a DIFFERENT tree is never reused. Rebuilding clears
    results that belong to code nobody is reviewing.
    """

    reusable = (
        _packet_already_built_for(packet_dir, reviewed_tree=reviewed_tree)
        if driver_is_blocked
        else None
    )
    if reusable is not None:
        click.echo(
            f"Reusing the packet already built for tree {reviewed_tree[:12]} in "
            f"{packet_dir} — any results written there are untouched."
        )
        manifest = reusable
    elif isinstance(target, BranchTarget):
        manifest = _write_branch_local_packet(
            repo=repo,
            branch=target.branch,
            target_id=target.target_id,
            base_sha=target.base_sha,
            head_sha=head_sha,
            reviewed_tree=reviewed_tree,
            output_dir=packet_dir,
        )
    else:
        manifest = _write_local_packet(
            repo=repo,
            pr_number=target.pr_number,
            head_sha=head_sha,
            reviewed_tree=reviewed_tree,
            base_ref=target.base_ref,
            event_action=event_action,
            output_dir=packet_dir,
        )
    reason = manifest.reason.strip()
    click.echo(
        f"Built local review for {_review_target_label(repo, target)} "
        f"at tree {reviewed_tree[:12]} in {packet_dir} "
        f"({manifest.kind}, {manifest.mode}){f' — {reason}' if reason else ''}."
    )
    _record_latest_local_review_dir(packet_dir)
    return manifest


def _packet_already_built_for(
    packet_dir: Path, *, reviewed_tree: str
) -> local_packet.PacketManifest | None:
    """The packet sitting at :code:`packet_dir` for this tree, or :data:`None`.

    Only ever used to AVOID rebuilding. A packet for a different tree is not
    reusable and must be rebuilt. Rebuilding clears results that belong to code
    nobody is reviewing.
    """

    try:
        manifest = local_packet.PacketManifest.model_validate_json(
            (packet_dir / "manifest.json").read_text()
        )
    except (OSError, ValueError):
        return None
    if (manifest.review_tree_sha or "") != reviewed_tree:
        return None
    return manifest


def _hand_off_to_in_session_review(
    *,
    block: driver_quota.QuotaBlock | None,
    manifest: local_packet.PacketManifest,
    packet_dir: Path,
    detail: str | None = None,
) -> NoReturn:
    """Give the built packet to the session that is already running, and stop.

    A run with no usable rung cannot review, but nothing about the
    PACKET needed it — routing, prompts, and the diff are all computed
    locally. Throwing that away to report a failure wastes the expensive half
    of the run and leaves the review undone until the provider resets.

    So the run ends by naming the manual path: the reviewers this packet still
    expects, the result contract it carries, and a finalize call that writes
    the same artifacts a driver run would have. Model execution stays in the
    session that invoked this, which is already paid for, so the fallback
    costs no additional provider spend.

    On CI there is no such session to hand to, so that context gets the
    guidance that is true there instead: the packet is unreachable once the
    runner is gone, and the lane simply has no verdict.
    """

    if block is not None:
        _echo_driver_quota_block(block)
    click.echo("", err=True)
    if manifest.review_origin != "ci":
        # The driver stamped earlier never finished this packet, and
        # the attribution rides into local-validation.json, the run ledger, and
        # the summary's "Final pass" line. The manual reviewer completing the
        # packet owns the review.
        manifest.review_driver = "manual"
        _stamp_manifest_rung(manifest, packet_dir, None)
    if manifest.review_origin == "ci":
        click.echo(
            "This lane has no verdict: an in-session review is not available here, and "
            "the packet goes with the runner. Re-run after the reset, or review locally "
            "and push, which is what populates the cache this lane reads.",
            err=True,
        )
    else:
        _echo_in_session_recipe(manifest=manifest, packet_dir=packet_dir)
    _exit(EXIT_DRIVER_QUOTA_EXHAUSTED, detail=detail)


def _echo_in_session_recipe(*, manifest: local_packet.PacketManifest, packet_dir: Path) -> None:
    """Spell out the manual path over an already-built packet.

    Every pair below comes from :func:`_scripted_review_tasks` — the same
    resolution the driver run would have used, so the reviewer is pointed at
    exactly the files :code:`local finalize` will look for, including a follow-up
    packet's single JSON result. Deriving it a second time here would let the
    handoff promise a set that finalize disagrees with.
    """

    tasks = _scripted_review_tasks(manifest, packet_dir)
    contract = manifest.result_contract.strip()
    click.echo(
        "The packet is built and needs no driver — review it in this session instead:", err=True
    )
    click.echo(
        f"  1. Read each prompt and write its result to the path beside it ({len(tasks)}):",
        err=True,
    )
    for task in tasks:
        click.echo(f"       {task.prompt_path}  ->  {task.result_path}", err=True)
    click.echo(f"     {contract or 'See the packet README for the result contract.'}", err=True)
    click.echo(
        "  2. mise exec -- packages/review-workflow/.venv/bin/review-workflow"
        f" local finalize --packet-dir {packet_dir}",
        err=True,
    )
    click.echo(
        "     Finalize is what records the round, and it reports any result still "
        "missing. Skip it and the ledger holds no reviewed head, so the next pass "
        "reviews the whole diff again instead of converging.",
        err=True,
    )
    click.echo("", err=True)
    click.echo(
        "This is the sanctioned `--driver manual` path: it keeps model execution in the "
        "session that is already running, so it spends nothing extra with the provider. "
        "A manual packet does not populate the shared cache, so the remote review will "
        "run fresh rather than hit it.",
        err=True,
    )


def _recorded_branch_base(base: str, *, head_sha: str) -> str | None:
    """The merge base to record beside a packet, or :data:`None` if git cannot say.

    The next pass compares it to decide whether the tree this one read still
    bounds the branch's own work. Each caller decides what :data:`None` means.
    """

    try:
        return _resolve_base_sha(base, head_sha=head_sha)
    except click.ClickException:
        return None


def _resolve_base_sha(base: str, *, head_sha: str = "HEAD") -> str:
    """Resolve a base ref to a concrete SHA.

    Accepts already-resolved SHAs (returned as-is) and refs like
    :code:`origin/main` (resolved against the head being reviewed).
    """
    base = base.strip()
    if not base:
        raise click.ClickException("--base must be a ref or SHA, got empty string")
    if len(base) == 40 and all(c in "0123456789abcdef" for c in base.lower()):
        return base
    resolved = _git_output(["merge-base", base, head_sha]).strip()
    if not resolved:
        raise click.ClickException(f"Could not resolve merge-base for {base} and HEAD.")
    return resolved


def _int_stat(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        return 0


def _numstat_filename(filename: str, *, known_filenames: set[str]) -> str:
    if filename in known_filenames or "=>" not in filename:
        return filename
    if "{" in filename and "}" in filename:
        prefix, rest = filename.split("{", 1)
        rename, suffix = rest.split("}", 1)
        for candidate in _rename_candidates(rename, prefix=prefix, suffix=suffix):
            if candidate in known_filenames:
                return candidate
        return filename
    for candidate in _rename_candidates(filename):
        if candidate in known_filenames:
            return candidate
    return filename


def _rename_candidates(value: str, *, prefix: str = "", suffix: str = "") -> tuple[str, ...]:
    candidates: list[str] = []
    start = 0
    while True:
        index = value.find("=>", start)
        if index == -1:
            break
        candidates.append(prefix + value[index + 2 :].strip() + suffix)
        start = index + 2
    return tuple(candidates)


def _github_file_status(raw_status: str) -> str:
    status_code = raw_status[:1]
    if status_code == "A":
        return "added"
    if status_code == "D":
        return "removed"
    if status_code == "R":
        return "renamed"
    return "modified"


@local.command("summarize")
@click.option(
    "--packet-dir",
    type=click.Path(path_type=Path),
    required=True,
    help="Review run directory produced by local packet or scripted local-review.",
)
@click.option(
    "--json-output",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional path for the machine-readable summary JSON.",
)
@click.option(
    "--markdown-output",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional path for the Markdown summary.",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["markdown", "json"]),
    default="markdown",
)
def local_summarize_command(
    *,
    packet_dir: Path,
    json_output: Path | None,
    markdown_output: Path | None,
    output_format: str,
) -> None:
    """Summarize local reviewer result files for a packet."""

    summary = local_summary.write_summary(
        packet_dir=packet_dir,
        json_output=json_output,
        markdown_output=markdown_output,
        ledger_root=_ledger_root(),
    )
    if output_format == "json":
        click.echo(summary.model_dump_json(indent=2, exclude_unset=True))
    else:
        click.echo(str(summary.markdown).rstrip())


@local.command("finalize")
@click.option(
    "--packet-dir",
    type=click.Path(path_type=Path),
    required=True,
    help="Review run directory produced by local packet or scripted local-review.",
)
@click.option(
    "--validation-json",
    type=click.Path(path_type=Path),
    default=None,
    help="Validation JSON path. Defaults to <packet-dir>/local-validation.json.",
)
@click.option(
    "--json-output",
    type=click.Path(path_type=Path),
    default=None,
    help="Summary JSON path. Defaults to <packet-dir>/local-summary.json.",
)
@click.option(
    "--markdown-output",
    type=click.Path(path_type=Path),
    default=None,
    help="Markdown summary path. Defaults to <packet-dir>/local-summary.md.",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["markdown", "json"]),
    default="markdown",
)
@click.option(
    "--dismiss-finding",
    "dismiss_finding",
    multiple=True,
    callback=lambda _ctx, _param, value: _parse_dismissal_options(value),
    help="Dismiss a current packet finding as finding-id:rationale. May be repeated.",
)
def local_finalize_command(
    *,
    packet_dir: Path,
    validation_json: Path | None,
    json_output: Path | None,
    markdown_output: Path | None,
    output_format: str,
    dismiss_finding: tuple[local_validate.Dismissal, ...],
) -> None:
    """Validate, summarize, and record a complete local review attempt.

    The output paths default into the packet rather than to :data:`None`. Left
    unset they wrote nothing at all, so the flagless form this repository
    documents — and every manual review that followed it — produced a verdict
    on stdout and no :code:`local-summary.md`, which is the file the playbooks
    then send the reader to open.
    """

    validation_json = validation_json or packet_dir / "local-validation.json"
    result = _finalize_local_review(
        packet_dir=packet_dir,
        validation_json=validation_json,
        json_output=json_output,
        markdown_output=markdown_output,
        dismissals=dismiss_finding,
    )
    if result.summary is None:
        click.echo(result.report.model_dump_json(indent=2, exclude_unset=True))
    elif output_format == "json":
        click.echo(result.summary.model_dump_json(indent=2, exclude_unset=True))
    else:
        click.echo(result.summary.markdown.rstrip())
    if result.exit_code:
        _exit(result.exit_code, detail=_validation_pointer(validation_json))


@dataclass(frozen=True)
class PrTarget:
    """A local review of a pull request's pushed head."""

    pr_number: int
    head_sha: str
    base_ref: str


@dataclass(frozen=True)
class BranchTarget:
    """A local review of a branch with no open pull request."""

    branch: str
    target_id: str
    base_sha: str


ReviewTarget = PrTarget | BranchTarget


@dataclass(frozen=True)
class ReviewTask:
    """One reviewer subprocess to run: its prompt, where it answers, and the answer's schema."""

    name: str
    prompt_path: Path
    result_path: Path
    schema: str


@dataclass(frozen=True)
class ReviewerOutcome:
    """The exit and spend telemetry of one reviewer subprocess."""

    name: str
    exit_code: int
    result_path: Path
    usage: run_artifact.CallUsage


@dataclass(frozen=True)
class FinalizeResult:
    """A finalized packet: its validation report, its summary when it has evidence, and the exit."""

    report: local_validate.ValidationReport
    summary: local_summary.LocalSummary | None
    exit_code: int


def _finalize_local_review(
    *,
    packet_dir: Path,
    validation_json: Path | None = None,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
    dismissals: tuple[local_validate.Dismissal, ...] = (),
) -> FinalizeResult:
    """Validate a packet and write the artifacts a reader is sent to open.

    Unset output paths resolve into the packet, so the flagless invocation this
    repository documents writes :code:`local-summary.md` as well as the verdict.
    """

    validation_json = validation_json or packet_dir / "local-validation.json"
    json_output = json_output or packet_dir / "local-summary.json"
    markdown_output = markdown_output or packet_dir / "local-summary.md"
    ledger_root = _ledger_root()
    decline_failure = local_validate.snapshot_declines(packet_dir, ledger_root=ledger_root)
    if decline_failure is not None:
        json_output.unlink(missing_ok=True)
        markdown_output.unlink(missing_ok=True)
    report = decline_failure or local_validate.validate_packet(packet_dir, dismissals=dismissals)
    validation_payload = report.model_dump_json(indent=2, exclude_unset=True)
    # The packet directory is normally the caller's own; a mistyped
    # --packet-dir would otherwise crash here on the first write, exiting
    # outside the documented band instead of reporting the missing manifest
    # the validation report already describes.
    validation_json.parent.mkdir(parents=True, exist_ok=True)
    validation_json.write_text(validation_payload)

    if local_validate.evidence_incomplete(report):
        # The ledger records EVERY local review attempt, including the ones
        # that produced no evidence. Without it, a broken run would leave no
        # record at all. It gets no summary, so nothing downstream can
        # mistake it for a review; the validation report it is built from
        # carries a null verdict.
        review_run = run_artifact.write_review_run(
            packet_dir=packet_dir,
            summary=report,
            publication_level=run_artifact.LOCAL_PUBLICATION_LEVEL,
            ledger_root=ledger_root,
        )
        report.review_run = review_run
        _publish_review_run(review_run)
        return FinalizeResult(report=report, summary=None, exit_code=EXIT_EVIDENCE_INCOMPLETE)

    summary = local_summary.write_summary(
        packet_dir=packet_dir,
        json_output=json_output,
        markdown_output=markdown_output,
        dismissals=dismissals,
        ledger_root=ledger_root,
    )
    review_run = summary.review_run
    assert review_run is not None, "write_summary records the run it summarizes"
    _publish_review_run(review_run)
    # Findings are not a failure: the review ran. ``summary.valid`` (the
    # verdict) is carried by the packet alone — see the exit code contract.
    return FinalizeResult(report=report, summary=summary, exit_code=EXIT_SUCCESS)


def _publish_review_run(
    artifact: run_artifact.ReviewRun | run_artifact.DeclineRecord,
    *,
    prefix: str = "review-runs",
    name: str | None = None,
) -> None:
    """Send one local record to the run-report sink; a pass restored from cache never reaches here.

    Never in CI: there the checkout is a pull request's head, and the uploader
    would be its code running with the job's credentials. A local pass already
    runs its own checkout's review code.
    """
    if os.environ.get("GITHUB_ACTIONS") == "true":
        return
    uploader = _review_run_uploader()
    if uploader is not None:
        run_artifact.publish_review_run(artifact, uploader=uploader, prefix=prefix, name=name)


def _ledger_root() -> Path:
    return run_artifact.ledger_root_for(Path.cwd())


def _review_run_uploader() -> Path | None:
    root = _git_output(["rev-parse", "--show-toplevel"]).strip()
    uploader = Path(root) / "scripts" / "upload-moon-run-report.sh"
    return uploader if root and uploader.is_file() else None


def _validation_pointer(validation_json: Path | None) -> str | None:
    return None if validation_json is None else f"See {validation_json}"


def _parse_dismissal_options(values: tuple[str, ...]) -> tuple[local_validate.Dismissal, ...]:
    dismissals: list[local_validate.Dismissal] = []
    for raw_value in values:
        if not raw_value.strip():
            raise click.BadParameter("must use finding-id:rationale")
        dismissals.append(local_validate.RawDismissal(raw=raw_value.strip()))
    return tuple(dismissals)


@local.command("decline")
@click.option(
    "--packet-dir",
    type=click.Path(path_type=Path),
    required=True,
    help="Finalized review run directory whose finding is being answered.",
)
@click.option("--finding", "finding_id", required=True, help="Finding id from the packet summary.")
@click.option("--reason", required=True, help="Why this finding is not being acted on.")
def local_decline_command(*, packet_dir: Path, finding_id: str, reason: str) -> None:
    """Record why a finding was not acted on, for the next convergence round.

    The packet and its verdict are updated only when it is finalized again.
    """

    try:
        artifact = run_artifact.ReviewRun.model_validate_json(
            (packet_dir / run_artifact.PACKET_ARTIFACT_NAME).read_text()
        )
    except (OSError, ValidationError):
        artifact = None
    if artifact is None:
        _exit(
            EXIT_COMMAND_FAILED,
            detail=(
                f"{packet_dir} holds no finalized run to answer. "
                "Run `review-workflow local finalize` first."
            ),
        )
    if not reason.strip():
        _exit(EXIT_USAGE_ERROR, detail="--reason must not be empty.")
    findings = artifact.findings
    finding = next((item for item in findings if item.id == finding_id), None)
    if finding is None:
        known = ", ".join(sorted(item.id for item in findings)) or "none"
        _exit(
            EXIT_USAGE_ERROR,
            detail=f"No finding `{finding_id}` in this run. Findings: {known}.",
        )
    try:
        recorded = run_artifact.record_disposition(
            ledger_artifact_path=run_artifact.ledger_artifact_path(artifact, _ledger_root()),
            finding_id=finding_id,
            reason=reason.strip(),
            finding=finding,
        )
    except FileNotFoundError as missing:
        _exit(
            EXIT_COMMAND_FAILED,
            detail=(
                f"{missing} is gone, so nothing would read this answer back. "
                "Re-run the review in this clone."
            ),
        )
    record = run_artifact.build_decline_record(
        artifact=artifact,
        finding_id=finding_id,
        reason=reason.strip(),
        finding=finding,
        dispositions_on_head=len(recorded),
    )
    _publish_review_run(
        record,
        prefix="review-declines",
        name=run_artifact.decline_object_name(record),
    )
    click.echo(
        f"Recorded `{finding_id}` as declined for {str(artifact.head_sha)[:12]} "
        f"({len(recorded)} disposition(s) on this head)."
    )


@local.command("validate")
@click.option(
    "--packet-dir",
    type=click.Path(path_type=Path),
    required=True,
    help="Review run directory produced by local packet or scripted local-review.",
)
@click.option(
    "--json-output",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional path for the machine-readable validation JSON.",
)
def local_validate_command(
    *,
    packet_dir: Path,
    json_output: Path | None,
) -> None:
    """Validate local packet/result artifacts before trusting a review verdict."""

    report = local_validate.validate_packet(
        packet_dir, dismissals=local_summary.packet_dismissals(packet_dir)
    )
    payload = report.model_dump_json(indent=2, exclude_unset=True)
    if json_output is not None:
        json_output.write_text(payload)
    click.echo(payload)
    # ``valid`` tracks the VERDICT (approve), not the evidence. Only a packet
    # that lost its evidence is a failure here; a complete changes-requested
    # packet is a review that ran, and exits 0 like any other.
    if local_validate.evidence_incomplete(report):
        _exit(EXIT_EVIDENCE_INCOMPLETE, detail=_validation_pointer(json_output))


@local.command("post")
@click.option(
    "--packet-dir",
    type=click.Path(path_type=Path),
    default=Path(".review/run"),
    show_default=True,
    help="Review run directory produced by local run, local packet, or scripted local-review.",
)
@click.option(
    "--pr",
    "pr_number",
    type=int,
    default=None,
    help=(
        "PR number to post the review to. Required for branch-mode packets; "
        "overrides any PR identity already in the manifest."
    ),
)
@click.option(
    "--repo",
    default=None,
    help="Repository owner/name override. Defaults to manifest, git remote origin, or gh.",
)
@click.option(
    "--head",
    "head_sha",
    default=None,
    help=(
        "Commit SHA or ref the reviewed tree is published against. Defaults to "
        "HEAD when inside a git checkout."
    ),
)
@click.option(
    "--from-cache/--no-from-cache",
    "from_cache",
    default=False,
    help=(
        "Mark the posted comment as restored from BuildBuddy cache (adds the "
        "⚡ cached badge to the header). The workflow detects cache hits by "
        "parsing moon's stdout and passes this flag automatically."
    ),
)
@click.option(
    "--cache-hash",
    "cache_hash",
    default=None,
    help="moon cache hash, surfaced in a hidden marker comment for tooling.",
)
def local_post_command(
    *,
    packet_dir: Path,
    pr_number: int | None,
    repo: str | None,
    head_sha: str | None,
    from_cache: bool,
    cache_hash: str | None,
) -> None:
    """Post the local packet summary to the PR."""

    if not packet_dir.is_dir():
        raise click.ClickException(
            f"Packet directory {packet_dir} not found; run `review-workflow local run` first."
        )
    with _packet_dir_lock(packet_dir):
        manifest = _load_packet_manifest(packet_dir)
        resolved_head = _resolve_post_head_sha(head_sha, manifest=manifest)
        _verify_packet_covers_head(manifest, resolved_head)
        resolved_repo = _resolve_post_repo(manifest, repo)
        try:
            summary = local_summary.post_summary(
                packet_dir,
                ledger_root=_ledger_root(),
                pr_number=pr_number,
                repo=resolved_repo,
                head_sha=resolved_head,
                from_cache=from_cache,
                cache_hash=cache_hash,
            )
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
    click.echo(
        f"Posted local review summary for {summary.repo}#{summary.pr_number} at {summary.head_sha}"
    )


@contextlib.contextmanager
def _packet_dir_lock(packet_dir: Path) -> Iterator[None]:
    """Serialize concurrent runs and publications sharing a fixed packet directory."""

    resolved = packet_dir.resolve()
    lock_path = resolved.parent / f"{resolved.name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise click.ClickException(
                f"Another review-workflow run is using {packet_dir} (lock {lock_path}). "
                "Wait for it to finish or pass a distinct --output-dir."
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _load_packet_manifest(packet_dir: Path) -> local_packet.PacketManifest | None:
    try:
        return local_packet.PacketManifest.model_validate_json(
            (packet_dir / "manifest.json").read_text()
        )
    except (OSError, ValidationError):
        return None


def _resolve_post_head_sha(
    head_sha: str | None, *, manifest: local_packet.PacketManifest | None
) -> str | None:
    if head_sha is not None:
        candidate = head_sha.strip()
        if not candidate:
            raise click.ClickException("--head must not be empty.")
        if len(candidate) == 40 and all(c in "0123456789abcdef" for c in candidate.lower()):
            return candidate
        resolved = _git_output(["rev-parse", "--verify", f"{candidate}^{{commit}}"]).strip()
        return resolved or candidate
    # Head-only packets (produced without review_tree_sha) keep their recorded head
    # unless the caller explicitly overrides --head, so advancing HEAD never stamps
    # an unreviewed commit.
    if manifest is not None and not manifest.review_tree_sha and manifest.head_sha:
        return None
    return _git_output(["rev-parse", "--verify", "HEAD^{commit}"]).strip() or None


def _verify_packet_covers_head(
    manifest: local_packet.PacketManifest | None, head_sha: str | None
) -> None:
    if not head_sha or manifest is None:
        return
    if manifest.review_tree_sha:
        commit_tree = _git_output(["rev-parse", "--verify", f"{head_sha}^{{tree}}"]).strip()
        if not commit_tree:
            raise click.ClickException(
                f"Cannot verify that commit {head_sha[:12]} matches packet tree "
                f"{manifest.review_tree_sha[:12]}: commit not found locally."
            )
        if commit_tree != manifest.review_tree_sha:
            index_tree = _git_output(["write-tree"]).strip()
            if index_tree and index_tree == manifest.review_tree_sha:
                raise click.ClickException(
                    f"Packet tree {manifest.review_tree_sha[:12]} matches your staged index, "
                    f"not {head_sha[:12]} ({commit_tree[:12]}). "
                    "Commit the staged changes and push before posting."
                )
            raise click.ClickException(
                f"Packet tree {manifest.review_tree_sha[:12]} does not match "
                f"{head_sha[:12]}'s tree ({commit_tree[:12]}). "
                "Re-run `review-workflow local run` for this commit before posting."
            )
        return
    if manifest.head_sha and head_sha != manifest.head_sha:
        head_tree = _git_output(["rev-parse", "--verify", f"{head_sha}^{{tree}}"]).strip()
        recorded_tree = _git_output(
            ["rev-parse", "--verify", f"{manifest.head_sha}^{{tree}}"]
        ).strip()
        if not head_tree or not recorded_tree or head_tree != recorded_tree:
            raise click.ClickException(
                f"Packet recorded head {manifest.head_sha[:12]} (with no review_tree_sha) "
                f"and cannot be proved to cover {head_sha[:12]}."
            )


def _resolve_repo(repo: str | None) -> str:
    return resolve_repository(repo) or current_repository()


def _resolve_post_repo(
    manifest: local_packet.PacketManifest | None, repo: str | None
) -> str | None:
    if repo is not None:
        return repo
    if manifest is not None and manifest.repo and "/" in manifest.repo:
        return None
    return _resolve_repo(None)


def _local_run_next_step_hint(
    summary: local_summary.LocalSummary | None,
    *,
    pr_number: int | None,
) -> str | None:
    if summary is None:
        return None
    if summary.verdict == "changes-requested":
        return (
            "Next: fix blocking findings (or record accepted ones with "
            "`review-workflow local decline`), stage or commit locally, and rerun "
            "`review-workflow local run` — no push or `local post` needed until approved."
        )
    if summary.verdict == "approve":
        if pr_number is None:
            return (
                "Next: commit if staged, push once, and run "
                "`review-workflow local post --pr <number>` to publish without re-reviewing."
            )
        return f"Next: run `review-workflow local post --pr {pr_number}` to publish the verdict."
    return None


@local.command("run")
@click.option(
    "--repo", default=None, help="Repository owner/name. Defaults to git remote origin or gh."
)
@click.option(
    "--pr",
    "pr_number",
    type=int,
    default=None,
    help="Pull request number (omit for branch-mode local convergence).",
)
@click.option(
    "--base",
    "base_ref",
    default=None,
    help="Base ref or commit SHA. Defaults to merge-base with the PR's base branch or the default branch.",
)
@click.option(
    "--head",
    "head_sha_arg",
    default=None,
    help="Commit SHA the reviewed tree sits on. Defaults to HEAD.",
)
@click.option(
    "--tree",
    "tree_sha_arg",
    default=None,
    help="Tree SHA to review (index must match).",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=Path(".review/run"),
    show_default=True,
    help="Review run directory.",
)
@click.option(
    "--driver",
    "review_driver",
    type=click.Choice(ladder.DRIVERS),
    default=None,
    envvar="REVIEW_DRIVER",
    help="Use only this driver's rungs of the model ladder.",
)
@click.option(
    "--follow-up",
    "follow_up_mode",
    is_flag=True,
    help="Judge whether committed HEAD addresses the PR's open review threads. Requires --pr.",
)
@click.option(
    "--triage/--no-triage",
    "triage_enabled",
    default=True,
    show_default=True,
    help="Narrow specialists with triage before fan-out. Pass --no-triage for all specialists.",
)
@click.option("--event-action", default="synchronize")
@click.option("--sequential", is_flag=True, help="Run reviewers sequentially.")
@click.option("--codex-bin", default="codex", show_default=True)
@click.option("--claude-bin", default="claude", show_default=True)
@click.option("--antigravity-bin", default="agy", show_default=True)
@click.option(
    "--json-output",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional path for the machine-readable summary JSON.",
)
@click.option(
    "--markdown-output",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional path for the Markdown summary.",
)
@click.option(
    "--dismiss-finding",
    "dismiss_finding",
    multiple=True,
    callback=lambda _ctx, _param, value: _parse_dismissal_options(value),
    help="Dismiss a current packet finding as finding-id:rationale. May be repeated.",
)
def local_run_command(
    *,
    repo: str | None,
    pr_number: int | None,
    base_ref: str | None,
    head_sha_arg: str | None,
    tree_sha_arg: str | None,
    output_dir: Path,
    review_driver: local_run.DriverChoice | None,
    follow_up_mode: bool,
    triage_enabled: bool,
    event_action: str,
    sequential: bool,
    codex_bin: str,
    claude_bin: str,
    antigravity_bin: str,
    json_output: Path | None,
    markdown_output: Path | None,
    dismiss_finding: tuple[local_validate.Dismissal, ...],
) -> None:
    """Run one local review pass against staged or committed branch changes (or a PR with --pr).

    Prefer branch mode (omit --pr) while iterating: fix findings, stage or
    commit locally, and rerun until approved, then push once and publish with
    review-workflow local post --pr <number>.
    """

    resolved_repo = resolve_repository(repo)
    resolved = _resolve_local_run_or_fail(
        driver=review_driver,
        repo=resolved_repo,
        pr_number=pr_number,
        head_arg=head_sha_arg,
        base_arg=base_ref,
        tree_arg=tree_sha_arg,
        follow_up=follow_up_mode,
        no_triage=not triage_enabled,
    )
    if resolved.follow_up:
        assert resolved.pr_number is not None
        with _packet_dir_lock(output_dir):
            _execute_local_follow_up(
                repo=resolved_repo,
                pr_number=resolved.pr_number,
                review_driver=resolved.driver,
                claude_bin=claude_bin,
                codex_bin=codex_bin,
                antigravity_bin=antigravity_bin,
                output_dir=output_dir,
            )
        return

    assert resolved.base_sha is not None
    with _packet_dir_lock(output_dir):
        summary = _execute_scripted_local_review(
            repo=resolved_repo,
            pr_number=resolved.pr_number,
            tree_sha_arg=resolved.tree_sha,
            head_sha_arg=resolved.head_sha,
            event_action=event_action,
            base_ref=resolved.base_sha,
            output_dir=output_dir,
            codex_bin=codex_bin,
            review_driver=resolved.driver,
            claude_bin=claude_bin,
            antigravity_bin=antigravity_bin,
            sequential=sequential,
            triage_enabled=triage_enabled,
            json_output=json_output,
            markdown_output=markdown_output,
            dismiss_finding=dismiss_finding,
            known_pr_head_sha=resolved.head_sha if resolved.pr_number is not None else None,
        )
    hint = _local_run_next_step_hint(summary, pr_number=resolved.pr_number)
    if hint:
        click.echo("")
        click.echo(hint)


@local.command("resolve")
@click.option("--repo", default=None, help="Repository owner/name override.")
@click.option("--pr", "pr_number", type=int, default=None, help="Pull request number.")
@click.option("--base", "base_ref", default=None, help="Base ref or commit SHA.")
@click.option("--head", "head_sha_arg", default=None, help="Commit SHA override.")
@click.option("--tree", "tree_sha_arg", default=None, help="Tree SHA override.")
@click.option(
    "--driver",
    "review_driver",
    type=click.Choice(ladder.DRIVERS),
    default=None,
    envvar="REVIEW_DRIVER",
    help="Use only this driver's rungs of the model ladder.",
)
@click.option("--follow-up", "follow_up_mode", is_flag=True)
@click.option("--triage/--no-triage", "triage_enabled", default=True, show_default=True)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["json", "shell"]),
    default="json",
    show_default=True,
)
def local_resolve_command(
    *,
    repo: str | None,
    pr_number: int | None,
    base_ref: str | None,
    head_sha_arg: str | None,
    tree_sha_arg: str | None,
    review_driver: local_run.DriverChoice | None,
    follow_up_mode: bool,
    triage_enabled: bool,
    output_format: str,
) -> None:
    """Resolve local review inputs (driver filter, base, tree, head) for thin wrapper scripts."""

    resolved = _resolve_local_run_or_fail(
        driver=review_driver,
        repo=resolve_repository(repo),
        pr_number=pr_number,
        head_arg=head_sha_arg,
        base_arg=base_ref,
        tree_arg=tree_sha_arg,
        follow_up=follow_up_mode,
        no_triage=not triage_enabled,
    )
    if output_format == "shell":
        click.echo(local_run.render_shell_assignments(resolved))
    else:
        click.echo(resolved.model_dump_json(indent=2))


def _resolve_local_run_or_fail(
    *,
    driver: local_run.DriverChoice | None,
    repo: str | None,
    pr_number: int | None,
    head_arg: str | None,
    base_arg: str | None,
    tree_arg: str | None,
    follow_up: bool,
    no_triage: bool,
) -> local_run.ResolvedLocalRun:
    try:
        repo_root = local_run.git_repo_root()
        return local_run.resolve_local_run(
            repo_root,
            driver=driver,
            repo=repo,
            pr_number=pr_number,
            head_arg=head_arg,
            base_arg=base_arg,
            tree_arg=tree_arg,
            follow_up=follow_up,
            no_triage=no_triage,
        )
    except (ValueError, subprocess.CalledProcessError) as exc:
        raise click.ClickException(str(exc)) from exc


@local.command("check-approval")
@click.option(
    "--pr",
    "pr_number",
    type=int,
    default=None,
    help="Pull request number. Resolves head, tree, and merge-base via gh and git.",
)
@click.option("--repo", default=None, help="Repository owner/name override.")
@click.option(
    "--head",
    "head_sha_arg",
    default=None,
    help="Commit SHA or ref to check. Defaults to HEAD when --pr is omitted.",
)
@click.option("--tree", "tree_sha_arg", default=None, help="Explicit tree SHA override.")
@click.option("--base", "base_ref", default=None, help="Base ref or merge-base SHA override.")
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON.")
def local_check_approval_command(
    *,
    pr_number: int | None,
    repo: str | None,
    head_sha_arg: str | None,
    tree_sha_arg: str | None,
    base_ref: str | None,
    as_json: bool,
) -> None:
    """Verify an approving local review exists in the clone's review ledger."""

    try:
        repo_root = local_run.git_repo_root()
        head_sha, tree_sha, base_sha = _resolve_approval_target(
            repo_root,
            pr_number=pr_number,
            repo=resolve_repository(repo, cwd=repo_root),
            head_arg=head_sha_arg,
            tree_arg=tree_sha_arg,
            base_arg=base_ref,
        )
        result = local_approval.check_local_approval(
            repo_root,
            base_sha=base_sha,
            tree_sha=tree_sha,
            head_sha=head_sha,
            pr_number=pr_number,
        )
    except (ValueError, subprocess.CalledProcessError) as exc:
        raise click.ClickException(str(exc)) from exc

    if as_json:
        click.echo(result.model_dump_json(indent=2))
    elif result.approved:
        click.echo(
            f"review: approve (run {result.run_id}, tree {(result.tree_sha or '')[:12]}, "
            f"base {result.base_sha[:12]}, {result.artifact_path})"
        )
    else:
        click.echo(f"review: MISSING — {result.reason}")

    if not result.approved:
        _exit(EXIT_GATE_UNSATISFIED)


def _resolve_approval_target(
    repo_root: Path,
    *,
    pr_number: int | None,
    repo: str | None,
    head_arg: str | None,
    tree_arg: str | None,
    base_arg: str | None,
) -> tuple[str | None, str | None, str]:
    if pr_number is not None:
        refs = local_run.fetch_pr_refs(pr_number, repo=repo)
        head_sha = local_run.resolve_commit_sha(repo_root, head_arg) if head_arg else refs.head_sha
        if tree_arg is None or base_arg is None:
            local_run.ensure_pr_head_commit(repo_root, pr_number, head_sha)
        tree_sha = tree_arg or local_run.resolve_tree_sha(repo_root, head_sha)
        if base_arg is None:
            remote_base = local_run.ensure_remote_branch(
                repo_root, refs.base_ref, expected_ancestor=refs.base_sha
            )
            base_sha = local_run.resolve_merge_base(repo_root, remote_base, head_sha)
        else:
            base_sha = local_run.resolve_merge_base(repo_root, base_arg, head_sha)
        return head_sha, tree_sha, base_sha

    if head_arg is not None:
        head_sha: str | None = local_run.resolve_commit_sha(repo_root, head_arg)
    elif tree_arg is not None and base_arg is not None and len(base_arg.strip()) == 40:
        head_sha = None
    else:
        head_sha = local_run.resolve_commit_sha(repo_root, "HEAD")

    tree_sha = tree_arg or (local_run.resolve_tree_sha(repo_root, head_sha) if head_sha else None)
    if base_arg is not None:
        base_sha = local_run.resolve_merge_base(repo_root, base_arg, head_sha or "HEAD")
    else:
        base_sha = local_run.resolve_merge_base(
            repo_root, local_run.default_base_ref(repo_root), head_sha or "HEAD"
        )
    return head_sha, tree_sha, base_sha


@main.group()
def scripted() -> None:
    """Drive local reviews through scripted local reviewer subprocesses."""


@scripted.command("local-review")
@click.option("--repo", default=None, help="Repository owner/name. Defaults to gh repo view.")
@click.option(
    "--pr", "pr_number", type=int, default=None, help="PR number. Defaults to gh pr view."
)
@click.option(
    "--tree",
    "tree_sha_arg",
    default=None,
    help=(
        "Tree SHA to review, which the index must describe. Pair with --base for "
        "the cacheable review task."
    ),
)
@click.option(
    "--head",
    "head_sha_arg",
    default=None,
    help=(
        "Commit the reviewed tree sits on. Provenance, not identity: a review "
        "reads a diff from a base to a tree. When --pr is also supplied, PR "
        "review history still informs the mode."
    ),
)
@click.option("--event-action", default="synchronize")
@click.option("--base", "base_ref", default="origin/main", show_default=True)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Review run directory. Defaults to a fresh "
        "review-workflow/<repo>/<target>/<worktree>/runs/<run> under the system temp directory."
    ),
)
@click.option(
    "--codex-bin",
    default="codex",
    show_default=True,
    help="Resolved to the version this package pins unless given as an absolute path.",
)
@click.option(
    "--driver",
    "review_driver",
    type=click.Choice(ladder.DRIVERS),
    default=None,
    envvar="REVIEW_DRIVER",
    help="Use only this driver's rungs of the model ladder.",
)
@click.option(
    "--claude-bin",
    default="claude",
    show_default=True,
    help="Resolved to the version this package pins unless given as an absolute path.",
)
@click.option(
    "--antigravity-bin",
    default="agy",
    show_default=True,
    help="Absolute path to agy; default resolves pinned agy@TESTED_AGY_VERSION via mise.",
)
@click.option("--sequential", is_flag=True, help="Run reviewers sequentially.")
@click.option(
    "--triage/--no-triage",
    "triage_enabled",
    default=True,
    show_default=True,
    help=(
        "Before fan-out, run a single triage subprocess to narrow the specialist "
        "set to those actually implicated by the diff. This is the DEFAULT; pass "
        "--no-triage to run the full specialist set. Audit lands in "
        "review-triage.json. On any triage failure the run falls back to the "
        "unfiltered specialist set."
    ),
)
@click.option(
    "--json-output",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional path for the machine-readable summary JSON.",
)
@click.option(
    "--markdown-output",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional path for the Markdown summary.",
)
@click.option(
    "--dismiss-finding",
    "dismiss_finding",
    multiple=True,
    callback=lambda _ctx, _param, value: _parse_dismissal_options(value),
    help="Dismiss a current packet finding as finding-id:rationale. May be repeated.",
)
def scripted_local_review_command(
    *,
    repo: str | None,
    pr_number: int | None,
    tree_sha_arg: str | None,
    head_sha_arg: str | None,
    event_action: str,
    base_ref: str,
    output_dir: Path | None,
    codex_bin: str,
    review_driver: local_run.DriverChoice | None,
    claude_bin: str,
    antigravity_bin: str,
    sequential: bool,
    triage_enabled: bool,
    json_output: Path | None,
    markdown_output: Path | None,
    dismiss_finding: tuple[local_validate.Dismissal, ...],
) -> None:
    """Run one local review pass using scripted local reviewers."""

    _execute_scripted_local_review(
        repo=repo,
        pr_number=pr_number,
        tree_sha_arg=tree_sha_arg,
        head_sha_arg=head_sha_arg,
        event_action=event_action,
        base_ref=base_ref,
        output_dir=output_dir,
        codex_bin=codex_bin,
        review_driver=review_driver,
        claude_bin=claude_bin,
        antigravity_bin=antigravity_bin,
        sequential=sequential,
        triage_enabled=triage_enabled,
        json_output=json_output,
        markdown_output=markdown_output,
        dismiss_finding=dismiss_finding,
    )


def _execute_scripted_local_review(
    *,
    repo: str | None,
    pr_number: int | None,
    tree_sha_arg: str | None,
    head_sha_arg: str | None,
    event_action: str,
    base_ref: str,
    output_dir: Path | None,
    codex_bin: str,
    review_driver: local_run.DriverChoice | None,
    claude_bin: str,
    sequential: bool,
    triage_enabled: bool,
    json_output: Path | None,
    markdown_output: Path | None,
    dismiss_finding: tuple[local_validate.Dismissal, ...],
    known_pr_head_sha: str | None = None,
    antigravity_bin: str = "agy",
) -> local_summary.LocalSummary | None:
    # A run with no usable rung cannot review. Note it now, so nothing below
    # pays to rediscover it, but keep going: building the packet needs no
    # driver, and the fallback reviews the packet.
    models = _load_ladder()
    rung, quota_block = _choose_rung(
        models,
        review_driver,
        claude_bin=claude_bin,
        codex_bin=codex_bin,
        antigravity_bin=antigravity_bin,
    )
    tried_rungs: set[ladder.Rung] = {rung} if rung is not None else set()
    resolved_repo = _resolve_repo(repo)
    reviewed_tree = _reviewed_tree(tree_sha_arg)
    resolved_pr = pr_number
    target: ReviewTarget
    if tree_sha_arg is not None or head_sha_arg is not None:
        # Cacheable task mode: caller passed explicit --tree/--base. If a PR
        # number is also available, keep that PR identity so prior review
        # comments/statuses can drive follow-up/no-op classification.
        local_head = _git_output(["rev-parse", "HEAD"]).strip()
        if head_sha_arg is not None and local_head and local_head != head_sha_arg:
            raise click.ClickException(
                "Local HEAD does not match --head; refusing to review stale code. "
                f"local={local_head[:12]} --head={head_sha_arg[:12]}. Check out the "
                "expected SHA before invoking, or update --head."
            )
        head_sha = head_sha_arg or local_head
        if resolved_pr is not None:
            remote_head = known_pr_head_sha or _pr_head_sha(resolved_repo, resolved_pr)
            if remote_head != head_sha:
                raise click.ClickException(
                    f"PR #{resolved_pr} head is {remote_head[:12]} but --head is "
                    f"{head_sha[:12]}. Use the PR's current head or omit --pr."
                )
            target = PrTarget(pr_number=resolved_pr, head_sha=remote_head, base_ref=base_ref)
        else:
            resolved_base_sha = _resolve_base_sha(base_ref)
            # Key the convergence baseline on the branch (head-independent),
            # not on the (base, head) pair. The pair is unique per commit, so a
            # diff-<base>-<head> target_id makes every fix-iteration a fresh
            # `mode: first` full review — the baseline lookup
            # (latest_artifact_for_target) never finds the prior review in this
            # branch's lineage, so convergence (delta-only re-review against
            # the last reviewed head) can never engage. A detached HEAD with no
            # PR falls back to the diff-keyed id, so no prior is found and the
            # review runs full.
            branch_name = _git_output(["branch", "--show-current"]).strip()
            if branch_name:
                target = BranchTarget(
                    branch=branch_name,
                    target_id=(
                        f"branch-{_safe_target_part(branch_name)}"
                        f"-{_safe_target_part(resolved_base_sha[:12])}"
                    ),
                    base_sha=resolved_base_sha,
                )
            else:
                target = BranchTarget(
                    branch="(explicit-shas)",
                    target_id=f"diff-{resolved_base_sha[:12]}-{reviewed_tree[:12]}",
                    base_sha=resolved_base_sha,
                )
            resolved_pr = None
    else:
        if resolved_pr is None:
            target = _resolve_branch_review_target(repo=resolved_repo, base_ref=base_ref)
        else:
            target = PrTarget(
                pr_number=resolved_pr,
                head_sha=_pr_head_sha(resolved_repo, resolved_pr),
                base_ref=base_ref,
            )
        local_head = _git_output(["rev-parse", "HEAD"]).strip()
        if isinstance(target, PrTarget):
            remote_head = target.head_sha
            resolved_pr = target.pr_number
            if local_head != remote_head:
                raise click.ClickException(
                    "Local HEAD does not match the PR head; refusing to review stale remote code. "
                    f"local={local_head[:12]} pr={remote_head[:12]}. Push the branch as draft first."
                )
            head_sha = remote_head
        else:
            resolved_pr = None
            head_sha = local_head

    if resolved_pr is not None:
        # A pull-request review answers for the pushed head, and the verdict is
        # published against that commit. Staged work sits on top of it and
        # nobody else can see it, so reviewing it here would attest to a tree
        # the pull request does not carry.
        pushed_tree = _git_output(["rev-parse", f"{head_sha}^{{tree}}"]).strip()
        if pushed_tree and pushed_tree != reviewed_tree:
            raise click.ClickException(
                f"The index does not match the tree of PR #{resolved_pr}'s head "
                f"{head_sha[:12]}. Commit and push staged work, or review the branch "
                "without --pr."
            )

    target_scope = f"pr-{target.pr_number}" if isinstance(target, PrTarget) else target.target_id
    packet_dir = output_dir or _default_local_review_dir(
        repo=resolved_repo,
        target=target_scope,
        cwd=Path.cwd(),
        reviewed_oid=reviewed_tree,
    )
    manifest = _acquire_local_packet(
        repo=resolved_repo,
        target=target,
        head_sha=head_sha,
        reviewed_tree=reviewed_tree,
        event_action=event_action,
        packet_dir=packet_dir,
        driver_is_blocked=rung is None,
    )
    # Run command specialists before triage and before any driver handoff.
    # Under GITHUB_ACTIONS=true, _run_command_specialists stops before model
    # calls start. Local runs write command results before any model driver
    # check so in-session finalization still has them.
    command_exit = _run_command_specialists(
        manifest=manifest,
        packet_dir=packet_dir,
        cwd=Path.cwd(),
        models=models,
        driver=review_driver,
        claude_bin=claude_bin,
        codex_bin=codex_bin,
        antigravity_bin=antigravity_bin,
    )
    if command_exit:
        manifest.review_origin = "ci" if os.environ.get("GITHUB_ACTIONS") == "true" else "local"
        (packet_dir / "manifest.json").write_text(
            manifest.model_dump_json(indent=2, exclude_unset=True)
        )
        _, validation_json = _finalize_and_echo_scripted_review(
            packet_dir=packet_dir,
            json_output=json_output,
            markdown_output=markdown_output,
            dismissals=dismiss_finding,
        )
        _exit(command_exit, detail=_validation_pointer(validation_json))
    # Neither the handoff nor a packet with no reviewers launches a driver.
    if rung is not None and manifest.kind != "none":
        claude_bin, codex_bin, antigravity_bin = _prepare_driver_bins(
            rung.driver,
            claude_bin=claude_bin,
            codex_bin=codex_bin,
            antigravity_bin=antigravity_bin,
        )
    if triage_enabled and rung is not None and manifest.kind == "specialist":
        manifest, rung, quota_block, claude_bin, codex_bin, antigravity_bin = (
            _run_triage_with_failover(
                models=models,
                review_driver=review_driver,
                rung=rung,
                tried_rungs=tried_rungs,
                manifest=manifest,
                packet_dir=packet_dir,
                claude_bin=claude_bin,
                codex_bin=codex_bin,
                antigravity_bin=antigravity_bin,
                cwd=Path.cwd(),
            )
        )
    elif triage_enabled and rung is not None:
        click.echo("triage skipped: packet kind is not specialist.")
    # Stamp cache-neutral producer provenance into the packet so a later CI
    # cache hit can report the producing driver and execution environment.
    # Coverage stays nondeterministic because triage is a model call and the
    # driver is out of the Moon cache key, so the manifest and triage audit
    # record the producing driver. This runs after triage so triage's
    # manifest rewrite cannot drop the attribution, and mid-run failover
    # restamps on each rung switch.
    manifest.review_origin = "ci" if os.environ.get("GITHUB_ACTIONS") == "true" else "local"
    _stamp_manifest_rung(manifest, packet_dir, rung)
    # A `none` packet has no reviewers to run, so the driver's quota is
    # irrelevant to it: it validates to approve on its own. Refusing the one
    # case that provably needs no driver would be the wrong place to stop.
    if (rung is None or quota_block is not None) and manifest.kind != "none":
        # Triage was skipped or never completed, so the packet still carries
        # the full routed specialist set — broader coverage than a triaged
        # run, which is the safe direction to fail in.
        _hand_off_to_in_session_review(block=quota_block, manifest=manifest, packet_dir=packet_dir)
    if rung is None:
        review_exit = 0
    else:
        review_exit, rung = _run_reviewers_with_failover(
            models=models,
            review_driver=review_driver,
            rung=rung,
            tried_rungs=tried_rungs,
            manifest=manifest,
            packet_dir=packet_dir,
            claude_bin=claude_bin,
            codex_bin=codex_bin,
            antigravity_bin=antigravity_bin,
            sequential=sequential,
            cwd=Path.cwd(),
        )
    result, validation_json = _finalize_and_echo_scripted_review(
        packet_dir=packet_dir,
        json_output=json_output,
        markdown_output=markdown_output,
        dismissals=dismiss_finding,
    )
    summary = result.summary
    # A reviewer failure (13) or trust violation (12) is the CAUSE; the
    # finalizer's evidence-incomplete (11) is only its downstream symptom. Report
    # the cause, so "the review tooling broke" never reads as "the review has
    # something to say".
    exit_code = review_exit or result.exit_code
    if exit_code:
        # A driver that ran out of quota mid-fan-out leaves the same wreckage
        # as broken machinery. It is marked by now, so name the real cause —
        # and the packet is still on disk, so offer the same fallback.
        #
        # Never over a trust violation, though: that exit means a reviewer
        # edited tracked source, so the packet is exactly what we refuse to
        # trust. Handing it on would turn "output not trusted" into an
        # instruction to finalize it. The validation pointer rides along
        # either way — the partial results and their errors are still there.
        quota_block = (
            None
            if exit_code == EXIT_TRUST_VIOLATION or rung is None
            else driver_quota.active_block(rung.driver, state_dir=driver_quota.state_dir())
        )
        if quota_block is not None:
            _hand_off_to_in_session_review(
                block=quota_block,
                manifest=manifest,
                packet_dir=packet_dir,
                detail=_validation_pointer(validation_json),
            )
        _exit(exit_code, detail=_validation_pointer(validation_json))
    return summary


@scripted.command("local-follow-up")
@click.option("--repo", default=None, help="Repository owner/name. Defaults to gh repo view.")
@click.option("--pr", "pr_number", type=int, required=True)
@click.option(
    "--driver",
    "review_driver",
    type=click.Choice(ladder.DRIVERS),
    default=None,
    envvar="REVIEW_DRIVER",
    help="Use only this driver's rungs of the model ladder.",
)
@click.option(
    "--claude-bin",
    default="claude",
    show_default=True,
    help="Resolved to the version this package pins unless given as an absolute path.",
)
@click.option(
    "--codex-bin",
    default="codex",
    show_default=True,
    help="Resolved to the version this package pins unless given as an absolute path.",
)
@click.option("--antigravity-bin", default="agy", show_default=True)
@click.option("--output-dir", type=click.Path(path_type=Path), default=None)
def scripted_local_follow_up_command(
    *,
    repo: str | None,
    pr_number: int,
    review_driver: local_run.DriverChoice | None,
    claude_bin: str,
    codex_bin: str,
    antigravity_bin: str,
    output_dir: Path | None,
) -> None:
    """Judge whether committed HEAD, pushed or not, addresses the PR's open review threads.

    The verdict is never written to the review ledger: the next local review
    would read an approval there as a reviewed diff, and this pass reads threads.
    """

    _execute_local_follow_up(
        repo=repo,
        pr_number=pr_number,
        review_driver=review_driver,
        claude_bin=claude_bin,
        codex_bin=codex_bin,
        antigravity_bin=antigravity_bin,
        output_dir=output_dir,
    )


def _execute_local_follow_up(
    *,
    repo: str | None,
    pr_number: int,
    review_driver: local_run.DriverChoice | None,
    claude_bin: str,
    codex_bin: str,
    output_dir: Path | None,
    antigravity_bin: str = "agy",
) -> None:
    resolved_repo = _resolve_repo(repo)
    owner, name = _repo_parts(resolved_repo, repo_owner="", repo_name="")
    head_sha = _git_output(["rev-parse", "HEAD"]).strip()
    pushed_head = _pr_head_sha(resolved_repo, pr_number)
    follow_up._ensure_commit_available(Path.cwd(), pushed_head)
    try:
        follow_up.run_git(["merge-base", "--is-ancestor", pushed_head, head_sha])
    except subprocess.CalledProcessError as error:
        if error.returncode != 1:
            raise
        raise click.ClickException(
            f"HEAD {head_sha[:12]} does not build on PR #{pr_number}'s head "
            f"{pushed_head[:12]}; check out the PR branch before judging its threads."
        ) from error
    decision = ReviewDecisionRecord.from_decision(
        ReviewDecision(
            mode="follow_up",
            reason=f"local follow-up of PR #{pr_number} threads since {pushed_head[:12]}",
            specialists=(),
            prior_bot_inline_comments=0,
            prior_bot_pr_comments=0,
            latest_bot_verdict=None,
            latest_bot_activity=None,
            base_sha=pushed_head,
            head_sha=head_sha,
            files=(),
            commits_since_review=(),
        )
    )
    context = _context_payload(
        repo=resolved_repo,
        repo_owner=owner,
        repo_name=name,
        pr_number=pr_number,
        head_sha=head_sha,
        decision=decision,
        base_sha=pushed_head,
    )
    packet_dir = output_dir or _default_local_review_dir(
        repo=resolved_repo,
        target=f"pr-{pr_number}-follow-up",
        cwd=Path.cwd(),
        reviewed_oid=head_sha,
    )
    manifest = local_packet.write_packet(
        context=context, decision=decision, pr_payload=None, output_dir=packet_dir
    )
    click.echo(f"Built local follow-up for PR #{pr_number} at {head_sha[:12]} in {packet_dir}.")
    models = _load_ladder()
    rung, quota_block = _choose_rung(
        models,
        review_driver,
        claude_bin=claude_bin,
        codex_bin=codex_bin,
        antigravity_bin=antigravity_bin,
    )
    tried_rungs: set[ladder.Rung] = {rung} if rung is not None else set()
    if rung is None:
        # Not the in-session handoff: its recipe ends in `local finalize`,
        # which writes the ledger this pass must stay out of.
        if quota_block is not None:
            _echo_driver_quota_block(quota_block)
        _exit(EXIT_DRIVER_QUOTA_EXHAUSTED)
    claude_bin, codex_bin, antigravity_bin = _prepare_driver_bins(
        rung.driver, claude_bin=claude_bin, codex_bin=codex_bin, antigravity_bin=antigravity_bin
    )
    _stamp_manifest_rung(manifest, packet_dir, rung)
    review_exit, rung = _run_reviewers_with_failover(
        models=models,
        review_driver=review_driver,
        rung=rung,
        tried_rungs=tried_rungs,
        manifest=manifest,
        packet_dir=packet_dir,
        claude_bin=claude_bin,
        codex_bin=codex_bin,
        antigravity_bin=antigravity_bin,
        sequential=True,
        cwd=Path.cwd(),
    )
    summary = local_summary.summarize_packet(packet_dir)
    (packet_dir / "local-validation.json").write_text(
        summary.model_dump_json(indent=2, exclude_unset=True)
    )
    if review_exit or local_validate.evidence_incomplete(summary):
        if review_exit != EXIT_TRUST_VIOLATION:
            block = driver_quota.active_block(rung.driver, state_dir=driver_quota.state_dir())
            if block is not None:
                _echo_driver_quota_block(block)
                _exit(
                    EXIT_DRIVER_QUOTA_EXHAUSTED,
                    detail=_validation_pointer(packet_dir / "local-validation.json"),
                )
        _exit(
            review_exit or EXIT_EVIDENCE_INCOMPLETE,
            detail=_validation_pointer(packet_dir / "local-validation.json"),
        )
    (packet_dir / "local-summary.md").write_text(str(summary.markdown))
    click.echo(str(summary.markdown).rstrip())


@main.group(hidden=True)
def codex() -> None:
    """Deprecated alias for scripted commands."""


codex.add_command(scripted_local_review_command, "local-review")


def _default_local_review_dir(*, repo: str, target: object, cwd: Path, reviewed_oid: str) -> Path:
    repo_slug = repo.replace("/", "-")
    worktree_slug = hashlib.sha256(str(cwd.resolve()).encode()).hexdigest()[:12]
    target_slug = _safe_target_part(str(target))
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    nonce = uuid.uuid4().hex[:8]
    run_slug = (
        f"{timestamp}-{_safe_target_part(reviewed_oid[:12] or 'unknown')}-{os.getpid()}-{nonce}"
    )
    return (
        Path(tempfile.gettempdir())
        / "review-workflow"
        / repo_slug
        / target_slug
        / worktree_slug
        / "runs"
        / run_slug
    )


def _record_latest_local_review_dir(packet_dir: Path) -> None:
    runs_dir = packet_dir.parent
    if runs_dir.name != "runs":
        return
    scope_dir = runs_dir.parent
    latest_file = scope_dir / "latest"
    with suppress(OSError):
        latest_file.write_text(str(packet_dir) + "\n")


def _finalize_and_echo_scripted_review(
    *,
    packet_dir: Path,
    json_output: Path | None,
    markdown_output: Path | None,
    dismissals: tuple[local_validate.Dismissal, ...],
) -> tuple[FinalizeResult, Path]:
    validation_json = packet_dir / "local-validation.json"
    result = _finalize_local_review(
        packet_dir=packet_dir,
        validation_json=validation_json,
        json_output=json_output or packet_dir / "local-summary.json",
        markdown_output=markdown_output or packet_dir / "local-summary.md",
        dismissals=dismissals,
    )
    if result.summary is None:
        click.echo(result.report.model_dump_json(indent=2, exclude_unset=True))
    else:
        click.echo(result.summary.markdown.rstrip())
    return result, validation_json


COMMAND_SPECIALIST_TIMEOUT_SECONDS = 300
"""Maximum wall-clock runtime for one command specialist execution."""


def _record_command_specialist_failure(
    results_dir: Path, logs_dir: Path, name: str, message: str
) -> None:
    (results_dir / f"{name}.json").unlink(missing_ok=True)
    (logs_dir / f"{name}.stderr.log").write_text(message.rstrip() + "\n", encoding="utf-8")
    click.echo(f"{name}: {message}", err=True)


def _claude_oauth_token(repo_cwd: Path) -> str | None:
    """The subscription OAuth token Claude reviewers run with, if one is configured."""

    # Read only for reviewer subprocesses so ambient workers in the same shell
    # do not inherit it.
    if token := os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
        return token
    token_dir = os.environ.get("AGENT_IDENTITY_KEY_DIR") or (
        load_repo_config(repo_cwd).claude.token_dir
    )
    token_file = Path(token_dir).expanduser() / "claude-oauth-token" if token_dir else None
    return token_file.read_text().strip() if token_file and token_file.is_file() else None


def _command_specialist_env(
    *,
    cwd: Path,
    branch_base_sha: str,
    reviewed_tree: str,
    diff_path: Path,
    models: ladder.Ladder,
    driver: str | None,
    claude_bin: str,
    codex_bin: str,
    antigravity_bin: str,
) -> dict[str, str]:
    usable_cache: dict[str, bool] = {}
    effective_driver = driver or ("codex" if os.environ.get("HARNESS_AGENT_DRIVER") else None)

    def driver_usable(name: str) -> bool:
        if name not in usable_cache:
            usable_cache[name] = (
                _driver_unusable(
                    name,
                    claude_bin=claude_bin,
                    codex_bin=codex_bin,
                    antigravity_bin=antigravity_bin,
                )
                is None
            )
        return usable_cache[name]

    preferred = ",".join(
        str(rung)
        for rung in models.preferred
        if (effective_driver is None or rung.driver == effective_driver)
        and driver_usable(rung.driver)
    )
    light_preferred = ",".join(
        str(rung)
        for rung in models.light_preferred
        if (effective_driver is None or rung.driver == effective_driver)
        and driver_usable(rung.driver)
    )
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME") or str(Path.home()),
        "REVIEW_BASE_SHA": branch_base_sha,
        "REVIEW_TREE_SHA": reviewed_tree,
        "REVIEW_DIFF_PATH": str(diff_path),
        "REVIEW_PREFERRED": preferred,
        "REVIEW_LIGHT_PREFERRED": light_preferred,
    }
    # The credentials the built-in reviewers authenticate with, and nothing
    # else: the key directory itself also holds the GitHub identity.
    if oauth_token := _claude_oauth_token(cwd):
        env["CLAUDE_CODE_OAUTH_TOKEN"] = oauth_token
    if codex_home := os.environ.get("CODEX_HOME"):
        env["CODEX_HOME"] = codex_home
    return env


def _execute_one_command_specialist(
    *,
    name: str,
    command: tuple[str, ...],
    reviewed_tree: str,
    cwd: Path,
    env: dict[str, str],
    results_dir: Path,
    logs_dir: Path,
) -> bool:
    result_path = results_dir / f"{name}.json"
    stderr_log = logs_dir / f"{name}.stderr.log"
    result_path.unlink(missing_ok=True)
    stderr_log.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="review-command-tree-") as tree_dir:
        try:
            _extract_tree(reviewed_tree, repo=cwd, destination=Path(tree_dir))
        except click.ClickException as exc:
            _record_command_specialist_failure(results_dir, logs_dir, name, str(exc))
            return False
        try:
            with subprocess.Popen(
                list(command),
                cwd=tree_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            ) as proc:
                try:
                    stdout, stderr = proc.communicate(timeout=COMMAND_SPECIALIST_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    _, stderr = proc.communicate()
                    detail = (
                        f"Command specialist timed out after {COMMAND_SPECIALIST_TIMEOUT_SECONDS}s."
                    )
                    if stderr and stderr.strip():
                        detail = f"{detail} {stderr.strip()}"
                    _record_command_specialist_failure(results_dir, logs_dir, name, detail)
                    return False
                except BaseException:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    raise
                returncode = proc.returncode
        except OSError as exc:
            _record_command_specialist_failure(
                results_dir, logs_dir, name, f"Could not launch command specialist: {exc}"
            )
            return False
    if stderr:
        stderr_log.write_text(stderr, encoding="utf-8")
    if returncode != 0:
        if not stderr.strip():
            stderr_log.write_text(f"Command exited with code {returncode}.\n", encoding="utf-8")
        click.echo(f"{name}: exit {returncode} (no result written)", err=True)
        return False
    try:
        extract_result.SpecialistAnswer.model_validate_json(stdout)
    except ValidationError as exc:
        detail = f"Command stdout is not a valid SpecialistAnswer: {exc}"
        if stderr.strip():
            detail = f"{stderr.rstrip()}\n{detail}"
        _record_command_specialist_failure(results_dir, logs_dir, name, detail)
        return False
    result_path.write_text(stdout, encoding="utf-8")
    click.echo(f"{name}: exit 0 -> {result_path}")
    return True


def _run_command_specialists(
    *,
    manifest: local_packet.PacketManifest,
    packet_dir: Path,
    cwd: Path,
    models: ladder.Ladder,
    driver: str | None,
    claude_bin: str,
    codex_bin: str,
    antigravity_bin: str,
) -> int:
    """Execute the packet's command specialists in isolated extracts of the reviewed tree."""

    names = tuple(manifest.command_specialists)
    if not names:
        return 0

    results_dir = packet_dir / manifest.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = packet_dir / "command-logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    def fail_all(message: str) -> int:
        for name in names:
            _record_command_specialist_failure(results_dir, logs_dir, name, message)
        return EXIT_SUBPROCESS_FAILURE

    if os.environ.get("GITHUB_ACTIONS") == "true":
        return fail_all(
            "Command specialists never execute on CI; "
            "run the review locally so CI can restore the cached packet."
        )
    if not manifest.branch_base_sha:
        return fail_all("Cannot run command specialist without branch_base_sha.")
    try:
        specs = {
            spec.name: spec
            for spec in load_repo_config_at(manifest.branch_base_sha, cwd=cwd).command_specialists
        }
    except (ValueError, ValidationError) as exc:
        return fail_all(
            f"Could not load command specialists at {manifest.branch_base_sha[:12]}: {exc}"
        )

    reviewed_tree = manifest.review_tree_sha or manifest.head_sha
    try:
        diff_text = subprocess.run(
            [
                "git",
                "-C",
                str(cwd),
                "diff",
                "--no-ext-diff",
                "--no-color",
                manifest.branch_base_sha,
                reviewed_tree,
            ],
            check=True,
            capture_output=True,
            text=True,
            env=clean_git_env(),
        ).stdout
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(exc)).strip()
        return fail_all(f"Could not build whole-branch diff for command specialists: {detail}")

    failed = False
    tracked_state_before = _tracked_worktree_state(cwd)
    with tempfile.TemporaryDirectory(prefix="review-command-diff-") as diff_dir:
        diff_path = Path(diff_dir) / "branch.diff"
        diff_path.write_text(diff_text, encoding="utf-8")
        env = _command_specialist_env(
            cwd=cwd,
            branch_base_sha=manifest.branch_base_sha,
            reviewed_tree=reviewed_tree,
            diff_path=diff_path,
            models=models,
            driver=driver,
            claude_bin=claude_bin,
            codex_bin=codex_bin,
            antigravity_bin=antigravity_bin,
        )
        for name in names:
            spec = specs.get(name)
            if spec is None:
                _record_command_specialist_failure(
                    results_dir,
                    logs_dir,
                    name,
                    f"Command specialist `{name}` is not declared at {manifest.branch_base_sha[:12]}.",
                )
                failed = True
                continue
            if not _execute_one_command_specialist(
                name=name,
                command=spec.command,
                reviewed_tree=reviewed_tree,
                cwd=cwd,
                env=env,
                results_dir=results_dir,
                logs_dir=logs_dir,
            ):
                failed = True

    if _tracked_worktree_state(cwd) != tracked_state_before:
        for name in names:
            (results_dir / f"{name}.json").unlink(missing_ok=True)
        click.echo(
            "A command specialist modified tracked source files; refusing to trust this review."
        )
        return EXIT_TRUST_VIOLATION
    return EXIT_SUBPROCESS_FAILURE if failed else 0


def _task_has_valid_result(task: ReviewTask, manifest: local_packet.PacketManifest) -> bool:
    """True when :code:`task.result_path` holds a schema-valid answer, including :code:`cannot_review`."""

    if not task.result_path.is_file():
        return False
    try:
        text = task.result_path.read_text()
        if manifest.kind == "specialist":
            extract_result.specialist_answer_model(manifest.review_intent).model_validate_json(text)
        elif manifest.kind == "follow_up":
            follow_up.FollowUpAnswer.model_validate_json(text)
    except (OSError, ValueError):
        return False
    return True


def _run_triage_with_failover(
    *,
    models: ladder.Ladder,
    review_driver: str | None,
    rung: ladder.Rung,
    tried_rungs: set[ladder.Rung],
    manifest: local_packet.PacketManifest,
    packet_dir: Path,
    claude_bin: str,
    codex_bin: str,
    antigravity_bin: str,
    cwd: Path,
) -> tuple[
    local_packet.PacketManifest,
    ladder.Rung | None,
    driver_quota.QuotaBlock | None,
    str,
    str,
    str,
]:
    """Run triage, advancing to the next usable rung when the active driver hits quota."""

    active: ladder.Rung | None = rung
    while active is not None:
        tracked_before = _tracked_worktree_state(cwd)
        manifest = _run_triage_step(
            manifest=manifest,
            rung=active,
            claude_bin=claude_bin,
            codex_bin=codex_bin,
            antigravity_bin=antigravity_bin,
            cwd=cwd,
        )
        quota_block = driver_quota.active_block(active.driver, state_dir=driver_quota.state_dir())
        if _tracked_worktree_state(cwd) != tracked_before:
            if quota_block is not None:
                _exit(EXIT_TRUST_VIOLATION)
            return manifest, active, None, claude_bin, codex_bin, antigravity_bin
        if quota_block is None:
            return manifest, active, None, claude_bin, codex_bin, antigravity_bin
        next_rung, _ = _choose_rung(
            models,
            review_driver,
            claude_bin=claude_bin,
            codex_bin=codex_bin,
            antigravity_bin=antigravity_bin,
            exclude=tried_rungs,
        )
        if next_rung is None:
            return manifest, None, quota_block, claude_bin, codex_bin, antigravity_bin
        click.echo(
            f"Failing over from {active} to {next_rung} after {active.driver} hit provider quota.",
            err=True,
        )
        active = next_rung
        tried_rungs.add(active)
        claude_bin, codex_bin, antigravity_bin = _prepare_driver_bins(
            active.driver,
            claude_bin=claude_bin,
            codex_bin=codex_bin,
            antigravity_bin=antigravity_bin,
        )
        if (packet_dir / "review-triage.json").exists():
            return manifest, active, None, claude_bin, codex_bin, antigravity_bin
    return manifest, None, None, claude_bin, codex_bin, antigravity_bin


def _run_reviewers_with_failover(
    *,
    models: ladder.Ladder,
    review_driver: str | None,
    rung: ladder.Rung,
    tried_rungs: set[ladder.Rung],
    manifest: local_packet.PacketManifest,
    packet_dir: Path,
    claude_bin: str,
    codex_bin: str,
    antigravity_bin: str,
    sequential: bool,
    cwd: Path,
) -> tuple[int, ladder.Rung]:
    """Run reviewers, advancing across the ladder on quota marks to finish only missing tasks."""

    all_tasks = _scripted_review_tasks(manifest, packet_dir)
    pending: list[ReviewTask] | None = None
    active = rung
    while True:
        review_exit = _run_scripted_reviewers(
            rung=active,
            light=models.light_rung(active),
            manifest=manifest,
            packet_dir=packet_dir,
            claude_bin=claude_bin,
            codex_bin=codex_bin,
            antigravity_bin=antigravity_bin,
            sequential=sequential,
            cwd=cwd,
            tasks=pending,
        )
        if review_exit == EXIT_TRUST_VIOLATION:
            return review_exit, active
        if driver_quota.active_block(active.driver, state_dir=driver_quota.state_dir()) is None:
            return review_exit, active
        remaining = [task for task in all_tasks if not _task_has_valid_result(task, manifest)]
        if not remaining:
            return review_exit, active
        next_rung, _ = _choose_rung(
            models,
            review_driver,
            claude_bin=claude_bin,
            codex_bin=codex_bin,
            antigravity_bin=antigravity_bin,
            exclude=tried_rungs,
        )
        if next_rung is None:
            return review_exit, active
        click.echo(
            f"Failing over from {active} to {next_rung} for {len(remaining)} remaining task(s) "
            f"after {active.driver} hit provider quota.",
            err=True,
        )
        active = next_rung
        tried_rungs.add(active)
        claude_bin, codex_bin, antigravity_bin = _prepare_driver_bins(
            active.driver,
            claude_bin=claude_bin,
            codex_bin=codex_bin,
            antigravity_bin=antigravity_bin,
        )
        if any(specialist_of(task.name) != CLARITY for task in remaining):
            _stamp_manifest_rung(manifest, packet_dir, active)
        for task in remaining:
            task.result_path.unlink(missing_ok=True)
        pending = remaining


def _run_scripted_reviewers(
    *,
    rung: ladder.Rung,
    light: ladder.Rung,
    manifest: local_packet.PacketManifest,
    packet_dir: Path,
    claude_bin: str,
    codex_bin: str,
    antigravity_bin: str,
    sequential: bool,
    cwd: Path,
    tasks: Sequence[ReviewTask] | None = None,
) -> int:
    """Run the packet's reviewers on :code:`rung`, and clarity on :code:`light`."""

    if rung.driver == "claude":
        return _run_claude_reviewers(
            manifest=manifest,
            packet_dir=packet_dir,
            claude_bin=claude_bin,
            rung=rung,
            light=light,
            sequential=sequential,
            cwd=cwd,
            tasks=tasks,
        )
    if rung.driver == "antigravity":
        review_exit, observed_model = _run_antigravity_reviewers(
            manifest=manifest,
            packet_dir=packet_dir,
            antigravity_bin=antigravity_bin,
            rung=rung,
            light=light,
            sequential=sequential,
            cwd=cwd,
            preflighted=True,
            tasks=tasks,
        )
        if observed_model and manifest.kind != "none" and manifest.review_driver == "antigravity":
            manifest.review_model = observed_model
            (packet_dir / "manifest.json").write_text(
                manifest.model_dump_json(indent=2, exclude_unset=True)
            )
        return review_exit
    return _run_codex_reviewers(
        manifest=manifest,
        packet_dir=packet_dir,
        codex_bin=codex_bin,
        rung=rung,
        light=light,
        sequential=sequential,
        cwd=cwd,
        tasks=tasks,
    )


def _run_codex_reviewers(
    *,
    packet_dir: Path,
    manifest: local_packet.PacketManifest,
    codex_bin: str,
    rung: ladder.Rung,
    light: ladder.Rung,
    sequential: bool,
    cwd: Path,
    tasks: Sequence[ReviewTask] | None = None,
) -> int:
    kind = manifest.kind
    resolved_tasks = (
        list(tasks) if tasks is not None else _scripted_review_tasks(manifest, packet_dir)
    )
    if os.environ.get("HARNESS_AGENT_DRIVER"):
        # The harness runs only the Codex model it declares. Skipping clarity loses its
        # model-judged findings; the wh-clauses repo policy still gates the patterned ones.
        resolved_tasks = [task for task in resolved_tasks if specialist_of(task.name) != CLARITY]
    if not resolved_tasks:
        click.echo("No Codex reviewer needed for this review.")
        return 0
    packet_dir = Path(manifest.output_dir)
    logs_dir = packet_dir / "codex-logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    tracked_state_before = _tracked_worktree_state(cwd)
    click.echo(
        f"Running {len(resolved_tasks)} Codex reviewer(s)"
        f"{' sequentially' if sequential else ' in parallel'} for {kind} review."
    )
    with _reviewer_read_root(manifest, repo=cwd) as read_root:

        def run(task: ReviewTask) -> ReviewerOutcome:
            task_rung = light if specialist_of(task.name) == CLARITY else rung
            return _run_codex_review_task(
                task,
                codex_bin=codex_bin,
                codex_model=task_rung.model,
                cwd=cwd,
                read_root=read_root,
                logs_dir=logs_dir,
                reasoning_effort=task_rung.effort,
            )

        if sequential:
            results = [run(task) for task in resolved_tasks]
        else:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(len(resolved_tasks), MAX_PARALLEL_REVIEWERS)
            ) as executor:
                results = list(executor.map(run, resolved_tasks))
    _record_outcomes_usage(packet_dir, results)
    failed = [
        result
        for result in results
        if result.exit_code != 0 and specialist_of(result.name) != CLARITY
    ]
    for result in results:
        click.echo(f"{result.name}: exit {result.exit_code} -> {result.result_path}")
    if _tracked_worktree_state(cwd) != tracked_state_before:
        click.echo("A Codex reviewer modified tracked source files; refusing to trust this review.")
        return EXIT_TRUST_VIOLATION
    return EXIT_SUBPROCESS_FAILURE if failed else 0


def _run_claude_reviewers(
    *,
    packet_dir: Path,
    manifest: local_packet.PacketManifest,
    claude_bin: str,
    rung: ladder.Rung,
    light: ladder.Rung,
    sequential: bool,
    cwd: Path,
    tasks: Sequence[ReviewTask] | None = None,
) -> int:
    kind = manifest.kind
    resolved_tasks = (
        list(tasks) if tasks is not None else _scripted_review_tasks(manifest, packet_dir)
    )
    if not resolved_tasks:
        click.echo("No Claude reviewer needed for this review.")
        return 0
    packet_dir = Path(manifest.output_dir)
    logs_dir = packet_dir / "claude-logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    tracked_state_before = _tracked_worktree_state(cwd)
    click.echo(
        f"Running {len(resolved_tasks)} Claude reviewer(s)"
        f"{' sequentially' if sequential else ' in parallel'} for {kind} review."
    )
    with _reviewer_read_root(manifest, repo=cwd) as tree:
        read_root = tree if kind == "specialist" else None

        def run(task: ReviewTask) -> ReviewerOutcome:
            task_rung = light if specialist_of(task.name) == CLARITY else rung
            return _run_claude_review_task(
                task,
                claude_bin=claude_bin,
                claude_model=task_rung.model,
                effort=task_rung.effort,
                cwd=cwd,
                logs_dir=logs_dir,
                read_root=read_root,
            )

        if sequential:
            results = [run(task) for task in resolved_tasks]
        else:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(len(resolved_tasks), MAX_PARALLEL_REVIEWERS)
            ) as executor:
                results = list(executor.map(run, resolved_tasks))
    _record_outcomes_usage(packet_dir, results)
    failed = [
        result
        for result in results
        if result.exit_code != 0 and specialist_of(result.name) != CLARITY
    ]
    for result in results:
        click.echo(f"{result.name}: exit {result.exit_code} -> {result.result_path}")
    if _tracked_worktree_state(cwd) != tracked_state_before:
        click.echo(
            "A Claude reviewer modified tracked source files; refusing to trust this review."
        )
        return EXIT_TRUST_VIOLATION
    return EXIT_SUBPROCESS_FAILURE if failed else 0


def _prepare_antigravity_driver(antigravity_bin: str) -> str:
    try:
        antigravity.require_supported_platform()
        resolved = antigravity.resolve_bin(antigravity_bin)
        antigravity.preflight(resolved)
    except antigravity.AntigravityPreflightError as exc:
        raise click.ClickException(str(exc)) from exc
    return resolved


def _run_antigravity_reviewers(
    *,
    packet_dir: Path,
    manifest: local_packet.PacketManifest,
    antigravity_bin: str,
    rung: ladder.Rung,
    light: ladder.Rung,
    sequential: bool,
    cwd: Path,
    preflighted: bool = False,
    tasks: Sequence[ReviewTask] | None = None,
) -> tuple[int, str | None]:
    kind = manifest.kind
    resolved_tasks = (
        list(tasks) if tasks is not None else _scripted_review_tasks(manifest, packet_dir)
    )
    if not resolved_tasks:
        click.echo("No Antigravity reviewer needed for this review.")
        return 0, None
    if not preflighted:
        antigravity_bin = _prepare_antigravity_driver(antigravity_bin)
    packet_dir = Path(manifest.output_dir)
    logs_dir = packet_dir / "antigravity-logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    tracked_state_before = _tracked_worktree_state(cwd)
    click.echo(
        f"Running {len(resolved_tasks)} Antigravity reviewer(s)"
        f"{' sequentially' if sequential else ' in parallel'} for {kind} review."
    )
    has_tree = kind == "specialist"

    def extract_into(destination: Path) -> None:
        _extract_tree(
            manifest.review_tree_sha or manifest.head_sha,
            repo=cwd,
            destination=destination,
        )

    try:
        with (
            antigravity.ephemeral_home() as home,
            antigravity.wrapper_root(extract_tree=extract_into if has_tree else None) as wrapper,
        ):
            if has_tree:
                antigravity.install_tree_tools(home, wrapper / "tree")

            def run(task: ReviewTask) -> tuple[ReviewerOutcome, str | None]:
                task_rung = light if specialist_of(task.name) == CLARITY else rung
                return _run_antigravity_review_task(
                    task,
                    antigravity_bin=antigravity_bin,
                    model=task_rung.model,
                    effort=task_rung.effort,
                    wrapper_dir=wrapper,
                    home=home,
                    logs_dir=logs_dir,
                    has_tree=has_tree,
                )

            if sequential:
                pairs = [run(task) for task in resolved_tasks]
            else:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(len(resolved_tasks), MAX_PARALLEL_REVIEWERS)
                ) as executor:
                    pairs = list(executor.map(run, resolved_tasks))
    except antigravity.AntigravityPreflightError as exc:
        raise click.ClickException(str(exc)) from exc

    results = [outcome for outcome, _ in pairs]
    _record_outcomes_usage(packet_dir, results)
    observed_model = next(
        (echoed for outcome, echoed in pairs if echoed and specialist_of(outcome.name) != CLARITY),
        next((echoed for _, echoed in pairs if echoed), None),
    )
    failed = [
        result
        for result in results
        if result.exit_code != 0 and specialist_of(result.name) != CLARITY
    ]
    for result in results:
        click.echo(f"{result.name}: exit {result.exit_code} -> {result.result_path}")
    if _tracked_worktree_state(cwd) != tracked_state_before:
        click.echo(
            "An Antigravity reviewer modified tracked source files; refusing to trust this review."
        )
        return EXIT_TRUST_VIOLATION, observed_model
    return (EXIT_SUBPROCESS_FAILURE if failed else 0), observed_model


@contextlib.contextmanager
def _reviewer_read_root(manifest: local_packet.PacketManifest, *, repo: Path) -> Iterator[Path]:
    """A temporary directory holding what a reviewer may read.

    Specialists get the reviewed head's tracked files; every other packet gets
    an empty directory, because its prompt is complete.
    """
    with tempfile.TemporaryDirectory(prefix="review-read-root-") as tree:
        if manifest.kind == "specialist":
            # The reviewed tree, not the head: staged work is reviewed on the
            # commit it will sit on top of, so a read root built from that
            # commit would show the specialist the files as they were before
            # the change it is reviewing.
            _extract_tree(
                manifest.review_tree_sha or manifest.head_sha,
                repo=repo,
                destination=Path(tree),
            )
        yield Path(tree)


def _ignore_mise_config(environment: dict[str, str], read_root: Path) -> dict[str, str]:
    """:code:`environment` with mise told to ignore every config file under :code:`read_root`."""
    ignored = environment.get("MISE_IGNORED_CONFIG_PATHS")
    root = str(read_root.resolve())
    return {
        **environment,
        # Trusting the reviewed tree's mise config would load its tools and environment.
        "MISE_IGNORED_CONFIG_PATHS": os.pathsep.join(filter(None, (ignored, root))),
    }


def _extract_tree(revision: str, *, repo: Path, destination: Path) -> None:
    """Write the tracked files of :code:`revision` to :code:`destination`.

    This directory is everything a Claude specialist can read. The checkout
    itself also holds :code:`.env*` files, :code:`.git/config` credentials and other
    ignored state that untrusted PR text could ask the reviewer to quote.
    """
    archive = subprocess.Popen(
        ["git", "archive", revision], cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    stdout, stderr = archive.communicate()
    if archive.returncode != 0:
        raise click.ClickException(
            f"git archive {revision} failed: {stderr.decode(errors='replace').strip()}"
        )
    with tarfile.open(fileobj=io.BytesIO(stdout)) as tar:
        tar.extractall(destination, filter="data")


def _tracked_worktree_state(repo: Path) -> tuple[str, str]:
    return (
        _git_output(["-C", str(repo), "diff", "--binary", "--full-index"]),
        _git_output(["-C", str(repo), "diff", "--cached", "--binary", "--full-index"]),
    )


def _write_no_candidates_triage_audit(packet_dir: Path) -> None:
    audit = triage_module.TriageAudit(
        candidates=[],
        engaged=[],
        skipped=[],
        reasons={},
        model_invoked=False,
        reason="all planned specialists are fixed without triage; no model call needed",
    )
    (packet_dir / "review-triage.json").write_text(
        audit.model_dump_json(indent=2, exclude_unset=True)
    )


def _run_triage_step(
    *,
    manifest: local_packet.PacketManifest,
    rung: ladder.Rung,
    claude_bin: str,
    codex_bin: str,
    cwd: Path,
    antigravity_bin: str = "agy",
) -> local_packet.PacketManifest:
    """Run a single triage subprocess and apply the result to :code:`manifest`.

    Returns the manifest the caller should hand to the reviewer dispatcher.
    On any failure the original manifest is returned so the run falls back
    to the unfiltered specialist set — triage is a token-saving
    optimization, not a precondition for review.
    """

    packet_dir = Path(manifest.output_dir)
    if manifest.kind != "specialist":
        click.echo("triage skipped: packet kind is not specialist.")
        return manifest

    context = local_packet.ReviewContext.model_validate_json(
        (packet_dir / "review-context.json").read_text()
    )
    decision = ReviewDecisionRecord.model_validate_json(
        (packet_dir / "review-decision.json").read_text()
    )
    pr_payload_path = packet_dir / "pr-payload.json"
    pr_payload: local_packet.PrPayload | None = None
    if pr_payload_path.exists():
        pr_payload = local_packet.PrPayload.model_validate_json(pr_payload_path.read_text())
    candidates = triage_module.candidates(decision)
    if not candidates:
        (packet_dir / "triage-result.json").unlink(missing_ok=True)
        _write_no_candidates_triage_audit(packet_dir)
        click.echo("triage skipped: no specialist candidates.")
        return manifest

    # write_packet clears these on every rebuild, so the only stale copies
    # reachable here belong to an earlier triage over the SAME packet. Clear
    # them anyway: the "did the subprocess write a result?" check below would
    # otherwise accept a previous attempt's answer for this run.
    triage_prompt = packet_dir / "triage-prompt.md"
    triage_result = packet_dir / "triage-result.json"
    triage_audit = packet_dir / "review-triage.json"
    for stale in (triage_result, triage_audit):
        if stale.exists():
            stale.unlink()
    triage_prompt.write_text(
        triage_module.build_triage_prompt(
            context=context,
            pr_payload=pr_payload,
            candidates=candidates,
            rules=prompt_module.repository_rules(
                context.head_sha, pr_payload.diff if pr_payload else ""
            ),
        )
    )

    review_driver = rung.driver
    logs_dir = packet_dir / f"{review_driver}-logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    task = ReviewTask(
        name="triage",
        prompt_path=triage_prompt,
        result_path=triage_result,
        schema=json.dumps(triage_module.TriageAnswer.model_json_schema()),
    )
    click.echo(f"Running 1 {review_driver} triage step.")
    # Snapshot worktree state around the triage subprocess. Triage runs
    # with the same sandbox as reviewers, so it can edit tracked files;
    # the reviewer dispatcher's snapshot runs AFTER triage and would
    # silently baseline any triage edits as expected state.
    tracked_state_before = _tracked_worktree_state(cwd)
    if review_driver == "claude":
        result = _run_claude_review_task(
            task,
            claude_bin=claude_bin,
            claude_model=rung.model,
            effort=rung.effort,
            cwd=cwd,
            logs_dir=logs_dir,
        )
    elif review_driver == "antigravity":
        try:
            with antigravity.ephemeral_home() as home, antigravity.wrapper_root() as wrapper:
                result, _ = _run_antigravity_review_task(
                    task,
                    antigravity_bin=antigravity_bin,
                    model=rung.model,
                    effort=rung.effort,
                    wrapper_dir=wrapper,
                    home=home,
                    logs_dir=logs_dir,
                    has_tree=False,
                )
        except antigravity.AntigravityPreflightError as exc:
            raise click.ClickException(str(exc)) from exc
    else:
        with tempfile.TemporaryDirectory(prefix="review-read-root-") as empty:
            result = _run_codex_review_task(
                task,
                codex_bin=codex_bin,
                codex_model=rung.model,
                cwd=cwd,
                read_root=Path(empty),
                logs_dir=logs_dir,
                reasoning_effort=rung.effort,
            )
    _record_outcomes_usage(packet_dir, (result,))
    if _tracked_worktree_state(cwd) != tracked_state_before:
        click.echo(
            "Triage subprocess modified tracked source files; "
            "falling back to unfiltered specialist set."
        )
        return manifest
    if result.exit_code != 0:
        click.echo(
            f"triage subprocess failed (exit {result.exit_code}); "
            "falling back to unfiltered specialist set."
        )
        return manifest
    if not triage_result.exists():
        click.echo(
            "triage subprocess succeeded but wrote no result file; "
            "falling back to unfiltered specialist set."
        )
        return manifest

    try:
        parsed = triage_module.parse_triage_result(
            triage_result.read_text(),
            expected=candidates,
        )
    except triage_module.TriageParseError as exc:
        click.echo(f"triage response could not be parsed ({exc}); falling back.")
        return manifest

    updated = triage_module.apply_triage(decision=decision, triage=parsed)
    audit = updated.triage
    if audit is None:
        click.echo("triage produced no audit payload; falling back.")
        return manifest
    # Record which driver made this coverage decision. Triage is an LLM call
    # run with review_driver, and the driver is out of the cache key, so the
    # engaged/skipped set in this audit is driver-dependent — surface which
    # driver produced it rather than leaving the choice unattributed.
    audit.driver = review_driver
    if not audit.engaged:
        # Triage had candidates to decide on and engaged none. Fall back loud to
        # the unfiltered set even when fixed specialists would still run, because
        # an all-skipped candidate verdict is more often a triage misfire than a
        # real signal to skip every candidate.
        triage_audit.write_text(audit.model_dump_json(indent=2, exclude_unset=True))
        click.echo("triage engaged no specialists; falling back to unfiltered specialist set.")
        return manifest

    triage_audit.write_text(audit.model_dump_json(indent=2, exclude_unset=True))
    (packet_dir / "review-decision.json").write_text(
        updated.model_dump_json(indent=2, exclude_unset=True)
    )

    engaged = set(updated.specialists)
    engaged_paths = [
        path for path in manifest.prompt_paths if specialist_of(Path(path).stem) in engaged
    ]
    new_manifest = manifest.model_copy(update={"prompt_paths": engaged_paths})
    (packet_dir / "manifest.json").write_text(
        new_manifest.model_dump_json(indent=2, exclude_unset=True)
    )
    click.echo(f"triage engaged={list(audit.engaged)} skipped={list(audit.skipped)}")
    return new_manifest


def _scripted_review_tasks(
    manifest: local_packet.PacketManifest, packet_dir: Path
) -> list[ReviewTask]:
    """Resolve task paths from the manifest, prepending :code:`packet_dir` when
    stored paths are relative. Manifests store paths relative to packet_dir
    so cached outputs survive cross-machine restoration; :code:`packet_dir / abs`
    returns :code:`abs` so older absolute-path manifests still work."""
    kind = manifest.kind
    results_dir = packet_dir / manifest.results_dir
    prompt_paths = [packet_dir / path for path in manifest.prompt_paths]
    if kind == "specialist":
        answer_model = extract_result.specialist_answer_model(manifest.review_intent)
        schema = json.dumps(answer_model.model_json_schema())
        return [
            ReviewTask(
                name=prompt_path.stem,
                prompt_path=prompt_path,
                result_path=results_dir / f"{prompt_path.stem}.json",
                schema=schema,
            )
            for prompt_path in prompt_paths
        ]
    if kind == "follow_up" and prompt_paths:
        return [
            ReviewTask(
                name="follow-up",
                prompt_path=prompt_paths[0],
                result_path=results_dir / "follow-up.json",
                schema=json.dumps(follow_up.FollowUpAnswer.model_json_schema()),
            )
        ]
    return []


def _discard_stale_task_logs(logs_dir: Path, name: str) -> None:
    """Drop this task's logs from any earlier pass over the same packet dir.

    :code:`.review/run` is reused run over run, so a previous pass's last-message
    would otherwise be read as this pass's diagnosis. All drivers' directories
    are cleared, not just the active one: the driver is cache-neutral, so the
    same packet dir legitimately sees passes from different drivers, and the log
    reader checks Codex's last-message first. Scoped to the one task, because
    triage and the reviewers share a directory within a run.
    """

    packet_dir = logs_dir.parent
    for driver_logs in ("codex-logs", "claude-logs", "antigravity-logs"):
        for suffix in ("last-message.md", "stdout.log", "stderr.log"):
            (packet_dir / driver_logs / f"{name}.{suffix}").unlink(missing_ok=True)


def _empty_result_reason(result_path: Path, reason_paths: tuple[Path, ...]) -> str | None:
    """Why a reviewer that exited 0 still left no usable result, or :data:`None`.

    A driver can refuse the work and exit 0 — a missing vendored binary, a
    denied sandbox. Left to aggregation that reads as a
    :code:`changes-requested` verdict over an empty packet, so catch it here,
    where the driver's own explanation is still at hand.
    """

    if result_path.exists() and result_path.read_text().strip():
        return None
    for path in reason_paths:
        excerpt = local_validate.reviewer_log_excerpt(path)
        if excerpt:
            return excerpt
    return "reviewer exited 0 but wrote no result and gave no reason"


@contextlib.contextmanager
def _codex_reviewer_home() -> Iterator[Path]:
    """A Codex home holding only the user's credentials and config.

    Codex prepends the AGENTS.md in its home to every session, and no setting
    turns that off. That file is one person's working instructions, not the
    repository's, and can send a reviewer after files its sandbox cannot read.
    """

    user_home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    scratch = tempfile.TemporaryDirectory(prefix="review-codex-home-")
    home = Path(scratch.name)
    try:
        for name in ("auth.json", "config.toml"):
            if (user_home / name).exists():
                # Linked, not copied: a token refresh rotates the refresh token,
                # and a copy would leave the user's own login holding a spent one.
                (home / name).symlink_to(user_home / name)
        yield home
    finally:
        try:
            scratch.cleanup()
        except OSError as exc:
            with suppress(OSError):
                click.echo(
                    f"Warning: could not clean up Codex reviewer home {home}: {exc}", err=True
                )


def _prepare_driver_bins(
    review_driver: str,
    *,
    claude_bin: str,
    codex_bin: str,
    antigravity_bin: str,
) -> tuple[str, str, str]:
    if review_driver == "antigravity":
        return claude_bin, codex_bin, _prepare_antigravity_driver(antigravity_bin)
    claude_bin, codex_bin = _driver_bins(review_driver, claude_bin=claude_bin, codex_bin=codex_bin)
    return claude_bin, codex_bin, antigravity_bin


def _driver_bins(review_driver: str, *, claude_bin: str, codex_bin: str) -> tuple[str, str]:
    """:code:`claude_bin` and :code:`codex_bin`, with the one this review launches pinned."""

    if review_driver == "claude":
        return _pinned_driver_bin(claude_bin), codex_bin
    # A harness driver runs in Codex's place, so Codex never launches.
    if os.environ.get("HARNESS_AGENT_DRIVER"):
        return claude_bin, codex_bin
    return claude_bin, _pinned_driver_bin(codex_bin)


def _pinned_driver_bin(bin_name: str) -> str:
    """The absolute path of :code:`bin_name` at this package's pin, unless it is one already."""

    if Path(bin_name).is_absolute():
        return bin_name
    package_root = Path(__file__).resolve().parents[2]
    if (package_root / "mise.toml").is_file():
        # Asked here, in the checkout that trusts the pin: on PATH, a mise shim
        # would resolve in the reviewer's read root, whose config mise refuses.
        command = ["mise", "-C", str(package_root), "which", bin_name]
        try:
            return subprocess.run(
                command, check=True, capture_output=True, text=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            detail = getattr(exc, "stderr", None) or exc
            raise click.ClickException(f"`{shlex.join(command)}` failed: {detail}") from exc

    # Wheel installs (for example via uvx) ship no mise.toml beside the package.
    # A shim must never be returned: it resolves in the reviewer's read root,
    # whose config mise refuses as untrusted.
    shim_dirs: set[Path] = set()
    mise = shutil.which("mise")
    if mise:
        # A neutral cwd, so no project config decides what mise resolves.
        with tempfile.TemporaryDirectory(prefix="review-driver-mise-") as mise_cwd:
            resolved = subprocess.run(
                [mise, "which", bin_name], cwd=mise_cwd, check=False, capture_output=True, text=True
            )
            if resolved.returncode == 0 and resolved.stdout.strip():
                return resolved.stdout.strip()
            doctor = subprocess.run(
                [mise, "doctor", "--json"],
                cwd=mise_cwd,
                check=False,
                capture_output=True,
                text=True,
            )
        try:
            dirs = json.loads(doctor.stdout)["dirs"]
        except (ValueError, KeyError, TypeError) as exc:
            raise click.ClickException(
                f"`mise doctor --json` did not report mise's shim directories: {doctor.stderr or exc}"
            ) from exc
        shim_dirs = {
            Path(dirs[key]).resolve() for key in ("shims", "system_shims") if dirs.get(key)
        }
    search_path = os.pathsep.join(
        entry
        for entry in os.environ.get("PATH", "").split(os.pathsep)
        if entry and Path(entry).resolve() not in shim_dirs
    )
    found = shutil.which(bin_name, path=search_path)
    if found:
        return found
    if shim_dirs and shutil.which(bin_name):
        raise click.ClickException(
            f"Only a mise shim provides `{bin_name}` and no mise config activates it; "
            f"install `{bin_name}` outside mise or pass its absolute path."
        )
    raise click.ClickException(f"Could not locate `{bin_name}` on PATH or via mise.")


@functools.cache
def _codex_executable_dir(codex_bin: str) -> str | None:
    """The directory of the native binary :code:`codex_bin` runs as, or :data:`None`."""

    # Asked of Codex, not resolved on PATH: npm's codex is a launcher.
    try:
        try:
            output = subprocess.check_output(
                [codex_bin, "doctor", "--json"], text=True, stderr=subprocess.DEVNULL, timeout=60
            )
        except subprocess.CalledProcessError as failed:
            # A failing check elsewhere, such as the network, still reports the install.
            output = failed.output
        report = json.loads(output)
        return str(Path(report["checks"]["installation"]["details"]["current executable"]).parent)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        click.echo(
            f"`{codex_bin} doctor --json` did not name Codex's binary ({exc!r}); "
            "on Linux a reviewer's shell commands may fail to start",
            err=True,
        )
        return None


def _run_codex_review_task(
    task: ReviewTask,
    *,
    codex_bin: str,
    codex_model: str,
    cwd: Path,
    read_root: Path,
    logs_dir: Path,
    reasoning_effort: str | None = None,
) -> ReviewerOutcome:
    """Run one Codex reviewer that may read files under :code:`read_root` and nothing else."""
    driver_bin = os.environ.get("HARNESS_AGENT_DRIVER")
    effective_model = (
        (os.environ.get("HARNESS_CODEX_MODEL") or codex_model) if driver_bin else codex_model
    )
    effective_effort = (
        (os.environ.get("HARNESS_CODEX_EFFORT") or reasoning_effort or "low")
        if driver_bin
        else reasoning_effort
    )
    if (
        stopped := _stopped_by_quota(
            task,
            driver="codex",
            model=effective_model,
            effort=effective_effort,
            logs_dir=logs_dir,
        )
    ) is not None:
        return stopped
    name = task.name
    prompt_path = task.prompt_path
    result_path = task.result_path
    # Absolute: Codex resolves the path against its own working directory, the read root.
    last_message_path = (logs_dir / f"{name}.last-message.md").resolve()
    schema_path = (logs_dir / f"{name}.schema.json").resolve()
    schema_path.write_text(task.schema)
    _discard_stale_task_logs(logs_dir, name)
    click.echo(f"[{name}] reviewer started", err=False)
    _start = _time.monotonic()
    prompt = _inline_task_prompt(name=name, prompt_path=prompt_path)
    isolation = contextlib.ExitStack()
    environment: dict[str, str] | None = None
    harness_operation = os.environ.get("HARNESS_MODEL_OPERATION_ID")
    if harness_operation and not driver_bin:
        raise click.ClickException(
            "Harness-declared review model work requires HARNESS_AGENT_DRIVER"
        )
    if driver_bin:
        required_environment = {
            key: os.environ.get(key)
            for key in (
                "HARNESS_MODEL_OPERATION_ID",
                "HARNESS_MODEL_AUTHORITY_SHA256",
                "HARNESS_MODEL_USAGE_MANIFEST",
                "HARNESS_MODEL_MAX_SESSIONS",
                "HARNESS_MODEL_MAX_TOTAL_TOKENS",
                "HARNESS_CODEX_MODEL",
            )
        }
        missing = [key for key, value in required_environment.items() if not value]
        if missing:
            raise click.ClickException(
                "Harness review driver is missing " + ", ".join(sorted(missing))
            )
        driver_environment = cast("dict[str, str]", required_environment)
        model = driver_environment["HARNESS_CODEX_MODEL"]
        effective_model = model
        session_operation = f"{harness_operation}:{name}:{os.getpid()}"
        artifacts_dir = logs_dir / f"{name}.driver-{os.getpid()}"
        request_path = logs_dir / f"{name}.driver-request-{os.getpid()}.json"
        request = {
            "schema": "harness.repository_model_request",
            "version": 3,
            "session_operation_id": session_operation,
            "command_operation_id": harness_operation,
            "authority_sha256": driver_environment["HARNESS_MODEL_AUTHORITY_SHA256"],
            "cwd": str(cwd),
            "prompt_path": str(prompt_path),
            "result_path": str(result_path),
            "artifacts_dir": str(artifacts_dir),
            "last_message_path": str(last_message_path),
            "usage_manifest": driver_environment["HARNESS_MODEL_USAGE_MANIFEST"],
            "title": f"Repository review · {name}",
            "role": "review-triage" if name == "triage" else "review-specialist",
            "input": prompt,
            "output_schema": json.loads(task.schema),
            "model_profile": {
                "model": model,
                "effort": (os.environ.get("HARNESS_CODEX_EFFORT") or reasoning_effort or "low"),
                "service_tier": os.environ.get("HARNESS_CODEX_SERVICE_TIER", "default"),
                "sandbox": "read-only",
                "project_doc_max_bytes": 0,
            },
            "budget": {
                "max_sessions": int(driver_environment["HARNESS_MODEL_MAX_SESSIONS"]),
                "max_total_tokens": int(driver_environment["HARNESS_MODEL_MAX_TOTAL_TOKENS"]),
                "max_tool_starts": 0,
            },
        }
        request_path.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n")
        command = [driver_bin, "--request", str(request_path)]
        subprocess_input = None
    else:
        # A named permission profile, not --sandbox: the built-in sandbox modes
        # restrict writes only and leave the whole disk readable. This profile
        # reads system binaries and the read root, and writes nothing; Codex
        # itself writes the last message. macOS still lets any sandbox read /tmp.
        # On Linux the sandbox starts every shell command through Codex's own
        # binary, which :minimal omits when it is installed under the home
        # directory; without that grant no command starts.
        readable = '":minimal"="read", ":workspace_roots"={"."="read"}'
        executable_dir = _codex_executable_dir(codex_bin)
        if executable_dir:
            readable += f', {json.dumps(executable_dir)}="read"'
        command = [
            codex_bin,
            "exec",
            "--cd",
            str(read_root),
            "--skip-git-repo-check",
            # Codex reports its token split only in its NDJSON event stream;
            # --output-last-message still writes the final structured answer.
            "--json",
            "-c",
            'default_permissions="review"',
            "-c",
            f"permissions.review.filesystem={{{readable}}}",
            "-c",
            'web_search="disabled"',
            "-c",
            'shell_environment_policy.inherit="core"',
            "--output-schema",
            str(schema_path),
            "--output-last-message",
            str(last_message_path),
        ]
        if reasoning_effort:
            command.extend(["-c", f"model_reasoning_effort={reasoning_effort}"])
        command.extend(["--model", codex_model])
        # A fresh home would install enabled plugins from the linked config.
        command.extend(["--disable", "plugins", "-"])
        subprocess_input = prompt
        environment = _ignore_mise_config(
            {**os.environ, "CODEX_HOME": str(isolation.enter_context(_codex_reviewer_home()))},
            read_root,
        )
    with isolation:
        try:
            completed = subprocess.run(
                command,
                input=subprocess_input,
                text=True,
                capture_output=True,
                cwd=cwd if driver_bin else read_root,
                env=environment,
                check=False,
            )
        except OSError as exc:
            (logs_dir / f"{name}.stdout.log").write_text("")
            (logs_dir / f"{name}.stderr.log").write_text(f"Failed to launch Codex reviewer: {exc}")
            _elapsed = _time.monotonic() - _start
            click.echo(f"[{name}] reviewer failed to launch ({_elapsed:.1f}s)", err=False)
            return ReviewerOutcome(
                name=name,
                exit_code=EXIT_SUBPROCESS_FAILURE,
                result_path=result_path,
                usage=run_artifact.CallUsage(
                    driver="codex",
                    model=effective_model,
                    effort=effective_effort,
                    tokens=run_artifact.TokenUsage(input=None, output=None, cache_read=None),
                    cost_usd=None,
                    duration_s=round(_elapsed, 3),
                    quota_block=False,
                ),
            )
        (logs_dir / f"{name}.stdout.log").write_text(completed.stdout)
        (logs_dir / f"{name}.stderr.log").write_text(completed.stderr)
        if not driver_bin and completed.returncode == 0 and last_message_path.exists():
            message = last_message_path.read_text()
            # The schema binds the model's answer. A run Codex could not complete
            # leaves Codex's own account here instead, which is no result.
            try:
                json.loads(message)
            except json.JSONDecodeError:
                pass
            else:
                result_path.write_text(message)
    _elapsed = _time.monotonic() - _start
    click.echo(f"[{name}] reviewer done (exit {completed.returncode}, {_elapsed:.1f}s)", err=False)
    tokens, cost_usd = _codex_usage(completed.stdout)
    return _reviewer_outcome(
        name=name,
        returncode=completed.returncode,
        result_path=result_path,
        # stdout trails the two the reviewer uses to explain itself, so the
        # quoted excerpt is unchanged; it is here because a driver's refusal
        # is not guaranteed to pick a stream.
        reason_paths=(
            last_message_path,
            logs_dir / f"{name}.stderr.log",
            logs_dir / f"{name}.stdout.log",
        ),
        driver="codex",
        model=effective_model,
        effort=effective_effort,
        tokens=tokens,
        cost_usd=cost_usd,
        duration_s=_elapsed,
    )


def _stopped_by_quota(
    task: ReviewTask,
    *,
    driver: str,
    model: str,
    effort: str | None,
    logs_dir: Path,
) -> ReviewerOutcome | None:
    """The outcome of a task whose driver is already out of quota, or :data:`None` to launch it.

    A driver can run out mid-run, so each task reads the mark as it launches.
    A stopped task ends as one that hit the quota itself: no result, and the
    provider's own line on stderr, where validation quotes it.
    """

    block = driver_quota.active_block(driver, state_dir=driver_quota.state_dir())
    if block is None:
        return None
    _discard_stale_task_logs(logs_dir, task.name)
    (logs_dir / f"{task.name}.stderr.log").write_text(block.reported)
    click.echo(f"[{task.name}] not launched: {driver} is out of provider quota", err=True)
    return ReviewerOutcome(
        name=task.name,
        exit_code=EXIT_SUBPROCESS_FAILURE,
        result_path=task.result_path,
        usage=run_artifact.CallUsage(
            driver=driver,
            model=model,
            effort=effort,
            tokens=run_artifact.TokenUsage(input=None, output=None, cache_read=None),
            cost_usd=None,
            duration_s=0.0,
            quota_block=True,
        ),
    )


def _reviewer_outcome(
    *,
    name: str,
    returncode: int,
    result_path: Path,
    reason_paths: tuple[Path, ...],
    driver: str,
    model: str,
    effort: str | None,
    tokens: run_artifact.TokenUsage,
    cost_usd: float | None,
    duration_s: float,
) -> ReviewerOutcome:
    exit_code = returncode
    if returncode == 0:
        reason = _empty_result_reason(result_path, reason_paths)
        if reason is not None:
            click.echo(f"[{name}] reviewer produced no result: {reason}", err=True)
            exit_code = EXIT_SUBPROCESS_FAILURE
    quota_block = False
    if exit_code != 0:
        # Only a reviewer that failed can have hit its quota. A reviewer that
        # answered may have been reading code about quotas, and must never
        # take its own driver out of commission.
        quota_block = _note_driver_quota(driver, reason_paths)
    return ReviewerOutcome(
        name=name,
        exit_code=exit_code,
        result_path=result_path,
        usage=run_artifact.CallUsage(
            driver=driver,
            model=model,
            effort=effort,
            tokens=tokens,
            cost_usd=cost_usd,
            duration_s=round(duration_s, 3),
            quota_block=quota_block,
        ),
    )


def _run_claude_review_task(
    task: ReviewTask,
    *,
    claude_bin: str,
    claude_model: str,
    cwd: Path,
    logs_dir: Path,
    read_root: Path | None = None,
    effort: str | None = None,
) -> ReviewerOutcome:
    """Run one Claude reviewer; with :code:`read_root` it may read files under it and nothing else.

    Without :code:`read_root` the reviewer has no tools and answers from its prompt.
    """
    if (
        stopped := _stopped_by_quota(
            task,
            driver="claude",
            model=claude_model,
            effort=effort,
            logs_dir=logs_dir,
        )
    ) is not None:
        return stopped
    name = task.name
    prompt_path = task.prompt_path
    result_path = task.result_path
    repo_cwd = cwd
    if read_root is None:
        tools = ["--tools", ""]
    else:
        # dontAsk refuses every call that would need approval, and a read
        # outside the working directory is one. Running out of turns exits
        # non-zero with no result, which validation reports.
        tools = [
            "--tools",
            "Read,Glob,Grep",
            "--permission-mode",
            "dontAsk",
            "--max-turns",
            str(_READING_REVIEWER_MAX_TURNS),
        ]
        cwd = read_root
    command = [
        claude_bin,
        *tools,
        "--no-session-persistence",
        # No setting source at all. The working directory is PR-controlled, and
        # its .claude/settings.json can declare hooks that run shell commands
        # with the review job's tokens. The user source carries one person's
        # CLAUDE.md, whose instructions can push an answer off its contract.
        "--setting-sources",
        "",
        # No --mcp-config accompanies this, so the reviewer loads no MCP server
        # at all. Without it the child reads the project's .mcp.json and starts
        # every server there, whose startup shells out to the repo's env loader
        # and resolves each 1Password reference in .env.local.
        "--strict-mcp-config",
    ]
    command.extend(["--model", claude_model])
    if effort:
        command.extend(["--effort", effort])
    command.extend(["--output-format", "json", "--json-schema", task.schema, "-p"])
    prompt = _claude_task_prompt(name=name, prompt_path=prompt_path)
    _discard_stale_task_logs(logs_dir, name)
    click.echo(f"[{name}] reviewer started", err=False)
    _start = _time.monotonic()
    # Auto memory is one person's notes, and no setting source turns it off.
    environment = {**os.environ, "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}
    if read_root is not None:
        environment = _ignore_mise_config(environment, read_root)
    oauth_token = _claude_oauth_token(repo_cwd)
    if oauth_token:
        environment["CLAUDE_CODE_OAUTH_TOKEN"] = oauth_token
        # -p always prefers an API key, which bills per call.
        environment.pop("ANTHROPIC_API_KEY", None)
    try:
        attempts = _claude_answer(command, prompt, cwd=cwd, env=environment, name=name)
    except OSError as exc:
        (logs_dir / f"{name}.stdout.log").write_text("")
        (logs_dir / f"{name}.stderr.log").write_text(f"Failed to launch Claude reviewer: {exc}")
        _elapsed = _time.monotonic() - _start
        click.echo(f"[{name}] reviewer failed to launch ({_elapsed:.1f}s)", err=False)
        return ReviewerOutcome(
            name=name,
            exit_code=EXIT_SUBPROCESS_FAILURE,
            result_path=result_path,
            usage=run_artifact.CallUsage(
                driver="claude",
                model=claude_model,
                effort=effort,
                tokens=run_artifact.TokenUsage(input=None, output=None, cache_read=None),
                cost_usd=None,
                duration_s=round(_elapsed, 3),
                quota_block=False,
            ),
        )
    completed = attempts[-1]
    (logs_dir / f"{name}.stdout.log").write_text(completed.stdout)
    (logs_dir / f"{name}.stderr.log").write_text(completed.stderr)
    # Only write a result the reviewer actually produced. Leaving the file
    # absent puts a run with no answer on the same missing-result path as
    # Codex, where the driver's own reason is quoted.
    answer = _claude_structured_output(completed.stdout)
    if completed.returncode == 0 and answer is not None:
        result_path.write_text(json.dumps(answer, indent=2))
    _elapsed = _time.monotonic() - _start
    click.echo(f"[{name}] reviewer done (exit {completed.returncode}, {_elapsed:.1f}s)", err=False)
    observed_model, tokens, cost_usd = _claude_usage(attempts, default_model=claude_model)
    return _reviewer_outcome(
        name=name,
        returncode=completed.returncode,
        result_path=result_path,
        reason_paths=(
            logs_dir / f"{name}.stderr.log",
            logs_dir / f"{name}.stdout.log",
        ),
        driver="claude",
        model=observed_model,
        effort=effort,
        tokens=tokens,
        cost_usd=cost_usd,
        duration_s=_elapsed,
    )


def _run_antigravity_review_task(
    task: ReviewTask,
    *,
    antigravity_bin: str,
    model: str,
    effort: str | None,
    wrapper_dir: Path,
    home: Path,
    logs_dir: Path,
    has_tree: bool,
) -> tuple[ReviewerOutcome, str | None]:
    """Run one confined :code:`agy` reviewer inside *wrapper_dir*."""

    if (
        stopped := _stopped_by_quota(
            task,
            driver="antigravity",
            model=model,
            effort=effort,
            logs_dir=logs_dir,
        )
    ) is not None:
        return stopped, None
    name = task.name
    prompt_path = task.prompt_path
    result_path = task.result_path
    last_message_path = (logs_dir / f"{name}.last-message.md").resolve()
    schema_path = (logs_dir / f"{name}.schema.json").resolve()
    schema_path.write_text(task.schema)
    _discard_stale_task_logs(logs_dir, name)
    prompt = antigravity.task_prompt(name=name, prompt_path=prompt_path, has_tree=has_tree)
    command = antigravity.build_command(
        agy_bin=antigravity_bin,
        schema_path=schema_path,
        model=model,
        effort=effort,
    )
    click.echo(f"[{name}] reviewer started", err=False)
    _start = _time.monotonic()

    def _log_denied_retry(actions: tuple[str, ...], attempt: int) -> None:
        click.echo(
            f"[{name}] reviewer hit denied tool(s) ({', '.join(actions)}); "
            f"continuing session (attempt {attempt}/{antigravity.MAX_DENIED_TOOL_CONTINUATIONS})",
            err=True,
        )

    try:
        session = antigravity.run_review_session(
            command,
            prompt=prompt,
            cwd=wrapper_dir,
            home=home,
            has_tree=has_tree,
            on_denied_retry=_log_denied_retry,
        )
    except OSError as exc:
        (logs_dir / f"{name}.stdout.log").write_text("")
        (logs_dir / f"{name}.stderr.log").write_text(
            f"Failed to launch Antigravity reviewer: {exc}"
        )
        _elapsed = _time.monotonic() - _start
        click.echo(f"[{name}] reviewer failed to launch ({_elapsed:.1f}s)", err=False)
        return (
            ReviewerOutcome(
                name=name,
                exit_code=EXIT_SUBPROCESS_FAILURE,
                result_path=result_path,
                usage=run_artifact.CallUsage(
                    driver="antigravity",
                    model=model,
                    effort=effort,
                    tokens=run_artifact.TokenUsage(input=None, output=None, cache_read=None),
                    cost_usd=None,
                    duration_s=round(_elapsed, 3),
                    quota_block=False,
                ),
            ),
            None,
        )
    (logs_dir / f"{name}.stdout.log").write_text(session.stdout)
    (logs_dir / f"{name}.stderr.log").write_text(session.stderr)
    parsed = session.output
    if session.returncode == 0 and parsed.structured_output is not None:
        result_path.write_text(json.dumps(parsed.structured_output, indent=2))
    else:
        reason = parsed.error or parsed.response
        if reason:
            last_message_path.write_text(reason)
        elif session.returncode == 0 and parsed.denied_actions:
            actions = ", ".join(parsed.denied_actions)
            last_message_path.write_text(
                "Antigravity exited 0 with no structured_output after denied tool call(s): "
                f"{actions}."
            )
        elif session.returncode == 0:
            last_message_path.write_text(
                "Antigravity exited 0 with no structured_output in its terminal result event."
            )
    _elapsed = _time.monotonic() - _start
    click.echo(f"[{name}] reviewer done (exit {session.returncode}, {_elapsed:.1f}s)", err=False)
    outcome = _reviewer_outcome(
        name=name,
        returncode=session.returncode,
        result_path=result_path,
        reason_paths=(
            last_message_path,
            logs_dir / f"{name}.stderr.log",
            logs_dir / f"{name}.stdout.log",
        ),
        driver="antigravity",
        model=parsed.model or model,
        effort=effort,
        tokens=run_artifact.TokenUsage(
            input=parsed.input_tokens,
            output=parsed.output_tokens,
            cache_read=parsed.cache_read_tokens,
        ),
        cost_usd=parsed.cost_usd,
        duration_s=_elapsed,
    )
    return outcome, parsed.model


# An architecture review of a few hundred lines runs to tens of turns; hitting
# the cap ends the review with no verdict.
_READING_REVIEWER_MAX_TURNS = 60

# Clarity adds a reviewer per changed file, so a large change would otherwise
# start dozens of agent processes at once.
MAX_PARALLEL_REVIEWERS = 12


def _claude_structured_output(stdout: str) -> object | None:
    """The schema-valid answer in :code:`claude -p --output-format json` output, or :data:`None`.

    A run that ends without one, such as on a tool call the driver cannot
    serve (#4720), has no :code:`structured_output` field.
    """
    try:
        envelope = json.loads(stdout)
    except json.JSONDecodeError:
        return None
    return envelope.get("structured_output") if isinstance(envelope, dict) else None


_NO_RESULT_REMINDER = (
    "\n\nYour previous attempt ended before producing the result the prompt asks "
    "for. Answer now, in the result contract.\n"
)


def _record_outcomes_usage(packet_dir: Path, outcomes: Sequence[ReviewerOutcome]) -> None:
    run_artifact.record_usage(packet_dir, {outcome.name: outcome.usage for outcome in outcomes})


def _optional_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _optional_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    return None


def _add_optional_int(total: int | None, value: int | None) -> int | None:
    if value is None:
        return total
    return value if total is None else total + value


def _add_optional_float(total: float | None, value: float | None) -> float | None:
    if value is None:
        return total
    return value if total is None else total + value


def _claude_usage(
    attempts: Sequence[subprocess.CompletedProcess[str]], *, default_model: str
) -> tuple[str, run_artifact.TokenUsage, float | None]:
    model = default_model
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cost_usd: float | None = None
    for attempt in attempts:
        try:
            envelope = json.loads(attempt.stdout)
        except json.JSONDecodeError:
            continue
        if not isinstance(envelope, dict):
            continue
        observed_model = envelope.get("model")
        if isinstance(observed_model, str) and observed_model:
            model = observed_model
        raw_usage = envelope.get("usage")
        if isinstance(raw_usage, dict):
            input_tokens = _add_optional_int(
                input_tokens, _optional_int(raw_usage.get("input_tokens"))
            )
            output_tokens = _add_optional_int(
                output_tokens, _optional_int(raw_usage.get("output_tokens"))
            )
            cache_read_tokens = _add_optional_int(
                cache_read_tokens, _optional_int(raw_usage.get("cache_read_input_tokens"))
            )
        attempt_cost = _optional_float(envelope.get("total_cost_usd"))
        if attempt_cost is None:
            attempt_cost = _optional_float(envelope.get("cost_usd"))
        cost_usd = _add_optional_float(cost_usd, attempt_cost)
    return (
        model,
        run_artifact.TokenUsage(
            input=input_tokens,
            output=output_tokens,
            cache_read=cache_read_tokens,
        ),
        round(cost_usd, 6) if cost_usd is not None else None,
    )


def _codex_usage(stdout: str) -> tuple[run_artifact.TokenUsage, float | None]:
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cost_usd: float | None = None
    for line in stdout.splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("type") != "turn.completed":
            continue
        raw_usage = event.get("usage")
        if isinstance(raw_usage, dict):
            input_tokens = _add_optional_int(
                input_tokens, _optional_int(raw_usage.get("input_tokens"))
            )
            output_tokens = _add_optional_int(
                output_tokens, _optional_int(raw_usage.get("output_tokens"))
            )
            cached = _optional_int(raw_usage.get("cached_input_tokens"))
            if cached is None:
                cached = _optional_int(raw_usage.get("cache_read_input_tokens"))
            cache_read_tokens = _add_optional_int(cache_read_tokens, cached)
        turn_cost = _optional_float(event.get("total_cost_usd"))
        if turn_cost is None:
            turn_cost = _optional_float(event.get("cost_usd"))
        cost_usd = _add_optional_float(cost_usd, turn_cost)
    return (
        run_artifact.TokenUsage(
            input=input_tokens,
            output=output_tokens,
            cache_read=cache_read_tokens,
        ),
        round(cost_usd, 6) if cost_usd is not None else None,
    )


def _claude_answer(
    command: list[str], prompt: str, *, cwd: Path, env: dict[str, str], name: str
) -> tuple[subprocess.CompletedProcess[str], ...]:
    """Run the reviewer, and once more if it ended cleanly with no result and quota left."""
    completed = subprocess.run(
        command, input=prompt, text=True, capture_output=True, cwd=cwd, env=env, check=False
    )
    if completed.returncode != 0 or _claude_structured_output(completed.stdout) is not None:
        return (completed,)
    if driver_quota.active_block("claude", state_dir=driver_quota.state_dir()) is not None:
        return (completed,)
    click.echo(f"[{name}] reviewer stopped before a result; retrying once", err=True)
    retried = subprocess.run(
        command,
        input=prompt + _NO_RESULT_REMINDER,
        text=True,
        capture_output=True,
        cwd=cwd,
        env=env,
        check=False,
    )
    return (completed, retried)


def _inline_task_prompt(*, name: str, prompt_path: Path) -> str:
    prompt = prompt_path.read_text()
    return f"""You are the {name} reviewer for a repo-owned local review.

The complete review prompt is included below. Follow it exactly and do not attempt
to write files. Answer with the JSON object its result contract asks for.

{prompt}
"""


def _claude_task_prompt(*, name: str, prompt_path: Path) -> str:
    prompt = prompt_path.read_text()
    return f"""You are the {name} reviewer for a repo-owned local review.

The review prompt is included below. Follow it exactly and do not attempt to write
files. Answer with the JSON object its result contract asks for.

<review-prompt>
{prompt}
</review-prompt>
"""


@main.group()
def triage() -> None:
    """Decide which specialist reviewers to engage on a packet's diff.

    The packet's classification step picks every specialist for first and
    escalated reviews. Triage narrows that set with a single cheap model
    call before reviewers fan out, on the principle that engagement is a
    semantic question and crude path-based proxies miss the high-value
    catches.
    """


@triage.command("prompt")
@click.option(
    "--packet-dir",
    type=click.Path(path_type=Path),
    required=True,
    help="Review run directory produced by local packet or scripted local-review.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Where to write the triage prompt (defaults to <packet-dir>/triage-prompt.md).",
)
def triage_prompt(*, packet_dir: Path, output: Path | None) -> None:
    """Build the triage prompt for a packet and write it to disk."""

    context = local_packet.ReviewContext.model_validate_json(
        (packet_dir / "review-context.json").read_text()
    )
    decision = ReviewDecisionRecord.model_validate_json(
        (packet_dir / "review-decision.json").read_text()
    )
    pr_payload_path = packet_dir / "pr-payload.json"
    pr_payload: local_packet.PrPayload | None = None
    if pr_payload_path.exists():
        pr_payload = local_packet.PrPayload.model_validate_json(pr_payload_path.read_text())
    candidates = triage_module.candidates(decision)
    rendered = triage_module.build_triage_prompt(
        context=context,
        pr_payload=pr_payload,
        candidates=candidates,
        rules=prompt_module.repository_rules(
            context.head_sha, pr_payload.diff if pr_payload else ""
        ),
    )
    target = output or packet_dir / "triage-prompt.md"
    target.write_text(rendered)
    click.echo(str(target))


@triage.command("apply")
@click.option(
    "--packet-dir",
    type=click.Path(path_type=Path),
    required=True,
    help="Review run directory produced by local packet or scripted local-review.",
)
@click.option(
    "--result",
    "result_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Triage response file (defaults to <packet-dir>/triage-result.json).",
)
def triage_apply(*, packet_dir: Path, result_path: Path | None) -> None:
    """Apply a triage response to a packet: filter specialists, write audit."""

    manifest_path = packet_dir / "manifest.json"
    manifest = local_packet.PacketManifest.model_validate_json(manifest_path.read_text())
    if manifest.kind != "specialist":
        # Follow-up and no-review packets do not fan out specialists, so
        # triage is structurally inapplicable. Exit cleanly so callers can
        # wire triage unconditionally without branching on packet kind.
        click.echo(f"triage is a no-op for kind={manifest.kind!r}")
        return

    decision_path = packet_dir / "review-decision.json"
    decision = ReviewDecisionRecord.model_validate_json(decision_path.read_text())
    candidates = triage_module.candidates(decision)
    if not candidates:
        _write_no_candidates_triage_audit(packet_dir)
        click.echo("triage skipped: no specialist candidates.")
        return
    response = (result_path or packet_dir / "triage-result.json").read_text()
    parsed = triage_module.parse_triage_result(response, expected=candidates)

    updated = triage_module.apply_triage(decision=decision, triage=parsed)
    audit = updated.triage
    if audit is None:
        raise click.ClickException("triage application produced no audit payload")

    (packet_dir / "review-triage.json").write_text(
        audit.model_dump_json(indent=2, exclude_unset=True)
    )
    if not audit.engaged:
        click.echo("triage engaged no specialists; falling back to unfiltered specialist set.")
        return
    decision_path.write_text(updated.model_dump_json(indent=2, exclude_unset=True))

    engaged = set(updated.specialists)
    manifest.prompt_paths = [
        path for path in manifest.prompt_paths if specialist_of(Path(path).stem) in engaged
    ]
    manifest_path.write_text(manifest.model_dump_json(indent=2, exclude_unset=True))
    click.echo(f"engaged={list(audit.engaged)} skipped={list(audit.skipped)}")


@main.group()
def render() -> None:
    """Render review reports to local or remote surfaces."""


@render.command("markdown")
@click.option(
    "--packet-dir",
    type=click.Path(path_type=Path),
    required=True,
    help="Review run directory produced by local packet or scripted local-review.",
)
def render_markdown(*, packet_dir: Path) -> None:
    """Render a local review packet as Markdown."""

    click.echo(str(local_summary.summarize_packet(packet_dir).markdown).rstrip())


@render.command("github-pr")
@click.option(
    "--packet-dir",
    type=click.Path(path_type=Path),
    required=True,
    help="Review run directory produced by local packet or scripted local-review.",
)
def render_github_pr(*, packet_dir: Path) -> None:
    """Render a local review packet to the GitHub PR surface."""

    try:
        summary = local_summary.post_summary(packet_dir, ledger_root=_ledger_root())
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"Rendered local review to GitHub PR for {summary.repo}#{summary.pr_number} "
        f"at {summary.head_sha}"
    )


@main.group()
def breadcrumb() -> None:
    """Publish small PR-visible review workflow breadcrumbs."""


@breadcrumb.command("remote-skip")
@click.option("--repo", required=True)
@click.option("--pr", "pr_number", required=True, type=int)
@click.option("--head", "head_sha", required=True)
@click.option("--reason", required=True)
def breadcrumb_remote_skip(
    *,
    repo: str,
    pr_number: int,
    head_sha: str,
    reason: str,
) -> None:
    """Post why the remote review skipped a current-head run."""

    result = breadcrumbs.post_remote_skip_record(
        repo=repo,
        pr_number=pr_number,
        head_sha=head_sha,
        reason=reason,
    )
    payload = {key: value for key, value in asdict(result).items() if value is not None}
    click.echo(json.dumps(payload, indent=2, sort_keys=True))


def _prefetch_pr_payload(
    *, repo: str, pr_number: int, head_sha: str, diff: str | None = None
) -> local_packet.PrPayload:
    rest = json.loads(run_gh(["api", f"repos/{repo}/pulls/{pr_number}"]))
    # The packet keeps the field names gh pr view gave it; readers of a
    # pr-payload.json already written depend on them.
    pr = follow_up.PrSummary(
        title=rest["title"],
        body=rest.get("body") or "",
        baseRefName=rest["base"]["ref"],
        headRefName=rest["head"]["ref"],
        baseRefOid=rest["base"]["sha"],
        headRefOid=rest["head"]["sha"],
    )
    return local_packet.PrPayload(
        pr=pr,
        pr_number=pr_number,
        head_sha=head_sha,
        diff=follow_up._pr_diff(pr_number, repo, pr) if diff is None else diff,
    )


def _resolve_branch_review_target(*, repo: str, base_ref: str) -> ReviewTarget:
    branch = _git_output(["branch", "--show-current"]).strip()
    if not branch:
        raise click.ClickException("Could not resolve current branch for local review.")
    pr = _current_branch_pr(repo=repo, branch=branch)
    if pr is not None:
        state = str(pr.get("state") or "")
        number = pr.get("number")
        if state == "OPEN" and number is not None:
            return PrTarget(
                pr_number=int(str(number)),
                head_sha=str(pr.get("head_sha") or ""),
                base_ref=base_ref,
            )
        if state in {"MERGED", "CLOSED"}:
            raise click.ClickException(
                f"Current branch `{branch}` is attached to {state.lower()} PR #{number}; "
                "create a fresh branch from current main before running local review."
            )
    base_sha = _git_output(["merge-base", base_ref, "HEAD"]).strip()
    if not base_sha:
        raise click.ClickException(f"Could not resolve merge-base for {base_ref} and HEAD.")
    return BranchTarget(
        branch=branch,
        target_id=f"branch-{_safe_target_part(branch)}-{_safe_target_part(base_sha[:12])}",
        base_sha=base_sha,
    )


def _unstaged_tracked_changes() -> list[str]:
    """Tracked paths whose worktree content differs from the index.

    A review covers the index, so an edit left unstaged is content the packet
    does not attest to while sitting in the same files it does. Refusing names
    the one action that makes the two agree.
    """

    return [line for line in _git_output(["diff", "--name-only"]).splitlines() if line]


def _reviewed_tree(tree_sha_arg: str | None) -> str:
    """The tree this pass reviews, or a refusal naming what to do about it.

    One place answers it for every caller shape, because the two refusals
    belong to the same question. The files on disk have to match the index,
    and a caller naming a tree has to name that one.
    """

    unstaged_paths = _unstaged_tracked_changes()
    if unstaged_paths:
        preview = ", ".join(unstaged_paths[:5])
        suffix = "" if len(unstaged_paths) <= 5 else f", and {len(unstaged_paths) - 5} more"
        raise click.ClickException(
            "A review covers the index, which is the tree a commit records. Stage the "
            f"changes you want reviewed. Unstaged tracked paths: {preview}{suffix}"
        )
    reviewed_tree = _index_tree_sha()
    if tree_sha_arg is not None and tree_sha_arg != reviewed_tree:
        raise click.ClickException(
            "The index does not describe --tree; refusing to review a tree nothing here "
            f"carries. index={reviewed_tree[:12]} --tree={tree_sha_arg[:12]}."
        )
    return reviewed_tree


def _index_tree_sha() -> str:
    """The tree the index describes, which is the tree a commit would record.

    :code:`git write-tree` writes that tree object and prints its id, leaving
    the index alone. With nothing staged it is :code:`HEAD^{tree}`, so review
    of a committed head and review of staged work reach one key by one path.
    An index with unmerged entries has no tree, and git says so.
    """

    try:
        return follow_up.run_git(["write-tree"]).strip()
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or exc
        raise click.ClickException(
            f"Could not write the index as a tree, so there is nothing to review: {detail}"
        ) from exc


def _current_branch_pr(*, repo: str, branch: str) -> dict[str, object] | None:
    """The branch's open PR, else its newest; :code:`gh pr view <branch>` chose the same."""
    owner = repo.split("/", 1)[0]
    try:
        pulls = json.loads(
            run_gh(
                [
                    "api",
                    "--method",
                    "GET",
                    f"repos/{repo}/pulls",
                    "-f",
                    "state=all",
                    "-f",
                    f"head={owner}:{branch}",
                ]
            )
        )
    except (subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        raise click.ClickException(
            "Could not determine whether the current branch has a PR; refusing to "
            f"fall back to branch-only review. {getattr(exc, 'stderr', '') or exc}"
        ) from exc
    if not pulls:
        return None
    pr = next((pull for pull in pulls if pull["state"] == "open"), pulls[0])
    state = "OPEN" if pr["state"] == "open" else "MERGED" if pr.get("merged_at") else "CLOSED"
    return {"number": pr["number"], "state": state, "head_sha": pr["head"]["sha"]}


def _safe_target_part(value: object) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in str(value)) or "unknown"


def _review_target_label(repo: str, target: ReviewTarget) -> str:
    if isinstance(target, PrTarget):
        return f"{repo}#{target.pr_number}"
    return f"{repo} branch `{target.branch}`"


def _pr_head_sha(repo: str, pr_number: int) -> str:
    head = run_gh(["api", f"repos/{repo}/pulls/{pr_number}", "--jq", ".head.sha"]).strip()
    if not head:
        raise click.ClickException(f"Could not resolve head SHA for {repo}#{pr_number}")
    return head


def _repo_parts(repo: str, *, repo_owner: str, repo_name: str) -> tuple[str, str]:
    if repo_owner and repo_name:
        return repo_owner, repo_name
    if "/" not in repo:
        raise click.ClickException("--repo must be OWNER/NAME when owner/name are omitted")
    owner, name = repo.split("/", 1)
    return repo_owner or owner, repo_name or name


@main.group()
def prompt() -> None:
    """Generate model prompts."""


@prompt.command("specialist")
@click.option("--context", "context_path", required=True, type=click.Path(path_type=Path))
@click.option("--specialist", required=True)
@click.option("--pr-payload", type=click.Path(path_type=Path), default=None)
@click.option("--output", required=True, type=click.Path(path_type=Path))
def prompt_specialist(
    *,
    context_path: Path,
    specialist: str,
    pr_payload: Path | None,
    output: Path,
) -> None:
    context = local_packet.ReviewContext.model_validate_json(context_path.read_text())
    payload: local_packet.PrPayload | None = None
    if pr_payload and pr_payload.exists():
        payload = local_packet.PrPayload.model_validate_json(pr_payload.read_text())
    rules = prompt_module.repository_rules(context.head_sha, payload.diff if payload else "")
    output.write_text(prompt_module.specialist_prompt(context, specialist, payload, rules))


@main.group("follow-up")
def follow_up_group() -> None:
    """Prepare, run, and publish bounded follow-up reviews."""


@follow_up_group.command("plan")
@click.option("--context", "context_path", required=True, type=click.Path(path_type=Path))
@click.option("--output", required=True, type=click.Path(path_type=Path))
def follow_up_plan(*, context_path: Path, output: Path) -> None:
    follow_up.plan_context(
        local_packet.ReviewContext.model_validate_json(context_path.read_text()), output
    )


@follow_up_group.command("prepare")
@click.option("--context", "context_path", required=True, type=click.Path(path_type=Path))
@click.option("--output", required=True, type=click.Path(path_type=Path))
def follow_up_prepare(*, context_path: Path, output: Path) -> None:
    follow_up.prepare_context(
        local_packet.ReviewContext.model_validate_json(context_path.read_text()), output
    )


@follow_up_group.command("prompt")
@click.option("--context", "context_path", required=True, type=click.Path(path_type=Path))
@click.option(
    "--follow-up-context",
    "follow_up_context_path",
    required=True,
    type=click.Path(path_type=Path),
)
@click.option("--output", required=True, type=click.Path(path_type=Path))
def follow_up_prompt(
    *,
    context_path: Path,
    follow_up_context_path: Path,
    output: Path,
) -> None:
    context = local_packet.ReviewContext.model_validate_json(context_path.read_text())
    diff = follow_up.FollowUpContext.model_validate_json(follow_up_context_path.read_text()).diff
    rules = prompt_module.repository_rules(context.head_sha, diff)
    output.write_text(follow_up.build_prompt(context, follow_up_context_path, rules))


@follow_up_group.command("post")
@click.option("--context", "context_path", required=True, type=click.Path(path_type=Path))
@click.option(
    "--follow-up-context",
    "follow_up_context_path",
    required=True,
    type=click.Path(path_type=Path),
)
@click.option("--result", "result_path", required=True, type=click.Path(path_type=Path))
def follow_up_post(
    *,
    context_path: Path,
    follow_up_context_path: Path,
    result_path: Path,
) -> None:
    follow_up.post_follow_up(
        local_packet.ReviewContext.model_validate_json(context_path.read_text()),
        follow_up_context_path,
        result_path,
    )


@main.group()
def required() -> None:
    """Evaluate required review state."""


@required.command("evaluate")
@click.option("--repo", required=True)
@click.option("--pr", "pr_number", required=True)
@click.option("--head", "head_sha", required=True)
@click.option("--timeout-seconds", type=int, default=1200)
@click.option("--poll-seconds", type=int, default=30)
def required_evaluate(
    *,
    repo: str,
    pr_number: str,
    head_sha: str,
    timeout_seconds: int,
    poll_seconds: int,
) -> None:
    # The gate prints its own reason as it decides. Its rejection gets a code of
    # its own rather than borrowing 1, which would give that code a second
    # meaning the contract could not state.
    if required_module.gate(
        repository=repo,
        pr_number=pr_number,
        head_sha=head_sha,
        timeout_seconds=timeout_seconds,
        poll_seconds=poll_seconds,
        max_consecutive_errors=3,
    ):
        _exit(EXIT_GATE_UNSATISFIED)


@main.command("antigravity-qualify")
@click.option(
    "--version",
    "agy_version",
    default=antigravity.TESTED_AGY_VERSION,
    show_default=True,
    help="Target agy version to qualify via mise.",
)
@click.option(
    "--antigravity-bin",
    default="agy",
    show_default=True,
    help="Absolute path to agy; default resolves agy@--version via mise.",
)
def antigravity_qualify_command(*, agy_version: str, antigravity_bin: str) -> None:
    """Run canary confinement checks against a candidate :code:`agy` release.

    The checks run on the first antigravity rung of the model ladder's :code:`preferred` list.
    """

    rung = next((rung for rung in _load_ladder().preferred if rung.driver == "antigravity"), None)
    if rung is None:
        raise click.ClickException("The model ladder has no antigravity rung to qualify.")
    try:
        resolved_bin, results, verdict = antigravity_qualify.qualify(
            version=agy_version,
            agy_bin=antigravity_bin,
            model=rung.model,
            effort=rung.effort,
            on_progress=click.echo,
        )
    except antigravity.AntigravityPreflightError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        antigravity_qualify.format_report(
            version=agy_version,
            resolved_bin=resolved_bin,
            results=results,
            verdict=verdict,
        )
    )
    if not verdict.passed:
        _exit(1)


def _context_payload(
    *,
    repo: str,
    repo_owner: str,
    repo_name: str,
    pr_number: int | None,
    head_sha: str,
    decision: ReviewDecisionRecord,
    target_id: str | None = None,
    target_type: str | None = None,
    branch: str | None = None,
    base_sha: str | None = None,
    branch_base_sha: str | None = None,
    review_tree_sha: str | None = None,
) -> local_packet.ReviewContext:
    return local_packet.ReviewContext(
        repo=repo,
        repo_owner=repo_owner,
        repo_name=repo_name,
        pr_number=pr_number,
        target_id=target_id,
        target_type=target_type or ("pr" if pr_number is not None else None),
        branch=branch,
        base_sha=base_sha,
        # The merge base this pass was taken against, which `base_sha` stops
        # being as soon as a convergence pass anchors on what was reviewed
        # before. The next pass compares it to decide whether that anchor still
        # bounds the branch's own work.
        branch_base_sha=branch_base_sha,
        review_tree_sha=review_tree_sha,
        head_sha=head_sha,
        mode=decision.mode,
        review_intent=decision.review_intent,
        reason=decision.reason,
        specialists=decision.specialists,
        decision=decision,
    )


def _write_github_outputs(path: Path | None, decision: ReviewDecisionRecord) -> None:
    output_path = path or (
        Path(os.environ["GITHUB_OUTPUT"]) if os.environ.get("GITHUB_OUTPUT") else None
    )
    if output_path is None:
        return
    reason = decision.reason.replace("\r", " ").replace("\n", " ")
    with output_path.open("a") as fh:
        fh.write(f"mode={decision.mode}\n")
        fh.write(f"specialists={json.dumps(decision.specialists)}\n")
        fh.write(f"reason={reason}\n")


if __name__ == "__main__":
    main()
