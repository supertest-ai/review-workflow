from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from conftest import recorded_finding, review_decision
from pytest_git_guard import GitSandboxFactory
from review_workflow import classify, planning
from review_workflow.classify import ReviewChangedFile, ReviewCommit
from review_workflow.routing import LocalConvergenceRouting
from review_workflow.run_artifact import DismissedFinding, LedgerEntry

_CLI_PATH = "packages/review-workflow/src/review_workflow/cli.py"
_RUNTIME_FINDING = recorded_finding("runtime", _CLI_PATH, 366, title="Rejected code remains")
_LEGACY_FINDING = recorded_finding("legacy-reviewer", _CLI_PATH, 370, title="Old reviewer name")


def _failed_run(*findings: NormalizedFinding) -> LedgerEntry:
    return LedgerEntry(
        run_id="failed-run",
        completed_at="2026-05-19T08:00:00+00:00",
        head_sha="old123",
        verdict="changes-requested",
        status="complete",
        valid=False,
        findings=findings,
    )


if TYPE_CHECKING:
    from pathlib import Path

    from review_workflow.extract_result import NormalizedFinding


def test_failed_artifact_is_context_not_no_review_baseline() -> None:
    artifact = _failed_run(_RUNTIME_FINDING, _LEGACY_FINDING)

    plan = planning.plan_local_review_from_artifact(
        artifact=artifact,
        reviewed_oid="new123",
        diff_loader=lambda base, head: (
            (ReviewChangedFile("docs/example.md", "modified", additions=1),),
            (ReviewCommit("new123", "docs: clarify", "2026-05-19T09:00:00Z"),),
        ),
        routing_loader=lambda: LocalConvergenceRouting(),
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
    )

    assert plan is not None
    assert plan.review_base_sha == "old123"
    assert plan.decision.mode == "escalated"
    assert plan.decision.review_intent == "implementation-convergence"
    assert plan.decision.specialists == ["runtime", "delta", "clarity"]
    assert plan.decision.escalation_trigger is None
    prior = plan.decision.prior_review_context
    assert prior is not None
    assert prior.findings[0].id == _RUNTIME_FINDING.id


def test_failed_artifact_preserves_full_review_escape_hatch_and_adds_delta_owner() -> None:
    delta_finding = recorded_finding("delta", _CLI_PATH, 366, title="New bug in delta")
    artifact = _failed_run(_RUNTIME_FINDING, delta_finding)

    routing = LocalConvergenceRouting(full_specialists=("security", "runtime", "tests"))
    plan = planning.plan_local_review_from_artifact(
        artifact=artifact,
        reviewed_oid="new123",
        diff_loader=lambda base, head: (
            (),
            (ReviewCommit("new123", "fix: address review", "2026-05-19T09:00:00Z"),),
        ),
        routing_loader=lambda: routing,
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        compare_capped=True,
    )

    assert plan is not None
    assert plan.decision.mode == "escalated"
    assert plan.decision.escalation_trigger == "compare_capped"
    assert plan.decision.specialists == [*routing.full_specialists, "delta"]
    prior = plan.decision.prior_review_context
    assert prior is not None
    assert prior.findings[0].id == _RUNTIME_FINDING.id


def test_failed_artifact_includes_declined_blocking_owners_and_excludes_clarity_and_command() -> (
    None
):
    declined_security = recorded_finding("security", _CLI_PATH, 10, title="Declined blocker")
    clarity_blocker = recorded_finding("clarity--cli-py", _CLI_PATH, 20, title="Prose rule break")
    command_blocker = recorded_finding("system-map", _CLI_PATH, 30, title="Gate failed")
    advisory_economy = recorded_finding("economy", _CLI_PATH, 40, severity="low", title="Nit")
    advisory_economy.blocking = False
    artifact = LedgerEntry(
        run_id="failed-run",
        completed_at="2026-05-19T08:00:00+00:00",
        head_sha="old123",
        verdict="changes-requested",
        status="complete",
        valid=False,
        findings=(declined_security, clarity_blocker, command_blocker, advisory_economy),
        dispositions=(
            DismissedFinding(
                id=declined_security.id,
                finding=declined_security,
                rationale="Caller validates input.",
            ),
        ),
    )

    plan = planning.plan_local_review_from_artifact(
        artifact=artifact,
        reviewed_oid="new123",
        diff_loader=lambda base, head: (
            (ReviewChangedFile("docs/example.md", "modified", additions=1),),
            (ReviewCommit("new123", "docs: clarify", "2026-05-19T09:00:00Z"),),
        ),
        routing_loader=lambda: LocalConvergenceRouting(),
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
    )

    assert plan is not None
    assert plan.decision.specialists == ["security", "delta", "clarity"]


def test_light_tier_re_review_keeps_light_pair_and_owners_without_delta() -> None:
    light = LocalConvergenceRouting(
        full_specialists=("security", "compliance"),
        governance_tier="light",
    )
    plan = planning.plan_local_review_from_artifact(
        artifact=_failed_run(_RUNTIME_FINDING),
        reviewed_oid="new123",
        diff_loader=lambda base, head: (
            (ReviewChangedFile("apps/site/try/index.html", "modified", additions=1),),
            (ReviewCommit("new123", "fix: update copy", "2026-05-19T09:00:00Z"),),
        ),
        routing_loader=lambda: light,
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
    )

    assert plan is not None
    assert plan.decision.specialists == ["runtime", "security", "compliance"]
    assert "delta" not in plan.decision.specialists


def test_failed_artifact_falls_back_to_canonical_specialists_when_config_is_invalid() -> None:
    artifact = _failed_run(_LEGACY_FINDING)

    plan = planning.plan_local_review_from_artifact(
        artifact=artifact,
        reviewed_oid="new123",
        diff_loader=lambda base, head: (
            (ReviewChangedFile("docs/example.md", "modified", additions=1),),
            (ReviewCommit("new123", "docs: clarify", "2026-05-19T09:00:00Z"),),
        ),
        routing_loader=lambda: LocalConvergenceRouting(
            full_specialists=("legacy-reviewer",),
        ),
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
    )

    assert plan is not None
    specialists = plan.decision.specialists
    # The config named nobody the workflow knows how to run. Dropping those
    # names must not leave an empty roster, which would silence the review.
    assert "legacy-reviewer" not in specialists
    assert specialists


def _approved_artifact(head_sha: str = "prior123") -> LedgerEntry:
    return LedgerEntry(
        run_id="approved-run",
        completed_at="2026-05-19T08:00:00+00:00",
        head_sha=head_sha,
        verdict="approve",
        status="complete",
        valid=True,
    )


def test_an_orphaned_baseline_falls_back_to_a_full_review() -> None:
    """The artifact names the head it reviewed, which a rebase or amend can
    orphan. Diffing against a commit this history no longer contains compares
    against something nobody is shipping, so the resolver declining must mean
    a full review rather than a delta from a ghost."""
    plan = planning.plan_local_review_from_artifact(
        artifact=_approved_artifact(),
        reviewed_oid="new123",
        diff_loader=lambda base, head: pytest.fail(
            f"diffed against an unvalidated baseline: {base}..{head}"
        ),
        routing_loader=lambda: LocalConvergenceRouting(),
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        anchor_resolver=lambda _candidate: None,
    )

    assert plan is None


def test_a_rebased_baseline_converges_against_its_patch_equivalent() -> None:
    """When the resolver recovers the rebased counterpart, convergence runs
    against that commit — the whole point of keeping the review across a
    rebase instead of starting over."""
    seen: list[tuple[str, str]] = []

    def diff_loader(
        base: str, head: str
    ) -> tuple[tuple[ReviewChangedFile, ...], tuple[ReviewCommit, ...]]:
        seen.append((base, head))
        return (
            (ReviewChangedFile("docs/example.md", "modified", additions=1),),
            (ReviewCommit("new123", "docs: clarify", "2026-05-19T09:00:00Z"),),
        )

    plan = planning.plan_local_review_from_artifact(
        artifact=_approved_artifact(),
        reviewed_oid="new123",
        diff_loader=diff_loader,
        routing_loader=lambda: LocalConvergenceRouting(),
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        anchor_resolver=lambda candidate: (
            classify.ReviewAnchor(sha="rebased1", in_history=True, established_by_replay=True)
            if candidate == "prior123"
            else None
        ),
    )

    assert plan is not None
    assert plan.review_base_sha == "rebased1"
    assert seen == [("rebased1", "new123")]


def test_a_resolver_returning_the_head_itself_is_not_a_baseline() -> None:
    """Recovering to the current head would make base == head, an empty diff
    that reads as "nothing changed since the last review" and lets a stale
    approval stand over unreviewed code."""
    plan = planning.plan_local_review_from_artifact(
        artifact=_approved_artifact(),
        reviewed_oid="new123",
        diff_loader=lambda base, head: pytest.fail("empty diff was treated as a baseline"),
        routing_loader=lambda: LocalConvergenceRouting(),
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        anchor_resolver=lambda _candidate: classify.ReviewAnchor(
            sha="new123", in_history=True, established_by_replay=False
        ),
    )

    assert plan is None


def test_amended_head_plans_a_delta_review_end_to_end(tmp_path: Path, monkeypatch) -> None:
    """The resolver, the diff range and the planner have to agree.

    Each is right alone and the branch still restarts if they disagree: the
    resolver hands back a commit this history does not contain, and a symmetric
    diff against it resolves to the merge base and reports the whole branch.
    This pins the three together on a real amended history.

    The subject is mechanical on purpose. An amend keeps it, so it is also the
    subject of the amended commit, and it reaches the shortcut that answers
    :code:`no_review` when every message looks like formatting. Only the resolver
    marking this anchor as out of history — and the planner forwarding that —
    stops a behavioural delta being waved through on it, and asserting that
    here makes a break in either one fail.
    """
    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")
    from review_workflow import cli

    repo = git_sandbox_factory.create("amend-plan-end-to-end")
    repo.write("README.md", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "feature")
    repo.write("untouched.py", "kept = 1\n")
    repo.write("amended.py", "value = 1\n")
    reviewed_head = repo.commit("style: ruff format the files")
    repo.write("amended.py", "value = 2\n")
    repo.run("add", "-u")
    repo.run("commit", "--amend", "--no-edit")
    amended_head = repo.run("rev-parse", "HEAD").stdout.strip()
    monkeypatch.chdir(repo.path)

    branch_point = repo.run("rev-parse", "HEAD~1").stdout.strip()
    plan = planning.plan_local_review_from_artifact(
        artifact=_approved_artifact(reviewed_head),
        reviewed_oid=amended_head,
        diff_loader=lambda anchor, reviewed: cli._load_local_diff(
            anchor, reviewed, head_sha=amended_head, commits_from=anchor
        ),
        routing_loader=lambda: LocalConvergenceRouting(),
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity="2026-09-07T08:00:00+00:00",
        # The production resolver, so this pins what the CLI actually wires.
        anchor_resolver=lambda candidate: cli._resolve_local_anchor(
            candidate=candidate,
            prior=_approved_artifact(reviewed_head),
            base_sha=branch_point,
            head_sha=amended_head,
            reviewed_oid=amended_head,
            on_no_baseline=lambda reason: None,
        ),
    )

    assert plan is not None
    # The amended head is reviewed against what was actually reviewed before,
    # not against the branch point.
    assert plan.review_base_sha == reviewed_head
    changed, _ = cli._load_local_diff(
        reviewed_head, amended_head, head_sha=amended_head, commits_from=reviewed_head
    )
    assert [f.filename for f in changed] == ["amended.py"]
    # Convergence, not discovery: without the anchor the planner returns None
    # and the caller reviews the branch from its base as a first review.
    assert plan.decision.review_intent == "implementation-convergence"
    # The retained mechanical subject does not buy the amend a free pass.
    assert plan.decision.mode != "no_review"


def test_a_pure_rebase_keeps_its_verdict_instead_of_restarting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rebasing an approved branch changes its base, not what it ships.

    The replay proves every commit on the branch reproduces what was reviewed,
    which makes the anchor the head itself. Reading that as "no delta to
    compute" and rediscovering the whole branch is the restart this exists to
    prevent — there is nothing on it a reviewer has not read.
    """
    from review_workflow import cli

    git_sandbox_factory = GitSandboxFactory(tmp_path / "git-sandboxes")

    repo = git_sandbox_factory.create("pure-rebase-keeps-verdict")
    repo.write("README.md", "base\n")
    repo.commit("base")

    repo.run("switch", "-c", "reviewed")
    repo.write("one.py", "one = 1\n")
    repo.commit("feat: one")
    repo.write("two.py", "two = 1\n")
    reviewed_head = repo.commit("feat: two")

    repo.run("switch", "main")
    repo.write("upstream.txt", "upstream\n")
    repo.commit("upstream")
    repo.run("switch", "-c", "rebased")
    # More than one commit on purpose: a single-commit branch cannot tell a
    # series walked oldest-first from one walked newest-first.
    repo.run("cherry-pick", f"{reviewed_head}~1")
    repo.run("cherry-pick", reviewed_head)
    rebased_head = repo.run("rev-parse", "HEAD").stdout.strip()
    branch_point = repo.run("rev-parse", "HEAD~2").stdout.strip()
    monkeypatch.chdir(repo.path)

    plan = planning.plan_local_review_from_artifact(
        artifact=_approved_artifact(reviewed_head),
        reviewed_oid=rebased_head,
        diff_loader=lambda anchor, reviewed: cli._load_local_diff(
            anchor, reviewed, head_sha=rebased_head, commits_from=anchor
        ),
        routing_loader=lambda: LocalConvergenceRouting(),
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity="2026-09-09T08:00:00+00:00",
        anchor_resolver=lambda candidate: cli._resolve_local_anchor(
            candidate=candidate,
            prior=_approved_artifact(reviewed_head),
            base_sha=branch_point,
            head_sha=rebased_head,
            reviewed_oid=rebased_head,
            on_no_baseline=lambda reason: None,
        ),
    )

    assert plan is not None
    assert plan.decision.mode == "no_review"


def test_a_proved_head_anchor_on_a_failed_artifact_still_reviews(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unchanged content under a changes-requested verdict is not an approval.

    Proving the head was already reviewed says nothing about whether the review
    passed, so the findings still stand and the change still has to be read.
    Declining the anchor sends it to a full review, which a reviewer can act
    on. Admitting it would run targeted specialists over an empty diff and show
    them nothing at all.
    """
    from review_workflow import classify

    plan = planning.plan_local_review_from_artifact(
        artifact=_failed_run(),
        reviewed_oid="new123",
        diff_loader=lambda base, head: ((), ()),
        routing_loader=lambda: LocalConvergenceRouting(),
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        anchor_resolver=lambda _candidate: classify.ReviewAnchor(
            sha="new123", in_history=True, established_by_replay=True
        ),
    )

    assert plan is None


@pytest.mark.parametrize(
    "artifact",
    [
        None,
        _approved_artifact(""),
        _approved_artifact("new123"),
        LedgerEntry(
            run_id="skipped-run",
            completed_at="2026-05-19T08:00:00+00:00",
            head_sha="old123",
            verdict=None,
            status="skipped",
            valid=False,
        ),
    ],
)
def test_unusable_priors_do_not_bound_the_next_review(
    artifact: LedgerEntry | None,
) -> None:
    plan = planning.plan_local_review_from_artifact(
        artifact=artifact,
        reviewed_oid="new123",
        diff_loader=lambda base, head: (
            (ReviewChangedFile("docs/example.md", "modified", additions=1),),
            (ReviewCommit("new123", "docs: clarify", "2026-05-19T09:00:00Z"),),
        ),
        routing_loader=lambda: LocalConvergenceRouting(),
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
    )

    assert plan is None


@pytest.mark.parametrize("approved", [True, False])
@pytest.mark.parametrize("issue_changed", [False, True])
def test_the_next_round_keeps_open_and_answered_findings(
    approved: bool, issue_changed: bool
) -> None:
    open_finding = recorded_finding("tests", severity="low")
    dismissed = recorded_finding("runtime", severity="low")
    answered_later = recorded_finding("behavior")
    current = (
        answered_later.model_copy(update={"issue": "A different failure at the same anchor."})
        if issue_changed
        else answered_later
    )
    artifact = LedgerEntry(
        run_id="prior-run",
        completed_at="2026-05-19T08:00:00+00:00",
        head_sha="old123",
        verdict="approve" if approved else "changes-requested",
        status="complete",
        valid=approved,
        findings=(open_finding, current),
        dismissed_findings=(
            DismissedFinding(
                id=dismissed.id, finding=dismissed, rationale="Covered by the caller."
            ),
        ),
        dispositions=(
            DismissedFinding(
                id=answered_later.id, finding=answered_later, rationale="Intentional behavior."
            ),
        ),
    )
    plan = planning.plan_local_review_from_artifact(
        artifact=artifact,
        reviewed_oid="new123",
        diff_loader=lambda base, head: (
            (ReviewChangedFile("docs/example.md", "modified", additions=1),),
            (ReviewCommit("new123", "docs: clarify", "2026-05-19T09:00:00Z"),),
        ),
        routing_loader=lambda: LocalConvergenceRouting(),
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
    )

    assert plan is not None
    assert plan.review_base_sha == "old123"
    prior = plan.decision.prior_review_context
    assert prior is not None
    carried = prior.findings
    if issue_changed:
        [rerun] = [item for item in carried if item.id == current.id]
        assert rerun.issue == current.issue
        assert rerun.disposition == "open"
        assert rerun.blocking
        return
    assert [(item.id, item.disposition) for item in carried] == [
        (open_finding.id, "open"),
        (dismissed.id, "declined"),
        (answered_later.id, "declined"),
    ]
    assert [item.rationale for item in carried if item.disposition == "declined"] == [
        "Covered by the caller.",
        "Intentional behavior.",
    ]


def _tree_prior(*, tree: str, branch_base: str, completed_at: str) -> LedgerEntry:
    """A recorded pass that read a tree, as a local branch pass records one."""

    return LedgerEntry(
        run_id="approved-run",
        review_tree_sha=tree,
        branch_base_sha=branch_base,
        head_sha="irrelevant-to-a-tree-anchor",
        verdict="approve",
        valid=True,
        status="complete",
        completed_at=completed_at,
    )


def _plan_against_tree_prior(
    *, prior: LedgerEntry, base: str, head: str, tree: str
) -> tuple[planning.LocalReviewPlan | None, list[str]]:
    from review_workflow import cli

    declined: list[str] = []
    plan = planning.plan_local_review_from_artifact(
        artifact=prior,
        reviewed_oid=tree,
        diff_loader=lambda anchor, reviewed: cli._load_local_diff(
            anchor, reviewed, head_sha=head, commits_from=base
        ),
        routing_loader=lambda: LocalConvergenceRouting(),
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity="2026-10-13T08:00:00+00:00",
        anchor_resolver=lambda candidate: cli._resolve_local_anchor(
            candidate=candidate,
            prior=prior,
            base_sha=base,
            head_sha=head,
            reviewed_oid=tree,
            on_no_baseline=declined.append,
        ),
        on_no_baseline=declined.append,
    )
    return plan, declined


def test_a_rebase_that_ships_the_same_work_keeps_its_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Moving the base alone leaves nothing on the branch nobody has read.

    The anchor cannot be the reviewed tree itself — that tree was read against
    the old base — so soundness rests on the branch's own patch being the one
    that was approved. Real git, because that is the comparison under test.
    """

    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("rebase-same-work")
    repo.write("README.md", "base\n")
    repo.commit("base")
    old_base = repo.run("rev-parse", "HEAD").stdout.strip()
    repo.run("switch", "-c", "reviewed")
    repo.write("feature.py", "value = 1\n")
    reviewed_head = repo.commit("feat: the work")
    reviewed_tree = repo.run("rev-parse", "HEAD^{tree}").stdout.strip()

    repo.run("switch", "main")
    repo.write("upstream.txt", "upstream\n")
    repo.commit("upstream")
    new_base = repo.run("rev-parse", "HEAD").stdout.strip()
    repo.run("switch", "-c", "rebased")
    repo.run("cherry-pick", reviewed_head)
    rebased_head = repo.run("rev-parse", "HEAD").stdout.strip()
    rebased_tree = repo.run("rev-parse", "HEAD^{tree}").stdout.strip()
    monkeypatch.chdir(repo.path)

    plan, _ = _plan_against_tree_prior(
        prior=_tree_prior(
            tree=reviewed_tree, branch_base=old_base, completed_at="2026-10-13T08:00:00+00:00"
        ),
        base=new_base,
        head=rebased_head,
        tree=rebased_tree,
    )

    assert plan is not None
    assert plan.decision.mode == "no_review"


def test_a_rebase_with_no_matching_patches_loses_its_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("rebase-new-work")
    repo.write("README.md", "base\n")
    repo.commit("base")
    old_base = repo.run("rev-parse", "HEAD").stdout.strip()
    repo.run("switch", "-c", "reviewed")
    repo.write("feature.py", "value = 1\n")
    reviewed_head = repo.commit("feat: the work")
    reviewed_tree = repo.run("rev-parse", "HEAD^{tree}").stdout.strip()

    repo.run("switch", "main")
    repo.write("upstream.txt", "upstream\n")
    repo.commit("upstream")
    new_base = repo.run("rev-parse", "HEAD").stdout.strip()
    repo.run("switch", "-c", "rebased")
    repo.run("cherry-pick", reviewed_head)
    repo.write("feature.py", "value = 1\nvalue += 1\n")
    repo.run("add", "-u")
    repo.run("commit", "--no-edit", "--amend")
    rebased_head = repo.run("rev-parse", "HEAD").stdout.strip()
    rebased_tree = repo.run("rev-parse", "HEAD^{tree}").stdout.strip()
    monkeypatch.chdir(repo.path)

    plan, declined = _plan_against_tree_prior(
        prior=_tree_prior(
            tree=reviewed_tree, branch_base=old_base, completed_at="2026-10-13T08:00:00+00:00"
        ),
        base=new_base,
        head=rebased_head,
        tree=rebased_tree,
    )
    # A prior read against a base this one does not descend from fails a
    # different check, and the cause it records has to say which.
    repo.run("switch", "-c", "abandoned-base", old_base)
    repo.write("abandoned.txt", "abandoned\n")
    abandoned_base = repo.commit("an abandoned base")
    repo.run("switch", "rebased")
    diverged_plan, diverged = _plan_against_tree_prior(
        prior=_tree_prior(
            tree=reviewed_tree,
            branch_base=abandoned_base,
            completed_at="2026-10-13T08:00:00+00:00",
        ),
        base=new_base,
        head=rebased_head,
        tree=rebased_tree,
    )

    from review_workflow import cli

    assert plan is None
    assert diverged_plan is None
    # Each cause reaches the operator as its own reason.
    prior = _tree_prior(
        tree=reviewed_tree, branch_base=old_base, completed_at="2026-10-13T08:00:00+00:00"
    )
    reasons = [
        cli._record_no_baseline(review_decision("first"), [causes[0]], prior).reason
        for causes in (declined, diverged)
    ]
    assert reasons[0] != reasons[1]


def test_an_unchanged_base_converges_on_the_tree_that_was_reviewed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The round-to-round case: a fix is reviewed against what the last pass read."""

    repo = GitSandboxFactory(tmp_path / "git-sandboxes").create("same-base-converges")
    repo.write("README.md", "base\n")
    repo.commit("base")
    base = repo.run("rev-parse", "HEAD").stdout.strip()
    repo.run("switch", "-c", "feature")
    repo.write("reviewed.py", "value = 1\n")
    repo.write("untouched.py", "kept = 1\n")
    head = repo.commit("feat: the work")
    reviewed_tree = repo.run("rev-parse", "HEAD^{tree}").stdout.strip()
    repo.write("reviewed.py", "value = 2\n")
    repo.run("add", "-u")
    fixed_tree = repo.run("write-tree").stdout.strip()
    monkeypatch.chdir(repo.path)

    plan, _ = _plan_against_tree_prior(
        prior=_tree_prior(
            tree=reviewed_tree, branch_base=base, completed_at="2026-10-13T08:00:00+00:00"
        ),
        base=base,
        head=head,
        tree=fixed_tree,
    )

    assert plan is not None
    # Bounded to what the last pass read, so the delta is the fix and nothing
    # the branch already had reviewed.
    assert plan.review_base_sha == reviewed_tree
    assert [item.filename for item in plan.decision.files] == ["reviewed.py"]
