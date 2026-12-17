from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from conftest import review_context
from pytest_git_guard import GitSandbox
from review_workflow import local_packet, prompt, triage

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTEXT = review_context()


def _default_branch_with(
    repo: GitSandbox,
    files: dict[str, str],
    *,
    remote_branch: str = "main",
    set_origin_head: bool = False,
) -> str:
    for path, contents in files.items():
        repo.write(path, contents)
    base = repo.commit(remote_branch)
    full_ref = f"refs/remotes/origin/{remote_branch}"
    repo.run("update-ref", full_ref, base)
    if set_origin_head:
        repo.run("symbolic-ref", "refs/remotes/origin/HEAD", full_ref)
    return base


@pytest.mark.parametrize(
    ("remote_branch", "set_origin_head"),
    [
        ("main", False),
        ("master", True),
        ("master", False),
    ],
)
def test_rules_and_prompt_text_come_from_default_branch_where_the_change_forked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    remote_branch: str,
    set_origin_head: bool,
) -> None:
    repo = GitSandbox.create(tmp_path / "git-sandbox")
    _default_branch_with(
        repo,
        {
            "AGENTS.md": "Default branch rules.\n",
            ".review-workflow.toml": "[prompts.specialists]\ntests = 'Default tests text.'\n",
            "app/README.md": "A subdirectory to review from.\n",
        },
        remote_branch=remote_branch,
        set_origin_head=set_origin_head,
    )
    repo.write("AGENTS.md", "Branch relaxes its rules.\n")
    repo.write(".review-workflow.toml", "[prompts.specialists]\ntests = 'Branch tests text.'\n")
    head = repo.commit("branch relaxes its prompts")
    monkeypatch.chdir(repo.path / "app")

    rules = prompt.repository_rules(head)
    rendered = prompt.specialist_prompt(CONTEXT, "tests", None, rules)

    assert "Default branch rules." in rendered
    assert "Default tests text." in rendered
    assert "Branch relaxes its rules." not in rendered
    assert "Branch tests text." not in rendered


def test_origin_head_resolves_custom_default_branch_and_falls_back_when_dangling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = GitSandbox.create(tmp_path / "git-sandbox")
    _default_branch_with(repo, {"AGENTS.md": "Master rules.\n"}, remote_branch="master")
    _default_branch_with(
        repo,
        {"AGENTS.md": "Trunk rules.\n"},
        remote_branch="trunk",
        set_origin_head=True,
    )
    repo.write("AGENTS.md", "Branch rules.\n")
    head = repo.commit("branch change")
    monkeypatch.chdir(repo.path)

    assert prompt.repository_rules(head).agents_md == "Trunk rules.\n"

    repo.run("symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/deleted")
    assert prompt.repository_rules(head).agents_md == "Master rules.\n"


def test_a_changed_file_brings_the_agents_md_files_above_it_from_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = GitSandbox.create(tmp_path / "git-sandbox")
    _default_branch_with(
        repo,
        {
            "AGENTS.md": "Root rules.\n",
            "pkg/AGENTS.md": "Package rules.\n",
            "pkg/deep/AGENTS.md": "Deep rules.\n",
            "pkg/deep/code.py": "x = 1\n",
            "other/AGENTS.md": "Unrelated rules.\n",
        },
    )
    repo.write("pkg/deep/AGENTS.md", "Branch relaxes the deep rules.\n")
    repo.write("pkg/deep/code.py", "x = 2\n")
    head = repo.commit("branch")
    monkeypatch.chdir(repo.path)
    diff = repo.run("diff", "HEAD~1", "HEAD").stdout

    rules = prompt.repository_rules(head, diff)
    rendered = prompt.specialist_prompt(CONTEXT, "architecture", None, rules)
    triage_prompt = triage.build_triage_prompt(
        context=CONTEXT, pr_payload=None, candidates=("architecture",), rules=rules
    )

    for text in (rendered, triage_prompt):
        assert "Package rules." in text
        assert "Deep rules." in text
        assert "Branch relaxes" not in text
        assert "Unrelated rules." not in text


def test_a_main_without_agents_md_or_config_has_no_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = GitSandbox.create(tmp_path / "git-sandbox")
    head = _default_branch_with(repo, {"CLAUDE.md": "Not the rules file.\n"})
    monkeypatch.chdir(repo.path)

    assert prompt.repository_rules(head) == prompt.RepositoryRules()


SAMPLE_PROMPT_CONFIG = """\
[prompts]
review_rules = "Sample review rules."
rule_field = "Sample rule field."

[prompts.specialists]
behavior = "Sample behavior specialist."
tests = "Sample tests specialist."

[prompts.triage_concerns]
behavior = "Sample behavior concern."
tests = "Sample tests concern."
"""


def test_prompt_text_is_reproduced_from_root_config() -> None:
    config_path = REPO_ROOT / ".review-workflow.toml"
    config = config_path.read_text() if config_path.is_file() else SAMPLE_PROMPT_CONFIG
    blocks = tomllib.loads(config)["prompts"]
    rules = prompt.parse_prompt_config("Root rules.\n", config)

    for specialist in prompt.SPECIALIST_INSTRUCTIONS:
        rendered = prompt.specialist_prompt(CONTEXT, specialist, None, rules)
        assert blocks["review_rules"] in rendered
        assert blocks["rule_field"] in rendered
        assert blocks["specialists"].get(specialist, "") in rendered
    concerns = blocks["triage_concerns"]
    triage_prompt = triage.build_triage_prompt(
        context=CONTEXT,
        pr_payload=None,
        candidates=tuple(concerns),
        rules=rules,
    )
    for specialist, concern in concerns.items():
        assert f"- {specialist}: {concern}\n" in triage_prompt


def test_convergence_prompt_names_prior_tree_instead_of_rebase_merge_base() -> None:
    new_base = "1" * 40
    prior_head = "2" * 40
    prior_tree = "3" * 40
    decision = CONTEXT.decision.model_copy(
        update={
            "mode": "escalated",
            "review_intent": "implementation-convergence",
            "base_sha": new_base,
            "prior_review_context": local_packet.PriorReviewContext(
                run_id="prior-run",
                head_sha=prior_head,
                review_tree_sha=prior_tree,
                verdict="approve",
                completed_at="2026-12-04T10:00:00Z",
                findings=[],
            ),
        }
    )
    context = CONTEXT.model_copy(
        update={
            "mode": "escalated",
            "review_intent": "implementation-convergence",
            "base_sha": new_base,
            "decision": decision,
        }
    )

    rendered = prompt.specialist_prompt(context, "behavior", None, prompt.RepositoryRules())

    assert prior_tree in rendered
    assert new_base not in rendered
