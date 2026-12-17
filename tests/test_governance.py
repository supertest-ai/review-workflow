"""The governance tier of a branch and the review routing it selects, on real git history."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest
from review_workflow import classify, governance
from review_workflow.classify import ReviewChangedFile
from review_workflow.routing import LocalConvergenceRouting, RoutingRule

if TYPE_CHECKING:
    from pathlib import Path

_TAGGED = "tags: ['governance-light']\n"
_WORKSPACE = """projects:
  repo: '.'
  site: 'apps/site'
  site-try: 'apps/site/try'
  prototypes: 'apps/prototypes'
  prototypes-host: 'apps/prototypes/host'
"""
_ROUTING = LocalConvergenceRouting(
    rules=(RoutingRule(name="docs", paths=("**/*.html",), specialists=("coherence",)),),
)


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def _commit(root: Path, files: dict[str, str]) -> str:
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "change")
    return _git(root, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository whose base tags try and prototypes, but not their neighbours."""
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    _commit(
        tmp_path,
        {
            ".moon/workspace.yml": _WORKSPACE,
            "apps/site/moon.yml": "tags: ['web']\n",
            "apps/site/index.html": "site\n",
            "apps/site/try/moon.yml": _TAGGED,
            "apps/site/try/index.html": "try\n",
            "apps/prototypes/moon.yml": _TAGGED,
            "apps/prototypes/a/index.html": "a\n",
            "apps/prototypes/host/moon.yml": "tags: ['javascript']\n",
            "apps/prototypes/host/proto.sh": "echo\n",
        },
    )
    _git(tmp_path, "checkout", "-q", "-b", "feature")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _specialists(repo: Path) -> tuple[str, ...]:
    """The full specialist set a review of the branch runs."""
    routing = governance.light_routing(
        _ROUTING, branch_base=_git(repo, "rev-parse", "main"), reviewed="HEAD"
    )
    return routing.full_specialists


def test_branch_only_inside_light_projects_gets_security_and_compliance(repo: Path) -> None:
    _commit(repo, {"apps/site/try/index.html": "new\n", "apps/prototypes/b/index.html": "b\n"})
    routing = governance.light_routing(
        _ROUTING, branch_base=_git(repo, "rev-parse", "main"), reviewed="HEAD"
    )
    paths = ("apps/site/try/index.html",)
    light = set(_ROUTING.full_specialists) & set(_ROUTING.light_specialists)
    assert set(routing.full_specialists) == light
    convergence = classify.classify_local_convergence(
        prior_bot_inline_comments=0,
        prior_bot_pr_comments=0,
        latest_bot_activity=None,
        base_sha="a" * 40,
        head_sha="b" * 40,
        files=(ReviewChangedFile(paths[0], "modified", additions=1),),
        routing=routing,
    )
    assert set(convergence.specialists) == light
    assert "delta" not in convergence.specialists


@pytest.mark.parametrize(
    "files",
    [
        pytest.param(
            {"apps/site/try/index.html": "n\n", "apps/site/index.html": "n\n"}, id="mixed"
        ),
        pytest.param({"apps/site/try/moon.yml": _TAGGED + "# edit\n"}, id="moon-yml"),
        pytest.param({"apps/prototypes/host/proto.sh": "echo new\n"}, id="untagged-nested"),
    ],
)
def test_branch_touching_anything_else_keeps_the_full_set(
    repo: Path, files: dict[str, str]
) -> None:
    _commit(repo, files)
    assert _specialists(repo) == _ROUTING.full_specialists


def test_file_moved_in_from_outside_keeps_the_full_set(repo: Path) -> None:
    _git(repo, "mv", "apps/site/index.html", "apps/site/try/moved.html")
    _git(repo, "commit", "-q", "-m", "move")
    assert _specialists(repo) == _ROUTING.full_specialists


def test_branch_with_no_changes_keeps_the_full_set(repo: Path) -> None:
    assert _specialists(repo) == _ROUTING.full_specialists
