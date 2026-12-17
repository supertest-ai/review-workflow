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


def _init_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: dict[str, str]) -> Path:
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    _commit(tmp_path, files)
    _git(tmp_path, "checkout", "-q", "-b", "feature")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository whose base tags try and prototypes, but not their neighbours."""
    return _init_repo(
        tmp_path,
        monkeypatch,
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


@pytest.mark.parametrize(
    ("workspace", "base_files", "light_changes", "full_paths"),
    [
        pytest.param(
            """projects:
  globs:
    - 'roles/*'
    - 'orchestra/roles/*'
    - '!roles/excluded'
  sources:
    repo: '.'
    scripts: 'scripts'
""",
            {
                "README.md": "root\n",
                "roles/light/moon.yml": _TAGGED,
                "roles/light/main.yml": "light\n",
                "roles/full/moon.yml": "tags: ['ansible']\n",
                "roles/full/main.yml": "full\n",
                "roles/excluded/moon.yml": _TAGGED,
                "roles/excluded/main.yml": "excluded\n",
                "orchestra/roles/edge/moon.yml": _TAGGED,
                "orchestra/roles/edge/main.yml": "edge\n",
                "scripts/moon.yml": _TAGGED,
                "scripts/run.sh": "echo\n",
            },
            {
                "roles/light/main.yml": "light v2\n",
                "orchestra/roles/edge/main.yml": "edge v2\n",
                "scripts/run.sh": "echo v2\n",
            },
            ("roles/full/main.yml", "roles/excluded/main.yml", "README.md"),
            id="globs-and-sources",
        ),
        pytest.param(
            "projects:\n  - 'roles/*'\n  - '!roles/ignored'\n",
            {
                "roles/light/moon.yml": _TAGGED,
                "roles/light/main.yml": "light\n",
                "roles/plain/main.yml": "plain\n",
                "roles/ignored/moon.yml": _TAGGED,
                "roles/ignored/main.yml": "ignored\n",
            },
            {"roles/light/main.yml": "light v2\n"},
            ("roles/plain/main.yml", "roles/ignored/main.yml"),
            id="glob-list",
        ),
    ],
)
def test_glob_workspaces_select_tier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workspace: str,
    base_files: dict[str, str],
    light_changes: dict[str, str],
    full_paths: tuple[str, ...],
) -> None:
    root = _init_repo(tmp_path, monkeypatch, {".moon/workspace.yml": workspace, **base_files})
    light = set(_ROUTING.full_specialists) & set(_ROUTING.light_specialists)

    _commit(root, light_changes)
    assert set(_specialists(root)) == light

    wrongly_light = []
    for path in full_paths:
        _git(root, "reset", "--hard", "main")
        _commit(root, {path: "updated\n"})
        if _specialists(root) != _ROUTING.full_specialists:
            wrongly_light.append(path)
    assert wrongly_light == []
