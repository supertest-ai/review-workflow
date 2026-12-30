from __future__ import annotations

import subprocess
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Literal

import yaml

from review_workflow.git_environment import clean_git_env

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from review_workflow.routing import LocalConvergenceRouting

LIGHT_TAG = "governance-light"

Tier = Literal["light", "full"]


def _git(*args: str, check: bool = True) -> str:
    return subprocess.run(
        ["git", *args], check=check, capture_output=True, text=True, env=clean_git_env()
    ).stdout


def _expand_globs(ref: str, patterns: Iterable[object]) -> list[str]:
    globs = [pattern for pattern in patterns if isinstance(pattern, str) and pattern]
    if not globs:
        return []
    dirs = [
        PurePosixPath(path)
        for path in _git(
            "-c", "core.quotePath=false", "ls-tree", "-r", "-d", "--name-only", ref, check=False
        ).splitlines()
    ]
    matched: set[PurePosixPath] = set()
    for entry in globs:
        if entry.startswith("!"):
            pattern = entry[1:]
            if pattern:
                matched = {path for path in matched if not path.full_match(pattern)}
        else:
            matched |= {path for path in dirs if path.full_match(entry)}
    return sorted(path.as_posix() for path in matched)


def _project_roots(ref: str, raw: object) -> list[str]:
    globs: Iterable[object] = ()
    sources: Iterable[object] = ()
    if isinstance(raw, list):
        globs = raw
    elif isinstance(raw, dict):
        raw_globs = raw.get("globs")
        raw_sources = raw.get("sources")
        if isinstance(raw_globs, list) or isinstance(raw_sources, dict):
            if isinstance(raw_globs, list):
                globs = raw_globs
            if isinstance(raw_sources, dict):
                sources = raw_sources.values()
        else:
            sources = raw.values()
    else:
        return []

    roots = _expand_globs(ref, globs)
    roots.extend(
        PurePosixPath(source).as_posix() for source in sources if isinstance(source, str) and source
    )
    return list(dict.fromkeys(roots))


def project_tiers_at(ref: str) -> dict[str, Tier]:
    workspace = yaml.safe_load(_git("show", f"{ref}:.moon/workspace.yml", check=False))
    if not isinstance(workspace, dict):
        return {}
    projects: dict[str, Tier] = {}
    for root in _project_roots(ref, workspace.get("projects")):
        config = _git("show", f"{ref}:{'' if root == '.' else root + '/'}moon.yml", check=False)
        loaded = yaml.safe_load(config)
        tags = loaded.get("tags") if isinstance(loaded, dict) else None
        projects[root] = "light" if isinstance(tags, list) and LIGHT_TAG in tags else "full"
    return projects


def change_tier(paths: Iterable[str], projects: Mapping[str, Tier]) -> Tier:
    paths = list(paths)

    def owning_project(path: str) -> str:
        roots = [root for root in projects if root == "." or path.startswith(root + "/")]
        return max(roots, key=len, default=".")

    def keeps_change_light(path: str) -> bool:
        edits_moon_config = PurePosixPath(path).name == "moon.yml"
        return not edits_moon_config and projects.get(owning_project(path)) == "light"

    return "light" if paths and all(keeps_change_light(path) for path in paths) else "full"


def changed_paths(base: str, reviewed: str) -> list[str]:
    output = _git(
        "-c", "core.quotePath=false", "diff", "--no-renames", "--name-only", base, reviewed
    )
    return output.splitlines()


def light_routing(
    routing: LocalConvergenceRouting, *, branch_base: str, reviewed: str
) -> LocalConvergenceRouting:
    if change_tier(changed_paths(branch_base, reviewed), project_tiers_at(branch_base)) == "full":
        return routing
    light = routing.__replace__(rules=(), full_review_rules=(), governance_tier="light")
    if not light.tier_specialists:
        raise ValueError("no light specialist is in the full specialist set")
    return light
