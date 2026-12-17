from __future__ import annotations

import fnmatch
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from review_workflow.git_environment import clean_git_env

DEFAULT_FULL_SPECIALISTS: tuple[str, ...] = (
    "security",
    "compliance",
    "behavior",
    "runtime",
    "schema",
    "tests",
    "economy",
    "coherence",
    "architecture",
    "design",
    "clarity",
)

# Reviews each changed file's new comments and docstrings on its own, so the
# packet holds one prompt per file, named ``clarity--<file>``.
CLARITY = "clarity"
# Convergence-only reviewer for local re-reviews under escape-hatch thresholds.
DELTA = "delta"
RESERVED_COMMAND_SPECIALIST_NAMES: frozenset[str] = frozenset(DEFAULT_FULL_SPECIALISTS) | {
    DELTA,
    CLARITY,
}


def specialist_of(prompt_name: str) -> str:
    """The specialist a packet prompt or result belongs to, from its file stem."""
    return prompt_name.partition("--")[0]


@dataclass(frozen=True)
class RoutingRule:
    name: str
    paths: tuple[str, ...]
    specialists: tuple[str, ...]
    match: str = "any"

    def matches(self, paths: tuple[str, ...]) -> bool:
        if not paths:
            return False
        if self.match == "all":
            return all(self.matches_path(path) for path in paths)
        return any(self.matches_path(path) for path in paths)

    def matches_path(self, path: str) -> bool:
        normalized = path.replace("\\", "/")
        return any(fnmatch.fnmatchcase(normalized, pattern) for pattern in self.paths)


@dataclass(frozen=True)
class FullReviewRule:
    name: str
    all_rules_match: tuple[str, ...]
    reason: str

    def matches(self, matched_rule_names: set[str]) -> bool:
        return bool(self.all_rules_match) and set(self.all_rules_match).issubset(matched_rule_names)


@dataclass(frozen=True)
class LocalConvergenceRouting:
    full_specialists: tuple[str, ...] = DEFAULT_FULL_SPECIALISTS
    light_specialists: tuple[str, ...] = ("security", "compliance")
    max_files_before_full: int = 20
    max_changed_lines_before_full: int = 500
    max_production_additions_before_full: int = 200
    new_production_files: str = "full"
    rules: tuple[RoutingRule, ...] = ()
    full_review_rules: tuple[FullReviewRule, ...] = ()
    governance_tier: Literal["full", "light"] = "full"

    def matching_rules(self, paths: tuple[str, ...]) -> tuple[RoutingRule, ...]:
        return tuple(rule for rule in self.rules if rule.matches(paths))

    def convergence_specialists(self, owners: tuple[str, ...] = ()) -> tuple[str, ...]:
        """Specialists for a local re-review under escape-hatch thresholds."""
        if self.governance_tier == "light":
            base = self.full_specialists
        else:
            base = (DELTA, CLARITY) if CLARITY in self.full_specialists else (DELTA,)
        selected: list[str] = []
        for specialist in (*owners, *base):
            if specialist not in selected:
                selected.append(specialist)
        return tuple(selected)


def load_local_convergence_routing(start: Path | None = None) -> LocalConvergenceRouting:
    path = _find_config(start or Path.cwd())
    if path is None:
        return LocalConvergenceRouting()
    return parse_local_convergence_routing(path.read_text())


def parse_local_convergence_routing(config: str) -> LocalConvergenceRouting:
    if not config.strip():
        return LocalConvergenceRouting()
    raw = tomllib.loads(config)
    return _parse_config(raw)


def _find_config(start: Path) -> Path | None:
    current = start.resolve()
    if current.is_file():
        current = current.parent
    for directory in (current, *current.parents):
        candidate = directory / ".review-workflow.toml"
        if candidate.exists():
            return candidate
    return None


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RoutingRuleConfig(_Config):
    """One :code:`[[local_convergence.rules]]` entry."""

    name: str = Field(min_length=1)
    paths: tuple[str, ...] = Field(min_length=1)
    specialists: tuple[str, ...] = ()
    match: Literal["any", "all"] = "any"


class FullReviewRuleConfig(_Config):
    """One :code:`[[local_convergence.full_review_when]]` entry."""

    name: str = Field(min_length=1)
    all_rules_match: tuple[str, ...] = Field(min_length=1)
    reason: str | None = None


class EscapeHatchesConfig(_Config):
    """The :code:`[local_convergence.escape_hatches]` table."""

    max_files_before_full: int = LocalConvergenceRouting.max_files_before_full
    max_changed_lines_before_full: int = LocalConvergenceRouting.max_changed_lines_before_full
    max_production_additions_before_full: int = (
        LocalConvergenceRouting.max_production_additions_before_full
    )
    new_production_files: str = LocalConvergenceRouting.new_production_files


class LocalConvergenceConfig(_Config):
    """The :code:`[local_convergence]` table."""

    full_specialists: tuple[str, ...] = DEFAULT_FULL_SPECIALISTS
    # Accepted while pre-cutover branch merge bases still carry default_specialists
    # in .review-workflow.toml. Remove in a cleanup PR once every open PR merges
    # past this cutover.
    default_specialists: tuple[str, ...] = ()
    light_specialists: tuple[str, ...] = LocalConvergenceRouting.light_specialists
    escape_hatches: EscapeHatchesConfig = EscapeHatchesConfig()
    rules: tuple[RoutingRuleConfig, ...] = ()
    full_review_when: tuple[FullReviewRuleConfig, ...] = ()

    @model_validator(mode="after")
    def _light_specialists_are_known(self) -> LocalConvergenceConfig:
        unknown = set(self.light_specialists) - set(DEFAULT_FULL_SPECIALISTS)
        if not self.light_specialists or unknown:
            raise ValueError(f"light_specialists must name known specialists: {sorted(unknown)}")
        return self


class DiffRuleConfig(_Config):
    """One :code:`[[diff_rules]]` entry: a low-severity finding raised from the diff itself.

    It fires on a changed file under one of its path globs when the diff adds a
    match of its pattern that the diff does not remove, or brings back a removed
    line with a different match. Moving a line raises nothing.

    Attributes:
        changed_only: When true, fire only when a removed match is replaced or a
            removed line comes back with a different match.
    """

    paths: tuple[str, ...] = Field(min_length=1)
    pattern: str = Field(min_length=1)
    title: str = Field(min_length=1)
    issue: str = Field(min_length=1)
    changed_only: bool = False


class CommandSpecialistConfig(_Config):
    """One :code:`[[command_specialists]]` entry: a repo-owned executable review gate."""

    name: str = Field(min_length=1)
    paths: tuple[str, ...] = Field(min_length=1)
    command: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_command_specialist(self) -> CommandSpecialistConfig:
        if not self.name.strip() or self.name != self.name.strip():
            raise ValueError(f"command_specialists.name must not be blank: {self.name!r}")
        if "--" in self.name or "/" in self.name or "\\" in self.name:
            raise ValueError(
                f"command_specialists.name must not contain '--', '/' or '\\': {self.name!r}"
            )
        if self.name in RESERVED_COMMAND_SPECIALIST_NAMES:
            raise ValueError(
                f"command_specialists.name collides with a reserved specialist: {self.name!r}"
            )
        if any(not pattern for pattern in self.paths):
            raise ValueError("command_specialists.paths entries must be non-empty globs")
        if any(not arg for arg in self.command):
            raise ValueError("command_specialists.command entries must be non-empty strings")
        return self

    def matches(self, paths: tuple[str, ...]) -> bool:
        """True when any path matches one of this command's globs."""
        return RoutingRule(name=self.name, paths=self.paths, specialists=()).matches(paths)


class GhConfig(_Config):
    """The :code:`[gh]` table."""

    require_wrapper: bool = False


class ClaudeConfig(_Config):
    """The :code:`[claude]` table."""

    token_dir: str | None = None


class ReviewWorkflowConfig(_Config):
    """A :code:`.review-workflow.toml`.

    :func:`review_workflow.prompt.parse_prompt_config` checks the :code:`[prompts]` table.
    """

    local_convergence: LocalConvergenceConfig = LocalConvergenceConfig()
    gh: GhConfig = GhConfig()
    claude: ClaudeConfig = ClaudeConfig()
    diff_rules: tuple[DiffRuleConfig, ...] = ()
    command_specialists: tuple[CommandSpecialistConfig, ...] = ()
    prompts: dict[str, Any] = {}

    @model_validator(mode="after")
    def _command_specialists_are_unique(self) -> ReviewWorkflowConfig:
        seen: set[str] = set()
        configured = set(self.local_convergence.full_specialists)
        for spec in self.command_specialists:
            if spec.name in configured:
                raise ValueError(
                    f"command_specialists.name collides with full_specialists: {spec.name!r}"
                )
            if spec.name in seen:
                raise ValueError(f"duplicate command_specialists.name: {spec.name!r}")
            seen.add(spec.name)
        return self


def parse_repo_config(config: str) -> ReviewWorkflowConfig:
    if not config.strip():
        return ReviewWorkflowConfig()
    return ReviewWorkflowConfig.model_validate(tomllib.loads(config))


def load_repo_config(start: Path | None = None) -> ReviewWorkflowConfig:
    path = _find_config(start or Path.cwd())
    if path is None:
        return ReviewWorkflowConfig()
    return parse_repo_config(path.read_text())


def load_repo_config_at(base: str, *, cwd: Path | None = None) -> ReviewWorkflowConfig:
    """Read :code:`.review-workflow.toml` from git revision *base*, or defaults when absent."""
    prefix = ["git", "-C", str(cwd)] if cwd is not None else ["git"]
    env = clean_git_env()
    try:
        listed = subprocess.run(
            [*prefix, "ls-tree", "--full-tree", "--name-only", base, "--", ".review-workflow.toml"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        ).stdout
    except subprocess.CalledProcessError as error:
        raise ValueError(
            f"Cannot read .review-workflow.toml at branch base {base}: {error.stderr.strip()} "
            "Fetch the base branch and run the review again."
        ) from error
    if not listed.strip():
        return ReviewWorkflowConfig()
    content = subprocess.run(
        [*prefix, "show", f"{base}:.review-workflow.toml"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout
    return parse_repo_config(content)


def _parse_config(raw: dict[str, Any]) -> LocalConvergenceRouting:
    local = ReviewWorkflowConfig.model_validate(raw).local_convergence
    hatches = local.escape_hatches
    return LocalConvergenceRouting(
        full_specialists=local.full_specialists,
        light_specialists=local.light_specialists,
        max_files_before_full=hatches.max_files_before_full,
        max_changed_lines_before_full=hatches.max_changed_lines_before_full,
        max_production_additions_before_full=hatches.max_production_additions_before_full,
        new_production_files=hatches.new_production_files,
        rules=tuple(
            RoutingRule(
                name=rule.name, paths=rule.paths, specialists=rule.specialists, match=rule.match
            )
            for rule in local.rules
        ),
        full_review_rules=tuple(
            FullReviewRule(
                name=rule.name,
                all_rules_match=rule.all_rules_match,
                reason=rule.reason or rule.name,
            )
            for rule in local.full_review_when
        ),
    )
