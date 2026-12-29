from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

DRIVERS = ("claude", "codex", "antigravity")


@dataclass(frozen=True)
class Rung:
    driver: str
    model: str
    effort: str | None = None

    def __str__(self) -> str:
        return ":".join(part for part in (self.driver, self.model, self.effort) if part)


@dataclass(frozen=True)
class Ladder:
    preferred: tuple[Rung, ...]
    light_preferred: tuple[Rung, ...]

    def light_rung(self, run: Rung) -> Rung:
        return next((rung for rung in self.light_preferred if rung.driver == run.driver), run)


BUILT_IN = Ladder(
    preferred=(
        Rung("claude", "claude-opus-5-5"),
        Rung("antigravity", "gemini-4-neon", "high"),
        Rung("codex", "gpt-6.3-astra", "xhigh"),
    ),
    light_preferred=(
        Rung("claude", "claude-haiku-5-5"),
        Rung("antigravity", "gemini-4-neon", "low"),
        Rung("codex", "gpt-6.3-astra", "low"),
    ),
)


def user_config_path() -> Path:
    config_home = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(config_home) / "review-workflow" / "config.toml"


def load(path: Path | None = None) -> Ladder:
    path = path or user_config_path()
    if not path.is_file():
        return BUILT_IN
    try:
        models = tomllib.loads(path.read_text(encoding="utf-8")).get("models", {})
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path} is not valid TOML: {exc}") from exc
    unknown = set(models) - {"preferred", "light_preferred"}
    if unknown:
        raise ValueError(f"{path} sets unknown [models] keys: {', '.join(sorted(unknown))}")
    return Ladder(
        preferred=_parse_list(models, "preferred", path) or BUILT_IN.preferred,
        light_preferred=_parse_list(models, "light_preferred", path) or BUILT_IN.light_preferred,
    )


def _parse_list(models: dict[str, object], key: str, path: Path) -> tuple[Rung, ...]:
    if key not in models:
        return ()
    values = models[key]
    if not isinstance(values, list) or not values:
        raise ValueError(f"[models] {key} in {path} must be a non-empty list of rungs")
    try:
        return tuple(parse_rung(value) for value in values)
    except ValueError as exc:
        raise ValueError(f"[models] {key} in {path}: {exc}") from exc


def parse_rung(value: object) -> Rung:
    parts = value.split(":") if isinstance(value, str) else []
    if len(parts) not in (2, 3) or not all(parts):
        raise ValueError(f"{value!r} is not driver:model[:effort]")
    if parts[0] not in DRIVERS:
        raise ValueError(
            f"{value!r} names unknown driver {parts[0]!r} (expected {', '.join(DRIVERS)})"
        )
    return Rung(*parts)


def first_usable(
    rungs: Sequence[Rung],
    *,
    driver: str | None,
    unusable_reason: Callable[[str], str | None],
    exclude: Collection[Rung] = (),
) -> tuple[Rung | None, list[str]]:
    notes: list[str] = []
    for rung in rungs:
        if driver is not None and rung.driver != driver:
            continue
        if rung in exclude:
            continue
        reason = unusable_reason(rung.driver)
        if reason is None:
            return rung, notes
        notes.append(f"Skipping {rung}: {reason}")
    if not any(driver is None or rung.driver == driver for rung in rungs):
        notes.append(f"The model ladder has no {driver} rung.")
    return None, notes
