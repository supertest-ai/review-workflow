from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
from review_workflow import ladder
from review_workflow.ladder import Ladder, Rung

if TYPE_CHECKING:
    from pathlib import Path

CLAUDE = Rung("claude", "claude-model")
ANTIGRAVITY = Rung("antigravity", "gemini-model", "high")
CODEX = Rung("codex", "codex-model", "low")


def test_the_user_file_replaces_each_list_it_sets(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[models]\npreferred = ["codex:codex-model:low", "claude:claude-model"]\n')

    models = ladder.load(path)

    assert models.preferred == (CODEX, CLAUDE)
    assert models.light_preferred == ladder.BUILT_IN.light_preferred
    assert ladder.load(tmp_path / "absent.toml") == ladder.BUILT_IN


@pytest.mark.parametrize(
    "body",
    [
        "[models\n",
        "[models]\npreferred = []\n",
        '[models]\npreferred = "claude:claude-model"\n',
        '[models]\nfavourite = ["claude:claude-model"]\n',
        '[models]\npreferred = ["claude"]\n',
        '[models]\npreferred = ["claude::high"]\n',
        '[models]\npreferred = ["claude:claude-model:high:extra"]\n',
        '[models]\nlight_preferred = ["gpt:some-model"]\n',
        "[models]\npreferred = [3]\n",
    ],
)
def test_a_malformed_user_file_fails_loudly(tmp_path: Path, body: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(body)

    with pytest.raises(ValueError, match=re.escape(str(path))):
        ladder.load(path)


@pytest.mark.parametrize(
    ("rungs", "driver", "unusable_reasons", "exclude", "expected", "notes"),
    [
        ((CLAUDE, ANTIGRAVITY, CODEX), None, {}, (), CLAUDE, 0),
        ((CLAUDE, ANTIGRAVITY, CODEX), None, {"claude": "out of quota"}, (), ANTIGRAVITY, 1),
        (
            (CLAUDE, ANTIGRAVITY, CODEX),
            None,
            {"claude": "out of quota", "antigravity": "CLI not installed"},
            (),
            CODEX,
            2,
        ),
        ((CLAUDE, ANTIGRAVITY, CODEX), "codex", {}, (), CODEX, 0),
        ((CLAUDE, ANTIGRAVITY, CODEX), "codex", {"codex": "out of quota"}, (), None, 1),
        ((CLAUDE, ANTIGRAVITY), "codex", {}, (), None, 1),
        ((CLAUDE, ANTIGRAVITY, CODEX), None, {}, {CLAUDE}, ANTIGRAVITY, 0),
        ((CLAUDE, ANTIGRAVITY), "claude", {}, {CLAUDE}, None, 0),
    ],
    ids=[
        "first",
        "quota-marked-first",
        "absent-cli",
        "filter",
        "filter-blocked",
        "filter-empty",
        "exclude-skips-tried",
        "exclude-exhausted-filter",
    ],
)
def test_a_run_takes_the_first_usable_rung_its_filter_allows(
    rungs: tuple[Rung, ...],
    driver: str | None,
    unusable_reasons: dict[str, str],
    exclude: set[Rung] | tuple[Rung, ...],
    expected: Rung | None,
    notes: int,
) -> None:
    chosen, skipped = ladder.first_usable(
        rungs, driver=driver, unusable_reason=unusable_reasons.get, exclude=exclude
    )

    assert chosen == expected
    assert len(skipped) == notes
    for reason in unusable_reasons.values():
        assert any(reason in note for note in skipped)


def test_clarity_runs_on_the_run_drivers_light_rung_else_on_the_run_rung() -> None:
    light_codex = Rung("codex", "codex-light", "minimal")
    models = Ladder(
        preferred=(CLAUDE, ANTIGRAVITY, CODEX),
        light_preferred=(Rung("claude", "claude-light"), light_codex),
    )

    assert models.light_rung(CODEX) == light_codex
    assert models.light_rung(ANTIGRAVITY) == ANTIGRAVITY
