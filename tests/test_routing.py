from __future__ import annotations

import pytest
from pydantic import ValidationError
from review_workflow.routing import load_local_convergence_routing, parse_repo_config


def test_load_local_convergence_routing_from_repo_config(tmp_path, monkeypatch) -> None:
    config = tmp_path / ".review-workflow.toml"
    config.write_text(
        """
[local_convergence]
default_specialists = ["behavior", "tests"]

[local_convergence.escape_hatches]
max_files_before_full = 5

[[local_convergence.rules]]
name = "frontend"
paths = ["apps/**/frontend/**"]
specialists = ["security", "behavior", "tests"]
"""
    )
    monkeypatch.chdir(tmp_path)

    routing = load_local_convergence_routing()

    assert routing.max_files_before_full == 5
    assert routing.default_specialists == ("behavior", "tests")
    assert routing.matching_rules(("apps/platform/frontend/src/App.tsx",))[0].name == "frontend"
    assert routing.specialists_for(
        routing.matching_rules(("apps/platform/frontend/src/App.tsx",))
    ) == (
        "security",
        "behavior",
        "tests",
        "clarity",
    )


def test_command_specialists_parse_and_match_paths() -> None:
    empty = parse_repo_config("[local_convergence]\ndefault_specialists = ['tests']\n")
    assert empty.command_specialists == ()

    config = parse_repo_config(
        """
[[command_specialists]]
name = "system-map"
paths = ["docs/SYSTEM-MAP.html", "src/**"]
command = ["python3", "tools/system_map_gate.py"]
"""
    )
    [spec] = config.command_specialists
    assert spec.name == "system-map"
    assert spec.command == ("python3", "tools/system_map_gate.py")
    assert spec.matches(("src/core/app.py",))
    assert spec.matches(("docs/SYSTEM-MAP.html",))
    assert not spec.matches(("README.md",))


@pytest.mark.parametrize(
    "toml_text",
    [
        pytest.param(
            '[[command_specialists]]\nname = "security"\npaths = ["src/**"]\ncommand = ["true"]\n',
            id="collides-builtin",
        ),
        pytest.param(
            '[[command_specialists]]\nname = "clarity"\npaths = ["src/**"]\ncommand = ["true"]\n',
            id="collides-clarity",
        ),
        pytest.param(
            '[[command_specialists]]\nname = "delta"\npaths = ["src/**"]\ncommand = ["true"]\n',
            id="collides-delta",
        ),
        pytest.param(
            (
                '[[command_specialists]]\nname = "gate"\npaths = ["a/**"]\ncommand = ["true"]\n'
                '[[command_specialists]]\nname = "gate"\npaths = ["b/**"]\ncommand = ["true"]\n'
            ),
            id="duplicate-name",
        ),
        pytest.param(
            '[[command_specialists]]\nname = "gate--sub"\npaths = ["src/**"]\ncommand = ["true"]\n',
            id="double-dash",
        ),
        pytest.param(
            '[[command_specialists]]\nname = "a/b"\npaths = ["src/**"]\ncommand = ["true"]\n',
            id="forward-slash",
        ),
        pytest.param(
            r"[[command_specialists]]"
            '\nname = "a\\\\b"\npaths = ["src/**"]\ncommand = ["true"]\n',
            id="backslash",
        ),
        pytest.param(
            '[[command_specialists]]\nname = ""\npaths = ["src/**"]\ncommand = ["true"]\n',
            id="empty-name",
        ),
        pytest.param(
            '[[command_specialists]]\nname = "   "\npaths = ["src/**"]\ncommand = ["true"]\n',
            id="blank-name",
        ),
        pytest.param(
            '[[command_specialists]]\nname = "gate"\npaths = []\ncommand = ["true"]\n',
            id="empty-paths",
        ),
        pytest.param(
            '[[command_specialists]]\nname = "gate"\npaths = [""]\ncommand = ["true"]\n',
            id="empty-path-pattern",
        ),
        pytest.param(
            '[[command_specialists]]\nname = "gate"\npaths = ["src/**"]\ncommand = []\n',
            id="empty-command",
        ),
        pytest.param(
            '[[command_specialists]]\nname = "gate"\npaths = ["src/**"]\ncommand = ["python3", ""]\n',
            id="empty-command-arg",
        ),
    ],
)
def test_command_specialists_reject_invalid_config(toml_text: str) -> None:
    with pytest.raises(ValidationError):
        parse_repo_config(toml_text)
