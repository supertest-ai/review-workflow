from __future__ import annotations

from review_workflow.routing import load_local_convergence_routing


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
