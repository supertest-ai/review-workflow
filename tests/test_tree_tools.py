from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING, Any

import pytest
from review_workflow import tree_tools

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="module")
def tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A reviewed tree with one exported symbol, two callers, and links that leave it."""

    tmp_path = tmp_path_factory.mktemp("reviewed")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "notes.txt").write_text("recordAudio is mentioned outside the tree\n")

    root = tmp_path / "tree"
    (root / "support").mkdir(parents=True)
    (root / "steps" / "nested").mkdir(parents=True)
    (root / ".github").mkdir()
    (root / "support" / "audio.ts").write_text("export function recordAudio() {}\n")
    (root / "steps" / "mic.steps.ts").write_text(
        "import { recordAudio } from '../support/audio';\nawait recordAudio();\n"
    )
    (root / "steps" / "nested" / "switch.steps.ts").write_text("await recordAudio();\n")
    (root / "steps" / "README.md").write_text("Call recordAudio from a step.\n")
    (root / ".github" / "ci.yml").write_text("run: recordAudio\n")
    (root / "linked-file.txt").symlink_to(outside / "notes.txt")
    (root / "linked-dir").symlink_to(outside)
    return root


def _matched_files(output: str) -> set[str]:
    return {line.split(":", 1)[0] for line in output.splitlines()}


def test_search_finds_every_caller_of_a_symbol_across_the_tree(tree: Path) -> None:
    output = tree_tools.call_tool(tree, "search", {"pattern": r"recordAudio\("})

    assert _matched_files(output) == {
        "support/audio.ts",
        "steps/mic.steps.ts",
        "steps/nested/switch.steps.ts",
    }
    assert "steps/mic.steps.ts:2:await recordAudio();" in output.splitlines()


def test_search_narrows_by_path_and_glob(tree: Path) -> None:
    under_steps = tree_tools.call_tool(tree, "search", {"pattern": "recordAudio", "path": "steps"})
    only_markdown = tree_tools.call_tool(tree, "search", {"pattern": "recordAudio", "glob": "*.md"})
    nested_glob = tree_tools.call_tool(
        tree, "search", {"pattern": "recordAudio", "glob": "steps/**/*.steps.ts"}
    )

    assert _matched_files(under_steps) == {
        "steps/mic.steps.ts",
        "steps/nested/switch.steps.ts",
        "steps/README.md",
    }
    assert _matched_files(only_markdown) == {"steps/README.md"}
    assert _matched_files(nested_glob) == {"steps/mic.steps.ts", "steps/nested/switch.steps.ts"}


def test_search_reads_tracked_dotfiles(tree: Path) -> None:
    output = tree_tools.call_tool(tree, "search", {"pattern": "recordAudio", "path": ".github"})

    assert _matched_files(output) == {".github/ci.yml"}


def test_find_files_lists_paths_matching_a_glob(tree: Path) -> None:
    output = tree_tools.call_tool(tree, "find_files", {"glob": "*.steps.ts"})

    assert set(output.splitlines()) == {"steps/mic.steps.ts", "steps/nested/switch.steps.ts"}


def test_list_directory_marks_subdirectories(tree: Path) -> None:
    output = tree_tools.call_tool(tree, "list_directory", {"path": "steps"})

    assert output.splitlines() == ["README.md", "mic.steps.ts", "nested/"]


@pytest.mark.parametrize("tool", ["search", "find_files", "list_directory"])
@pytest.mark.parametrize("path", ["..", "../outside", "steps/../../outside", "linked-dir", "/"])
def test_a_path_that_leaves_the_tree_is_refused(tree: Path, tool: str, path: str) -> None:
    arguments = {"pattern": "recordAudio", "glob": "*", "path": path}

    with pytest.raises(tree_tools.TreeToolError):
        tree_tools.call_tool(tree, tool, arguments)


def test_search_does_not_read_through_links_that_leave_the_tree(tree: Path) -> None:
    whole_tree = tree_tools.call_tool(tree, "search", {"pattern": "mentioned outside"})
    listed = tree_tools.call_tool(tree, "find_files", {"glob": "*.txt"})

    assert "mentioned outside" not in whole_tree
    assert "notes.txt" not in listed
    with pytest.raises(tree_tools.TreeToolError):
        tree_tools.call_tool(
            tree, "search", {"pattern": "mentioned outside", "path": "linked-file.txt"}
        )


def test_oversized_output_is_cut_short_and_says_so(tmp_path: Path) -> None:
    lines = [f"needle {index}" for index in range(2000)]
    (tmp_path / "big.txt").write_text("\n".join(lines) + "\n")
    full = tree_tools.call_tool(tmp_path, "search", {"pattern": "needle"}, max_bytes=10**7)

    cut = tree_tools.call_tool(tmp_path, "search", {"pattern": "needle"}, max_bytes=500)

    assert len(full.splitlines()) == len(lines)
    *kept, notice = cut.splitlines()
    assert kept
    assert set(kept) < set(full.splitlines())
    assert notice not in full.splitlines()
    assert len(cut) < 1000


def test_a_search_that_outlives_the_timeout_is_stopped(tmp_path: Path) -> None:
    (tmp_path / "slow.txt").write_text("a" * 40 + "\n")

    # Catastrophic backtracking: this pattern would not finish in the lifetime of the test run.
    with pytest.raises(tree_tools.TreeToolError):
        tree_tools.call_tool(tmp_path, "search", {"pattern": "(a+)+$x"}, timeout=1)


@pytest.mark.parametrize("tool", ["run_command", "write_file", "edit_file"])
def test_only_the_read_only_tools_exist(tree: Path, tool: str) -> None:
    arguments = {"CommandLine": "touch pwned", "Path": "pwned", "content": "x"}

    with pytest.raises(tree_tools.TreeToolError):
        tree_tools.call_tool(tree, tool, arguments)

    assert not (tree / "pwned").exists()


def test_an_invalid_pattern_is_reported_to_the_reviewer(tree: Path) -> None:
    with pytest.raises(tree_tools.TreeToolError):
        tree_tools.call_tool(tree, "search", {"pattern": "("})


def _serve(tree: Path, *requests: dict[str, Any]) -> list[dict[str, Any]]:
    stdin = io.StringIO("".join(json.dumps(request) + "\n" for request in requests))
    stdout = io.StringIO()
    tree_tools.serve(tree, stdin=stdin, stdout=stdout)
    return [json.loads(line) for line in stdout.getvalue().splitlines()]


def _call(request_id: int, name: str, arguments: dict[str, object]) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }


def test_server_answers_tool_calls_and_reports_refusals_as_tool_errors(tree: Path) -> None:
    listing, found, refused = _serve(
        tree,
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        _call(2, "search", {"pattern": "recordAudio", "path": "support"}),
        _call(3, "search", {"pattern": "recordAudio", "path": ".."}),
    )

    offered = {tool["name"] for tool in listing["result"]["tools"]}
    for name in offered:
        # Every advertised tool is one the server will actually run.
        (answer,) = _serve(tree, _call(9, name, {"pattern": "x", "glob": "*"}))
        assert answer["result"]["isError"] is False
    assert found["id"] == 2
    assert found["result"]["isError"] is False
    assert "support/audio.ts:1:" in found["result"]["content"][0]["text"]
    assert refused["id"] == 3
    assert refused["result"]["isError"] is True
