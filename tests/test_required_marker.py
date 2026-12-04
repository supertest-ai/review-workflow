from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from review_workflow import required_marker

PACKAGE_ROOT = Path(__file__).parents[1]
HEAD = "a" * 40
TREE = "d" * 40
BASE = "b" * 40
PACKET = "c" * 64


def _rendered() -> str:
    return required_marker.render(head=HEAD, tree=TREE, base=BASE, task="1234abcd", packet=PACKET)


def test_a_rendered_declaration_reads_back_with_the_values_it_was_given() -> None:
    values = {"head": HEAD, "tree": TREE, "base": BASE, "task": "1234abcd", "packet": PACKET}

    assert required_marker.parse(f"## Summary\n\n{required_marker.render(**values)}\n") == values


def test_an_inexact_value_is_refused_before_it_reaches_a_pull_request() -> None:
    """A short SHA renders nothing: CI would read the result as malformed.

    There it costs a required job with no finding to act on, so the producer
    is the place that has to fail.
    """

    with pytest.raises(ValueError):
        required_marker.render(head="abc123", tree=TREE, base=BASE, task="1234abcd", packet=PACKET)


def test_a_body_with_no_declaration_is_not_an_error() -> None:
    assert required_marker.parse("## Summary\n\nAn ordinary pull request.\n") is None


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(f"{_rendered()}\n{_rendered()}\n", id="two-well-formed"),
        pytest.param(
            f"{_rendered()}\n<!-- review-workflow-cache-required:v1 malformed -->\n",
            id="one-well-formed-and-one-not",
        ),
        pytest.param("<!-- review-workflow-cache-required:v1 head=abc -->\n", id="malformed-alone"),
    ],
)
def test_a_body_that_disagrees_with_itself_is_refused(body: str) -> None:
    """One packet is required, so a body offering a choice is not a declaration."""

    with pytest.raises(ValueError):
        required_marker.parse(body)


def test_the_shell_entrypoint_runs_on_a_bare_interpreter(tmp_path: Path) -> None:
    """The CI scripts call this as a script, with no virtualenv to import from.

    Running it with the source tree on :code:`PYTHONPATH` and nothing else is what
    those callers do, so a dependency added to this module would fail here
    rather than on a runner.
    """

    body = tmp_path / "body.md"
    body.write_text(f"## Review\n\n{_rendered()}\n")
    env = {
        "PATH": os.environ["PATH"],
        "PYTHONPATH": str(PACKAGE_ROOT / "src"),
        "PYTHONNOUSERSITE": "1",
    }
    parsed = subprocess.run(
        [sys.executable, "-S", "-m", "review_workflow.required_marker", "parse", str(body)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert parsed.returncode == 0, parsed.stderr
    assert f"expected_tree={TREE}" in parsed.stdout
