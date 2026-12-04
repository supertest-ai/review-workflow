"""The required-cache declaration's grammar, which every reader reaches here.

A pull request body carries this marker so CI can require one exact packet.
A reader holding its own copy of the grammar can disagree with the publisher,
and then CI calls a freshly published marker malformed: that fails a required
job with no finding anyone can act on.

The CI arg script reads a body before any virtualenv exists, so it runs this
module as a script rather than importing it:

.. code-block:: bash

    python3 -m review_workflow.required_marker parse <pr-body-path>

Nothing here imports beyond :mod:`re`, which is what a bare interpreter on a
runner can satisfy from the staged source tree.
"""

from __future__ import annotations

import re
import sys

PREFIX = "<!-- review-workflow-cache-required:v1 "
"""What makes a line a declaration at all, well-formed or not."""

CANDIDATE_RE = re.compile(
    r"^[ \t]*<!-- review-workflow-cache-required:v1(?:[ \t]|-->)",
    re.MULTILINE,
)
"""Anything claiming to be a declaration, well-formed or not.

Separate from the grammar so a malformed second declaration counts. Matching
only the grammar would leave one valid declaration speaking for a body that
offers two.
"""

RE = re.compile(
    r"^[ \t]*<!-- review-workflow-cache-required:v1 "
    r"head=([a-f0-9]{40}) tree=([a-f0-9]{40}) base=([a-f0-9]{40}) task=([a-f0-9]{8}) "
    r"packet=([a-f0-9]{64}) -->[ \t]*$",
    re.MULTILINE,
)
"""The grammar — the commit, the tree it carries, the merge base, the Moon task
hash, and the digest of the published packet files."""

_FIELDS = ("head", "tree", "base", "task", "packet")


def render(*, head: str, tree: str, base: str, task: str, packet: str) -> str:
    """The declaration for this packet, or a loud refusal.

    Validated by the same grammar that reads it, so an inexact value fails
    here rather than reaching a pull request body that CI will reject.
    """

    marker = f"{PREFIX}head={head} tree={tree} base={base} task={task} packet={packet} -->"
    if RE.fullmatch(marker) is None:
        raise ValueError(f"refusing to render an inexact required-cache declaration: {marker}")
    return marker


def parse(body: str) -> dict[str, str] | None:
    """The one declaration this body carries, or :data:`None` for none at all.

    A body carrying more than one declaration, or one that does not match the
    grammar, raises: the caller requires exactly one packet, and cannot pick.
    """

    candidates = CANDIDATE_RE.findall(body)
    if not candidates:
        return None
    matches = RE.findall(body)
    if len(candidates) != 1 or len(matches) != 1:
        raise ValueError("expected one well-formed required-cache declaration")
    return dict(zip(_FIELDS, matches[0], strict=True))


def _main(argv: list[str]) -> int:
    """The shell entrypoint. Prints :code:`key=value` lines for the CI steps to read."""

    if argv[:1] == ["render"]:
        values = dict(
            pair.split("=", 1) for pair in (arg.lstrip("-") for arg in argv[1:]) if "=" in pair
        )
        missing = [name for name in _FIELDS if name not in values]
        if missing:
            print(f"render requires --{' --'.join(missing)}", file=sys.stderr)
            return 64
        print(render(**values))  # type: ignore[arg-type]
        return 0
    if argv[:1] == ["parse"] and len(argv) == 2:
        with open(argv[1], encoding="utf-8") as handle:
            body = handle.read()
        declaration = parse(body)
        if declaration is None:
            print("required=false")
            return 0
        print("required=true")
        for name in _FIELDS:
            suffix = "_hash" if name == "task" else "_sha256" if name == "packet" else ""
            print(f"expected_{name}{suffix}={declaration[name]}")
        return 0
    print(
        "usage: render --head H --tree T --base B --task T --packet P | parse BODY", file=sys.stderr
    )
    return 64


if __name__ == "__main__":
    try:
        raise SystemExit(_main(sys.argv[1:]))
    except ValueError as error:
        print(error, file=sys.stderr)
        raise SystemExit(64) from error
