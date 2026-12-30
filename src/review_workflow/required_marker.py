from __future__ import annotations

import re
import sys

PREFIX = "<!-- review-workflow-cache-required:v1 "
CANDIDATE_RE = re.compile(
    r"^[ \t]*<!-- review-workflow-cache-required:v1(?:[ \t]|-->)",
    re.MULTILINE,
)
DECLARATION_RE = re.compile(
    r"^[ \t]*<!-- review-workflow-cache-required:v1 "
    r"head=(?P<head>[a-f0-9]{40}) tree=(?P<tree>[a-f0-9]{40}) base=(?P<base>[a-f0-9]{40}) "
    r"task=(?P<task>[a-f0-9]{8}) packet=(?P<packet>[a-f0-9]{64}) -->[ \t]*$",
    re.MULTILINE,
)
_FIELDS = ("head", "tree", "base", "task", "packet")


def render(*, head: str, tree: str, base: str, task: str, packet: str) -> str:
    marker = f"{PREFIX}head={head} tree={tree} base={base} task={task} packet={packet} -->"
    if DECLARATION_RE.fullmatch(marker) is None:
        raise ValueError(f"refusing to render an inexact required-cache declaration: {marker}")
    return marker


def parse(body: str) -> dict[str, str] | None:
    candidates = CANDIDATE_RE.findall(body)
    if not candidates:
        return None
    matches = list(DECLARATION_RE.finditer(body))
    if len(candidates) != 1 or len(matches) != 1:
        raise ValueError("expected one well-formed required-cache declaration")
    return matches[0].groupdict()


def _main(argv: list[str]) -> int:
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
