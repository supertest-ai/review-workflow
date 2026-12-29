from __future__ import annotations

import bisect
import functools
import io
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pygments.lexer import Lexer, include, inherit
from pygments.lexers import get_lexer_by_name
from pygments.lexers.javascript import JavascriptLexer
from pygments.token import Comment, Punctuation, String

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

CONSTRAINT_PREFIX = "Constraint:"
_LEXER_BY_SUFFIX = {
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "jsx",
    ".sh": "bash",
    ".bash": "bash",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".toml": "toml",
    ".rs": "rust",
    ".go": "go",
    ".fish": "fish",
    ".lua": "lua",
}
_PYTHON = "python"
_LEXER_BY_SHEBANG = (
    (re.compile(r"#!.*\bfish\b"), "fish"),
    (re.compile(r"#!.*\b(?:ba|z|da)?sh\b"), "bash"),
    (re.compile(r"#!.*\b(?:python[\d.]*|uv run)\b"), _PYTHON),
)
_CHEZMOI_TEMPLATE_SUFFIX = ".tmpl"
_TEMPLATE_COMMENT = re.compile(r"(?<=\{\{)(?:- )?/\*.*?\*/", re.DOTALL)
_DIRECTIVE = re.compile(
    r"noqa\b|(?:type|ty):\s*ignore|pyright:|mypy:|ruff:|fmt:\s*(?:off|on|skip)|pragma:"
    r"|isort:|(?:-\*-\s*)?(?:en)?coding[:=]|shellcheck\s|eslint-(?:disable|enable)"
    r"|biome-ignore|prettier-ignore|@ts-(?:ignore|expect-error|nocheck|check)\b"
    r"|<reference\s|@vite-ignore|syntax=|escape=|check=|hadolint\s|@?\s*sourceMappingURL="
    r"|Entire CLI (?:hooks|extension)\b"
)
_MISE_TASK_DIRECTIVE = re.compile(r"(?:MISE|USAGE)\s")
_DIRECTIVE_BY_LANGUAGE = {
    "bash": _MISE_TASK_DIRECTIVE,
    "fish": _MISE_TASK_DIRECTIVE,
    _PYTHON: _MISE_TASK_DIRECTIVE,
    "go": re.compile(r"go:\w|nolint\b"),
    "lua": re.compile(r"@(?:type|param|return|diagnostic)\b"),
}
_LEADING_COMMENT_SYNTAX = re.compile(r"^(?:--\[=*\[|[\s#/*!-])+")


@dataclass(frozen=True)
class CommentFinding:
    path: str
    line: int
    text: str


@dataclass(frozen=True)
class _Comment:
    line: int
    end_line: int
    text: str
    own_line: bool


def _is_dockerfile(name: str) -> bool:
    return name == "Dockerfile" or name.startswith("Dockerfile.") or name.endswith(".Dockerfile")


@functools.cache
def _lexer(name: str) -> Lexer:
    lexer = get_lexer_by_name(name)
    if not isinstance(lexer, JavascriptLexer):
        return lexer
    # Constraint: Pygments lexes a `/` after `=>` as division, so a regex there would read as a
    # comment. It skips comments among JSX attributes, so a `>` inside one would close the tag.
    tokens: dict[str, list[object]] = {"root": [(r"=>", Punctuation, "slashstartsregex"), inherit]}
    if "tag" in lexer.tokens:
        tokens["tag"] = [include("commentsandwhitespace"), inherit]
    return type(type(lexer).__name__, (type(lexer),), {"tokens": tokens})()


def _language(path: str, source: str) -> str | None:
    suffix = Path(path).suffix
    if suffix == ".py":
        return _PYTHON
    if suffix in _LEXER_BY_SUFFIX:
        return _LEXER_BY_SUFFIX[suffix]
    if suffix:
        return None
    return next(
        (language for pattern, language in _LEXER_BY_SHEBANG if pattern.match(source)), None
    )


def _host_language(path: str, source: str) -> str | None:
    return _language(path.removesuffix(_CHEZMOI_TEMPLATE_SUFFIX), source)


def is_python(path: str, source: str) -> bool:
    return _host_language(path, source) == _PYTHON


def _python_comments(source: str) -> list[_Comment]:
    try:
        return list(_tokenized_python_comments(source))
    except (tokenize.TokenError, SyntaxError):
        return list(_lexed_comments(_lexer(_PYTHON), source))


def _tokenized_python_comments(source: str) -> Iterator[_Comment]:
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            line = token.start[0]
            own_line = not token.line[: token.start[1]].strip()
            yield _Comment(line, line, token.string, own_line)


def _dockerfile_comments(source: str) -> Iterator[_Comment]:
    for number, text in enumerate(source.split("\n"), start=1):
        if text.lstrip().startswith("#"):
            yield _Comment(number, number, text.strip(), own_line=True)


def _template_comments(source: str) -> Iterator[_Comment]:
    for match in _TEMPLATE_COMMENT.finditer(source):
        line = source.count("\n", 0, match.start()) + 1
        text = match[0].removeprefix("- ")
        line_start = source.rfind("\n", 0, match.start()) + 1
        own_line = source[line_start : match.start()].strip() == "{{"
        yield _Comment(line, line + text.count("\n"), text, own_line)


def _lexed_comments(lexer: Lexer, source: str) -> Iterator[_Comment]:
    line_starts = [0, *(match.end() for match in re.finditer("\n", source))]
    for offset, token_type, value in lexer.get_tokens_unprocessed(source):
        if token_type in Comment.Preproc or (
            token_type not in Comment and token_type not in String.Doc
        ):
            continue
        line = bisect.bisect_right(line_starts, offset)
        text = value.rstrip("\n")
        own_line = not source[line_starts[line - 1] : offset].strip()
        yield _Comment(line, line + text.count("\n"), text, own_line)


def _host_language_comments(path: str, source: str) -> list[_Comment] | None:
    if _is_dockerfile(Path(path).name):
        return list(_dockerfile_comments(source))
    language = _language(path, source)
    if language is None:
        return None
    if language == _PYTHON:
        return _python_comments(source)
    return list(_lexed_comments(_lexer(language), source))


def comments_in(path: str, source: str) -> list[_Comment] | None:
    if not path.endswith(_CHEZMOI_TEMPLATE_SUFFIX):
        return _host_language_comments(path, source)
    host = _host_language_comments(path.removesuffix(_CHEZMOI_TEMPLATE_SUFFIX), source)
    return sorted([*_template_comments(source), *(host or [])], key=lambda comment: comment.line)


def _is_exempt_text(comment: _Comment) -> bool:
    text = comment.text
    if comment.line == 1 and text.startswith("#!"):
        return True
    return text.startswith(("/**", "/*!")) and not text.startswith("/**/")


def _is_directive(body: str, language: str | None) -> bool:
    if _DIRECTIVE.match(body):
        return True
    own = _DIRECTIVE_BY_LANGUAGE.get(language) if language else None
    return own is not None and own.match(body) is not None


def findings_in(path: str, source: str) -> list[CommentFinding]:
    language = _host_language(path, source)
    found: list[CommentFinding] = []
    previous: _Comment | None = None
    allowed = False
    for comment in comments_in(path, source) or []:
        if _is_exempt_text(comment):
            previous = None
            continue
        body = _LEADING_COMMENT_SYNTAX.sub("", comment.text)
        directive = _is_directive(body, language)
        continues = (
            comment.own_line
            and previous is not None
            and previous.own_line
            and previous.end_line == comment.line - 1
        )
        if not continues:
            allowed = directive or body.startswith(CONSTRAINT_PREFIX)
        previous = comment
        if not (allowed or directive):
            found.append(CommentFinding(path, comment.line, comment.text.split("\n")[0].strip()))
    return found


def readable_sources(repo_root: Path, paths: Iterable[str]) -> Iterator[tuple[str, str]]:
    for path in paths:
        try:
            yield path, (repo_root / path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue


def find(repo_root: Path, paths: Iterable[str]) -> list[CommentFinding]:
    found: list[CommentFinding] = []
    for path, source in readable_sources(repo_root, paths):
        found.extend(findings_in(path, source))
    return found
