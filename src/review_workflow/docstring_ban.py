from __future__ import annotations

import ast
import inspect
import itertools
import posixpath
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from review_workflow.comment_ban import comments_in, is_python, readable_sources

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

_MODEL_BASES = frozenset({"pydantic.BaseModel", "pydantic_settings.BaseSettings"})
_MODEL_BASE_FACTORIES = frozenset({"sqlalchemy.orm.declarative_base"})
_DATACLASS_DECORATORS = frozenset({"dataclasses.dataclass", "pydantic.dataclasses.dataclass"})
_COLUMN_FACTORIES = frozenset({"Column", "mapped_column"})
_ATTRS_ENTRY = re.compile(r"^    (\w+): \S.*$")
_ATTRS_CONTINUATION = re.compile(r"^        \S")


@dataclass(frozen=True)
class DocstringFinding:
    path: str
    line: int
    text: str
    problem: str


@dataclass(frozen=True)
class _Docstring:
    line: int
    end_line: int
    text: str
    owner: ast.AST | None


@dataclass(frozen=True)
class _Import:
    relative_base_dir: str | None
    target: str


@dataclass(frozen=True)
class _Module:
    classes: dict[str, ast.ClassDef]
    assignments: dict[str, ast.expr]
    imports: dict[str, _Import]


def _dotted(node: ast.expr) -> str | None:
    if isinstance(node, ast.Call):
        node = node.func
    elif isinstance(node, ast.Subscript):
        node = node.value
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else None


def _module_of(path: str, tree: ast.Module) -> _Module:
    module = _Module({}, {}, {})
    here = posixpath.dirname(path)
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            module.classes[node.name] = node
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            if isinstance(target := node.targets[0], ast.Name):
                module.assignments[target.id] = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            if isinstance(node.target, ast.Name):
                module.assignments[node.target.id] = node.value
        elif isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                module.imports[local] = _Import(None, alias.name if alias.asname else local)
        elif isinstance(node, ast.ImportFrom):
            relative_base_dir = None
            if node.level:
                relative_base_dir = here
                for _ in range(node.level - 1):
                    relative_base_dir = posixpath.dirname(relative_base_dir)
            prefix = f"{node.module}." if node.module else ""
            for alias in node.names:
                module.imports[alias.asname or alias.name] = _Import(
                    relative_base_dir, f"{prefix}{alias.name}"
                )
    return module


class _Models:
    def __init__(self, repo_root: Path, python_files: frozenset[str]) -> None:
        self._root = repo_root
        self._files = python_files
        self._modules: dict[str, _Module | None] = {}

    def _module(self, path: str) -> _Module | None:
        if path not in self._modules:
            try:
                tree = ast.parse((self._root / path).read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
                self._modules[path] = None
            else:
                self._modules[path] = _module_of(path, tree)
        return self._modules[path]

    def _module_file(self, relative_base_dir: str | None, module: str, importer: str) -> str | None:
        stem = module.replace(".", "/")
        suffixes = (f"{stem}.py", f"{stem}/__init__.py") if stem else ("__init__.py",)
        if relative_base_dir is not None:
            paths = (posixpath.normpath(f"{relative_base_dir}/{suffix}") for suffix in suffixes)
            return next((path for path in paths if path in self._files), None)
        if not stem:
            return None
        endings = tuple(f"/{suffix}" for suffix in suffixes)
        candidates = [path for path in self._files if path in suffixes or path.endswith(endings)]
        if not candidates:
            return None
        return max(candidates, key=lambda path: len(posixpath.commonpath([path, importer])))

    def external_name(self, path: str, dotted: str) -> str | None:
        module = self._module(path)
        head, _, rest = dotted.partition(".")
        binding = module.imports.get(head) if module else None
        if binding is None or binding.relative_base_dir is not None:
            return None
        return f"{binding.target}.{rest}" if rest else binding.target

    def names_model(self, path: str, dotted: str, seen: set[tuple[str, str]]) -> bool:
        if (path, dotted) in seen or (module := self._module(path)) is None:
            return False
        seen.add((path, dotted))
        head, _, rest = dotted.partition(".")
        if not rest and head in module.classes:
            return self.is_model(path, module.classes[head], seen)
        if not rest and head in module.assignments:
            factory = _dotted(module.assignments[head])
            return factory is not None and (
                self.external_name(path, factory) in _MODEL_BASE_FACTORIES
            )
        binding = module.imports.get(head)
        if binding is None:
            return False
        parts = [*binding.target.split("."), *(rest.split(".") if rest else [])]
        if binding.relative_base_dir is None and ".".join(parts) in _MODEL_BASES:
            return True
        for module_length in range(len(parts) - 1, -1, -1):
            module_name = ".".join(parts[:module_length])
            target = self._module_file(binding.relative_base_dir, module_name, path)
            if target is not None:
                return self.names_model(target, ".".join(parts[module_length:]), seen)
        return False

    def is_model(self, path: str, cls: ast.ClassDef, seen: set[tuple[str, str]]) -> bool:
        for decorator in cls.decorator_list:
            name = _dotted(decorator)
            if name and self.external_name(path, name) in _DATACLASS_DECORATORS:
                return True
        return any(
            (name := _dotted(base)) is not None and self.names_model(path, name, seen)
            for base in cls.bases
        )


def _fields(cls: ast.ClassDef) -> set[str]:
    fields: set[str] = set()
    for statement in cls.body:
        if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            fields.add(statement.target.id)
        elif isinstance(statement, ast.Assign):
            factory = _dotted(statement.value)
            if factory and factory.rsplit(".", 1)[-1] in _COLUMN_FACTORIES:
                fields.update(t.id for t in statement.targets if isinstance(t, ast.Name))
    return fields


def _attrs_problem(docstring: str, cls: ast.ClassDef) -> str | None:
    lines = inspect.cleandoc(docstring).split("\n")
    if len(lines) < 4:
        return "a model docstring takes the Attrs: form"
    summary, separator, heading, *entries = lines
    if (
        not summary.strip()
        or separator != ""
        or heading != "Attrs:"
        or not _ATTRS_ENTRY.match(entries[0])
        or not all(_ATTRS_ENTRY.match(e) or _ATTRS_CONTINUATION.match(e) for e in entries)
    ):
        return "a model docstring takes the Attrs: form"
    fields = _fields(cls)
    for entry in entries:
        if (match := _ATTRS_ENTRY.match(entry)) and match.group(1) not in fields:
            return f"Attrs: entry {match.group(1)!r} names no field of {cls.name}"
    return None


def _docstrings(tree: ast.Module) -> list[_Docstring]:
    found: list[_Docstring] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            text = ast.get_docstring(node, clean=False)
            if text is not None:
                first = node.body[0]
                found.append(_Docstring(first.lineno, first.end_lineno or first.lineno, text, node))
        for body in (getattr(node, field, None) for field in ("body", "orelse", "finalbody")):
            if not isinstance(body, list):
                continue
            for statement, following in itertools.pairwise(body):
                if (
                    isinstance(statement, ast.Assign | ast.AnnAssign | ast.TypeAlias)
                    and isinstance(following, ast.Expr)
                    and isinstance(following.value, ast.Constant)
                    and isinstance(following.value.value, str)
                ):
                    end = following.end_lineno or following.lineno
                    found.append(_Docstring(following.lineno, end, following.value.value, None))
    return found


def findings_in(path: str, source: str, models: _Models) -> list[DocstringFinding]:
    found: list[DocstringFinding] = []
    if not is_python(path, source):
        for comment in comments_in(path, source) or []:
            jsdoc = comment.text.startswith("/**") and not comment.text.startswith("/**/")
            if jsdoc:
                first = comment.text.split("\n")[0].strip()
                found.append(DocstringFinding(path, comment.line, first, "JSDoc"))
        return found
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return found
    for docstring in _docstrings(tree):
        problem = "docstring"
        owner = docstring.owner
        if isinstance(owner, ast.ClassDef) and models.is_model(path, owner, set()):
            problem = _attrs_problem(docstring.text, owner)
            if problem is None:
                continue
        first = next((line.strip() for line in docstring.text.split("\n") if line.strip()), "")
        found.append(DocstringFinding(path, docstring.line, first, problem))
    return sorted(found, key=lambda finding: finding.line)


def find(
    repo_root: Path, paths: Iterable[str], *, python_files: frozenset[str]
) -> list[DocstringFinding]:
    models = _Models(repo_root, python_files)
    found: list[DocstringFinding] = []
    for path, source in readable_sources(repo_root, paths):
        found.extend(findings_in(path, source, models))
    return found
