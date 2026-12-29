from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pytest_git_guard import GitSandbox
from review_workflow import docstring_ban

if TYPE_CHECKING:
    from pathlib import Path

_ATTRS = '    """A visit.\n\n    Attrs:\n        count: how many.\n    """\n'
_DATACLASS = (
    f"from dataclasses import dataclass\n\n\n@dataclass\nclass Visit:\n{_ATTRS}    count: int\n"
)
_PYDANTIC_BASE = "from pydantic import BaseModel\n\n\nclass Base(BaseModel):\n    pass\n"


def _model(base_import: str) -> str:
    return f"{base_import}\n\n\nclass Visit(Base):\n{_ATTRS}    count: int\n"


@pytest.mark.parametrize(
    ("before", "after", "flagged"),
    [
        (
            {},
            {"app.py": '"""The app."""\n\n\ndef f():\n    """Do it."""\n'},
            [("app.py", 1), ("app.py", 5)],
        ),
        ({"app.py": '"""The app."""\n'}, {"app.py": '"""The app."""\nx = 1\n'}, [("app.py", 1)]),
        ({}, {"app.py": 'X = 1\n"""The count."""\n'}, [("app.py", 2)]),
        ({}, {"app.py": 'class A:\n    x: int = 1\n    """The count."""\n'}, [("app.py", 3)]),
        ({}, {"app.py": _DATACLASS}, []),
        (
            {},
            {
                "app.py": _DATACLASS.replace(
                    "@dataclass", "@dataclasses.dataclass(frozen=True)"
                ).replace("from dataclasses import dataclass", "import dataclasses")
            },
            [],
        ),
        ({}, {"app.py": _DATACLASS.replace("count: int\n", "total: int\n")}, [("app.py", 6)]),
        ({}, {"app.py": _DATACLASS.replace("Attrs:", "Attributes:")}, [("app.py", 6)]),
        ({}, {"app.py": _DATACLASS.replace("@dataclass\n", "\n")}, [("app.py", 6)]),
        (
            {"pkg/base.py": _PYDANTIC_BASE},
            {"pkg/models.py": _model("from pkg.base import Base")},
            [],
        ),
        (
            {"pkg/__init__.py": "", "pkg/base.py": _PYDANTIC_BASE},
            {"pkg/models.py": _model("from .base import Base")},
            [],
        ),
        (
            {"pkg/base.py": "class Base:\n    pass\n"},
            {"pkg/models.py": _model("from pkg.base import Base")},
            [("pkg/models.py", 5)],
        ),
        ({}, {"pkg/models.py": _model("from elsewhere import Base")}, [("pkg/models.py", 5)]),
        (
            {"db.py": "from sqlalchemy.orm import declarative_base\n\nBase = declarative_base()\n"},
            {
                "models.py": _model("from sqlalchemy import Column\nfrom db import Base").replace(
                    "count: int", "count = Column()"
                )
            },
            [],
        ),
        ({}, {"bin/run": '#!/usr/bin/env python3\n"""Print it."""\n'}, [("bin/run", 2)]),
        ({}, {"app.ts": "/** The visit count. */\nconst a = 1;\n/*! MIT */\n"}, [("app.ts", 1)]),
    ],
)
def test_docstrings_in_changed_files(
    tmp_path: Path, before: dict[str, str], after: dict[str, str], flagged: list[tuple[str, int]]
) -> None:
    sandbox = GitSandbox.create(tmp_path / "sbx")
    sandbox.write("README", "base\n")
    for path, source in before.items():
        sandbox.write(path, source)
    sandbox.commit("base")
    for path, source in after.items():
        sandbox.write(path, source)
        sandbox.run("add", path)

    found = docstring_ban.find(
        sandbox.path, sorted(after), python_files=frozenset({**before, **after})
    )

    assert [(finding.path, finding.line) for finding in found] == flagged
