from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from review_workflow.extract_result import NormalizedFinding


@dataclass(frozen=True)
class Finding:
    id: str
    file: str
    line: int
    priority: str
    severity: str
    specialist: str
    title: str
    issue: str
    comment_body: str
    blocking: bool

    @classmethod
    def from_json(cls, data: NormalizedFinding) -> Finding:
        return cls(
            id=data.id,
            file=data.file,
            line=data.line,
            priority=data.priority,
            severity=data.severity,
            specialist=data.specialist,
            title=data.title or "Review finding",
            issue=data.issue,
            comment_body=data.comment_body,
            blocking=data.blocking,
        )


@dataclass(frozen=True)
class SpecialistResult:
    specialist: str
    status: str
    findings: tuple[Finding, ...]
    result: str = ""
    reason: str | None = None


@dataclass(frozen=True)
class DiffPosition:
    path: str
    line: int
    side: str
    text: str


@dataclass(frozen=True)
class UnpostedFinding:
    finding: Finding
    reason: str
