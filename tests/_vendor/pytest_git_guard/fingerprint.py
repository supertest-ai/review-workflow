from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from pytest_git_guard.environment import git_tool_env

_SAFETY_KEYS = frozenset(
    {
        "core.bare",
        "core.worktree",
        "core.hookspath",
        "extensions.worktreeconfig",
        "user.name",
        "user.email",
    }
)

# Constraint: git rewrites refs and config by temp file and rename, so the inode changes on every rewrite.
StatTriple = tuple[int, int, int]


def _contents(path: Path) -> bytes | None:
    if not path.exists():
        return None
    return path.read_bytes()


def _stat(path: Path) -> StatTriple | None:
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (info.st_size, info.st_mtime_ns, info.st_ino)


# Constraint: git keeps these ref namespaces in each worktree's own git dir, and scripts/wt-stash.sh writes refs/worktree.
_PER_WORKTREE_REF_NAMESPACES = ("worktree", "bisect", "rewritten")

# Constraint: git keeps one refs/stash, shared by every worktree of the repo.
_STASH_REF = "refs/stash"


def _head_ref(head_bytes: bytes | None) -> str | None:
    if head_bytes is None:
        return None
    text = head_bytes.decode("utf-8", errors="replace").strip()
    if not text.startswith("ref: "):
        return None
    return text.removeprefix("ref: ").strip() or None


def _owned_refs(paths: _CheckoutPaths, head_bytes: bytes | None) -> dict[str, bytes | None]:
    # Constraint: every worktree's branches share one refs/heads, and git checks a branch out in one worktree only.
    # Constraint: git rewrites a ref by temp file and rename, so its stat moves when its contents do not.
    owned: dict[str, bytes | None] = {}
    branch = _head_ref(head_bytes)
    if branch is not None:
        owned[branch] = _contents(paths.common_dir / branch)
    owned[_STASH_REF] = _contents(paths.common_dir / _STASH_REF)
    for namespace in _PER_WORKTREE_REF_NAMESPACES:
        root = paths.git_dir / "refs" / namespace
        for directory, _dirnames, filenames in os.walk(root):
            for name in filenames:
                path = Path(directory) / name
                refname = f"refs/{path.relative_to(paths.git_dir / 'refs').as_posix()}"
                owned[refname] = _contents(path)
    return owned


def _read_ref_value(checkout: Path, refname: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "--verify", "--quiet", refname],
        env=git_tool_env(),
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


@cache
def _owned_ref_baseline(
    checkout: Path, refnames: tuple[str, ...]
) -> tuple[tuple[str, str | None], ...]:
    return tuple((refname, _read_ref_value(checkout, refname)) for refname in refnames)


@dataclass(frozen=True)
class _CheckoutPaths:
    checkout: Path
    common_dir: Path
    git_dir: Path
    common_config: Path
    worktree_config: Path
    shallow_file: Path


@cache
def _resolve(checkout: Path) -> _CheckoutPaths | None:
    env = git_tool_env()
    env.update(
        {
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_PAGER": "cat",
        }
    )

    def inspect(*args: str) -> str | None:
        result = subprocess.run(
            ["git", "-C", str(checkout), *args],
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    top_level = inspect("rev-parse", "--path-format=absolute", "--show-toplevel")
    common_dir = inspect("rev-parse", "--path-format=absolute", "--git-common-dir")
    git_dir = inspect("rev-parse", "--path-format=absolute", "--git-dir")
    worktree_config = inspect(
        "rev-parse", "--path-format=absolute", "--git-path", "config.worktree"
    )
    if top_level is None or common_dir is None or git_dir is None or worktree_config is None:
        return None
    common = Path(common_dir)
    return _CheckoutPaths(
        checkout=Path(top_level),
        common_dir=common,
        git_dir=Path(git_dir),
        common_config=common / "config",
        worktree_config=Path(worktree_config),
        shallow_file=common / "shallow",
    )


def _read_staged_signature(checkout: Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(checkout), "ls-files", "-s"],
        env=git_tool_env(),
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        return None
    return hashlib.sha256(result.stdout).hexdigest()


@cache
def _staged_baseline(checkout: Path) -> str | None:
    return _read_staged_signature(checkout)


def _safety_config_from_bytes(data: bytes | None) -> tuple[tuple[str, str], ...] | None:
    if data is None:
        return None
    # Constraint: configparser misreads git's subsections and include directives.
    with tempfile.NamedTemporaryFile(suffix=".gitconfig") as handle:
        handle.write(data)
        handle.flush()
        result = subprocess.run(
            ["git", "config", "--file", handle.name, "--null", "--list"],
            env=git_tool_env(),
            check=True,
            capture_output=True,
            text=True,
        )
    entries: list[tuple[str, str]] = []
    for record in result.stdout.split("\0"):
        if not record:
            continue
        key, _, value = record.partition("\n")
        if key.lower() in _SAFETY_KEYS:
            entries.append((key.lower(), value))
    return tuple(sorted(entries))


@dataclass(frozen=True)
class CheckoutFingerprint:
    paths: _CheckoutPaths
    common_config_bytes: bytes | None
    worktree_config_bytes: bytes | None
    shallow_bytes: bytes | None
    head_bytes: bytes | None
    owned_refs: tuple[tuple[str, bytes | None], ...]
    index_stat: StatTriple | None
    staged_baseline: str | None
    ref_baseline: tuple[tuple[str, str | None], ...]

    @property
    def checkout(self) -> Path:
        return self.paths.checkout

    @classmethod
    def capture(cls, path: Path) -> CheckoutFingerprint | None:
        paths = _resolve(path.resolve())
        if paths is None:
            return None
        try:
            head_bytes = _contents(paths.git_dir / "HEAD")
            owned = _owned_refs(paths, head_bytes)
            return cls(
                paths=paths,
                common_config_bytes=_contents(paths.common_config),
                worktree_config_bytes=_contents(paths.worktree_config),
                shallow_bytes=_contents(paths.shallow_file),
                head_bytes=head_bytes,
                owned_refs=tuple(sorted(owned.items())),
                index_stat=_stat(paths.git_dir / "index"),
                staged_baseline=_staged_baseline(paths.checkout),
                ref_baseline=_owned_ref_baseline(paths.checkout, tuple(sorted(owned))),
            )
        except (OSError, UnicodeError) as exc:
            raise AssertionError(f"could not capture checkout integrity for {path}: {exc}") from exc

    def _assert_config_unchanged(self, current: CheckoutFingerprint) -> None:
        if current.common_config_bytes == self.common_config_bytes:
            return
        before = _safety_config_from_bytes(self.common_config_bytes)
        after = _safety_config_from_bytes(current.common_config_bytes)
        assert after == before, (
            "safety-sensitive common Git config changed during pytest "
            f"({self.paths.common_config}): {before!r} -> {after!r}"
        )

    def _assert_staged_unchanged(self, current: CheckoutFingerprint) -> None:
        # Constraint: git status rewrites the index to refresh its stat cache.
        if current.index_stat == self.index_stat:
            return
        actual = _read_staged_signature(self.paths.checkout)
        assert actual == self.staged_baseline, (
            "staged content changed during pytest — something ran `git add` against "
            f"the live checkout: {self.paths.checkout}"
        )

    def _assert_refs_unchanged(self, current: CheckoutFingerprint) -> None:
        # Constraint: git gc --auto packs loose refs away without changing what they point at.
        if current.owned_refs == self.owned_refs:
            return
        baseline = dict(self.ref_baseline)
        for refname in sorted({name for name, _ in (*self.owned_refs, *current.owned_refs)}):
            before = baseline.get(refname)
            after = _read_ref_value(self.paths.checkout, refname)
            assert after == before, (
                "refs changed during pytest (stray commit or stash against the live "
                f"checkout): {refname} {before} -> {after}"
            )

    def verify(self) -> None:
        try:
            current = self.capture(self.paths.checkout)
            assert current is not None, (
                f"pytest checkout stopped resolving as a worktree: {self.paths.checkout}"
            )
            self._assert_config_unchanged(current)
            assert current.worktree_config_bytes == self.worktree_config_bytes, (
                f"worktree Git config changed during pytest: {self.paths.worktree_config}"
            )
            assert current.shallow_bytes == self.shallow_bytes, (
                f"shallow boundary changed during pytest: {self.paths.shallow_file}"
            )
            assert current.head_bytes == self.head_bytes, (
                f"HEAD moved during pytest: {self.paths.git_dir / 'HEAD'}"
            )
            self._assert_refs_unchanged(current)
            self._assert_staged_unchanged(current)
        except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
            raise AssertionError(
                f"could not verify checkout integrity for {self.paths.checkout}: {exc}"
            ) from exc
