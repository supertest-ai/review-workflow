"""Read-only fingerprint for the checkout hosting a pytest session.

Captured before and verified after EVERY test by the autouse
:func:`~pytest_git_guard.plugin.preserve_host_checkout` fixture, so its cost is multiplied by the whole
repo's test count. It is therefore built to touch the filesystem and nothing
else: no subprocess on the hot path.

Two decisions carry that:

* **Paths are resolved once per checkout.** :code:`git rev-parse` is the only way
  to locate the common dir and worktree config, but the answers are invariant
  for a session, so they are memoised. The previous version re-derived them on
  every capture AND again inside every verify — ~11 subprocesses per test,
  measured at 96ms, which on a 691-test lane is over a minute of pure overhead.

* **Comparison is bytes and stat, not parsed state.** A safety-key diff needs
  :code:`git config`, so that runs only when the raw config bytes already differ —
  the expensive call happens to explain a failure, never to detect one.

Staged content uses the same two-tier trick. :code:`git status` rewrites
:code:`.git/index` to refresh its stat cache, so the index file moving is NOT
evidence of a :code:`git add` — treating it as such would fail any test that merely
reads repository status. The hot path therefore only stats the index; when that
moves, one :code:`git ls-files -s` decides whether the staged entries actually
changed. Verified both ways: status moves the index and leaves the signature
identical; :code:`git add` changes it.

Refs are scoped to what the checkout OWNS, and that is the load-bearing word.
Every worktree of a repo shares one :code:`.git`, so :code:`refs/heads`, :code:`refs/tags`
and :code:`refs/remotes` hold every branch and every remote-tracking ref on the
machine — measured here, 143 of the 145 refs visible from a given checkout
belong to a different worktree. Watching that tree meant any sibling's commit,
and more often any :code:`git fetch` from a hook or :code:`gh`, failed the next test of
an innocent session. So the fingerprint names its own refs instead: the branch
:code:`HEAD` points at, the per-worktree
:code:`refs/worktree`/:code:`bisect`/:code:`rewritten`
namespaces from its own git dir, and :code:`refs/stash` — the one shared ref kept
deliberately, because a bare :code:`git stash` is repo-wide damage and catching it
is the whole point of :path:`/scripts/wt-stash.sh`.

Consequence worth knowing: a test that creates a stray BRANCH in the live
checkout is no longer caught. Distinguishing our stray branch from a sibling's
legitimate one is not possible from refs alone, and paying a false failure on
every concurrent session is the worse trade — a littered branch name is
recoverable, a red suite nobody can attribute is not.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from pytest_git_guard.environment import git_tool_env

# ``user.*`` earns its place alongside the repository-shape keys because a write
# there is invisible in every other channel this fingerprint watches — the
# working tree, the index and the refs are all untouched — while every later
# commit in the checkout silently carries somebody else's name. Matching it costs
# nothing on the hot path: the filter runs only once the config bytes have
# already moved.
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

# (size, mtime_ns, inode). Git writes refs and config atomically via temp file
# plus rename, so the inode alone changes on any rewrite — no content hashing,
# and no cost proportional to file size.
StatTriple = tuple[int, int, int]


def _contents(path: Path) -> bytes | None:
    """Read a guarded file, distinguishing "absent" from "unreadable".

    Absent is legitimate — a worktree config or shallow file often does not
    exist. Present-but-unreadable is an environment failure, and swallowing it
    would silently retire the guard for that file, which is precisely the
    silent-degradation this plugin exists to prevent. So it propagates.
    """
    if not path.exists():
        return None
    return path.read_bytes()


def _stat(path: Path) -> StatTriple | None:
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (info.st_size, info.st_mtime_ns, info.st_ino)


# Git keeps these ref namespaces in the worktree's OWN git dir; everything else
# — branches, tags, remotes, stash — is common storage shared by every worktree
# of the repo. ``refs/worktree/*`` is the namespace ``scripts/wt-stash.sh``
# writes to, which is why it must be covered.
_PER_WORKTREE_REF_NAMESPACES = ("worktree", "bisect", "rewritten")

# The one shared ref a session may never touch. A bare ``git stash`` writes here
# and there is exactly one across the whole repo, so a stray one can strand or
# clobber another worktree's in-progress work — the hazard wt-stash.sh exists
# for. Watching it means a sibling's violation can redden us, which is a false
# positive only in the sense that somebody really did break the rule.
_STASH_REF = "refs/stash"


def _head_ref(head_bytes: bytes | None) -> str | None:
    """The branch :code:`HEAD` names, or :code:`None` when detached or unreadable."""
    if head_bytes is None:
        return None
    text = head_bytes.decode("utf-8", errors="replace").strip()
    if not text.startswith("ref: "):
        return None
    return text.removeprefix("ref: ").strip() or None


def _owned_refs(paths: _CheckoutPaths, head_bytes: bytes | None) -> dict[str, bytes | None]:
    """Map every ref this checkout owns to its raw contents.

    Ownership, not storage location, is the selector. A worktree's branch lives
    in the COMMON dir alongside every other branch on the machine, so scoping by
    directory would either drag in all of them or miss our own. Git refuses to
    check one branch out in two worktrees, so naming it is exact.

    Contents rather than stat: git rewrites refs by temp-file-and-rename, so the
    inode moves whenever anything in the repo repacks, while 41 bytes of ref
    content say what actually happened.
    """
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
    """Resolve *refname* to an object id, or :code:`None` when it does not exist."""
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
    """Resolved ids for the owned refs as of session start. Memoised.

    Captured eagerly, like the staged baseline: resolving lazily inside verify
    would read the value AFTER the mutation and compare it with itself, which
    retires the guard silently — the failure mode this plugin exists to prevent.
    """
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
    """Locate a checkout's git paths. Memoised — invariant for a session."""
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
    """Hash the index's staged entries (mode, object id, stage, path).

    :code:`git ls-files -s` is read-only and reflects staged CONTENT, so a stat-cache
    refresh from :code:`git status` does not perturb it — unlike the index file
    itself. Costs ~13ms on this repo, so it is only ever called on the slow path.
    """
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
    """The staged signature as of session start. Memoised — captured once.

    Comparing against session start (rather than per-test capture) is what keeps
    the hot path free: a per-test baseline would mean paying :code:`ls-files` on
    every test, which is the cost this whole module exists to avoid.
    """
    return _read_staged_signature(checkout)


def _safety_config_from_bytes(data: bytes | None) -> tuple[tuple[str, str], ...] | None:
    """Parse the safety-relevant keys out of raw git-config bytes.

    Parsed by git itself rather than an ini reader — git's config grammar has
    subsections and include directives that :mod:`configparser` gets wrong, and a
    guard that misreads config is worse than no guard. Only ever called on the
    slow path, to decide whether a byte-level diff was safety-relevant.
    """
    if data is None:
        return None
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
    """Config, ref, and HEAD snapshot for a real checkout under test."""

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
        """Capture *path* if it belongs to Git, without changing any config."""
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
        """Config diffs are judged on safety keys, as before — just not eagerly.

        Bytes differing is necessary but not sufficient: git rewrites config for
        benign reasons too. Only when the bytes move do we pay a subprocess to
        ask whether anything safety-relevant actually changed. The BEFORE state
        is parsed from the bytes captured at snapshot time, not re-read from
        disk — re-reading would compare the current file with itself and could
        never fail.
        """
        if current.common_config_bytes == self.common_config_bytes:
            return
        before = _safety_config_from_bytes(self.common_config_bytes)
        after = _safety_config_from_bytes(current.common_config_bytes)
        assert after == before, (
            "safety-sensitive common Git config changed during pytest "
            f"({self.paths.common_config}): {before!r} -> {after!r}"
        )

    def _assert_staged_unchanged(self, current: CheckoutFingerprint) -> None:
        """Catch :code:`git add` against the live checkout — the #2542 failure.

        The index file moving is not itself evidence: :code:`git status` rewrites it
        to refresh its stat cache. Only when it moves do we pay one read-only
        :code:`ls-files` to ask whether the staged entries genuinely differ.
        """
        if current.index_stat == self.index_stat:
            return
        actual = _read_staged_signature(self.paths.checkout)
        assert actual == self.staged_baseline, (
            "staged content changed during pytest — something ran `git add` against "
            f"the live checkout: {self.paths.checkout}"
        )

    def _assert_refs_unchanged(self, current: CheckoutFingerprint) -> None:
        """Catch a stray commit or stash against the live checkout.

        Two tiers, for the same reason as config and the index. Ref contents
        moving is necessary but not sufficient: :code:`git gc --auto` fires on other
        people's commits and packs loose refs away, which removes our file
        without changing what the ref points at. So a content diff buys one
        :code:`rev-parse` to ask whether the ref's actual id moved, and only that
        answer can fail the test.
        """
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
        """Fail if the session changed the live checkout's git state."""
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
