"""Hermetic temporary Git repositories for pytest suites."""

from __future__ import annotations

import atexit
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from pytest_git_guard.environment import git_binary, sandbox_git_env

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pytest


def _contained(path: Path, root: Path, *, label: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"{label} must stay beneath sandbox root: {resolved}")
    return resolved


# One `git init` per process per bare-ness, keyed by `bare`.
_TEMPLATES: dict[bool, Path] = {}


def _initialized_template(bare: bool) -> Path:
    """An empty initialized repository to copy, initialized once per process.

    Nothing `git init` writes varies between sandboxes: the repository is empty
    and its config holds only values git probes from the filesystem. So the
    ~17ms spawn happens once and each sandbox copies the ~20-entry result,
    which is ~2ms of pure Python.

    The template lives under :code:`TMPDIR`, where :func:`pytest.TempPathFactory`
    also puts :code:`tmp_path`. That is what makes the copy sound rather than
    merely fast: :code:`core.filemode`, :code:`core.ignorecase` and
    :code:`core.precomposeunicode` are probed at init time, so a template built
    on a different filesystem from its sandboxes could carry the wrong answers.
    Same base directory, same filesystem, same answers.
    """
    cached = _TEMPLATES.get(bare)
    if cached is not None:
        return cached
    holder = Path(tempfile.mkdtemp(prefix="pytest-git-guard-template-")).resolve()
    atexit.register(shutil.rmtree, holder, ignore_errors=True)
    # Built under the sandbox environment for the holder itself, so the system
    # and user gitconfig cannot reach the template any more than they reach a
    # sandbox — including GIT_TEMPLATE_DIR, which keeps git's own sample hooks
    # out of every repository copied from this one.
    env = sandbox_git_env(holder)
    path = holder / "repo"
    command = [git_binary(), "init", "--quiet", "--initial-branch=main"]
    if bare:
        command.append("--bare")
    command.append(str(path))
    subprocess.run(command, cwd=holder, env=env, check=True, capture_output=True, text=True)
    _TEMPLATES[bare] = path
    return path


@dataclass(frozen=True)
class GitSandbox:
    """A Git repository whose repository and configuration state is temporary."""

    root: Path
    path: Path
    env: dict[str, str] = field(repr=False)
    expected_bare: bool = False

    @classmethod
    def create(
        cls,
        root: Path,
        *,
        repo_path: Path | None = None,
        bare: bool = False,
        environ: Mapping[str, str] | None = None,
    ) -> GitSandbox:
        root = root.resolve()
        root.mkdir(parents=True, exist_ok=True)
        path = _contained(repo_path or root / "repo", root, label="repository path")
        if path == root:
            raise ValueError("repository path must stay beneath sandbox root, not equal it")
        env = sandbox_git_env(root, environ)
        path.parent.mkdir(parents=True, exist_ok=True)
        # `dirs_exist_ok` because the repository path is routinely one the
        # caller already holds — a `tmp_path`, or a tree a script under test
        # populated before initializing it. The `git init` this copy replaced
        # accepted an existing directory, and callers depend on that.
        shutil.copytree(_initialized_template(bare), path, symlinks=True, dirs_exist_ok=True)
        sandbox = cls(root=root, path=path, env=env, expected_bare=bare)
        sandbox.verify()
        return sandbox

    @classmethod
    def attach(
        cls,
        root: Path,
        repo_path: Path,
        *,
        env: Mapping[str, str],
        bare: bool = False,
    ) -> GitSandbox:
        """Adopt an existing temporary repository and verify its containment."""
        root = root.resolve()
        path = _contained(repo_path, root, label="repository path")
        if path == root:
            raise ValueError("repository path must stay beneath sandbox root, not equal it")
        sandbox = cls(
            root=root,
            path=path,
            env=dict(env),
            expected_bare=bare,
        )
        sandbox.verify()
        return sandbox

    def child_env(self, **updates: str) -> dict[str, str]:
        """Return the sandbox environment for a script under test."""
        return self.env | updates

    def run(
        self,
        *args: str,
        cwd: Path | None = None,
        check: bool = True,
        input: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run the real Git CLI with the sandbox's invariant environment."""
        command_cwd = _contained(cwd or self.path, self.root, label="git cwd")
        return subprocess.run(
            [git_binary(), *args],
            cwd=command_cwd,
            env=self.env,
            check=check,
            input=input,
            capture_output=True,
            text=True,
        )

    def write(self, relative_path: str, contents: str) -> Path:
        """Write a UTF-8 file beneath the repository worktree."""
        if self.expected_bare:
            raise ValueError("cannot write worktree files in a bare repository")
        path = _contained(self.path / relative_path, self.path, label="file path")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
        return path

    def commit(self, message: str = "test commit") -> str:
        """Commit all worktree changes and return the resolved commit SHA."""
        if self.expected_bare:
            raise ValueError("cannot commit worktree files in a bare repository")
        self.run("add", "--all")
        self.run("commit", "--quiet", "--message", message)
        return self.run("rev-parse", "HEAD").stdout.strip()

    def add_worktree(
        self,
        name: str,
        *,
        branch: str | None = None,
        start: str = "HEAD",
        repo_path: Path | None = None,
    ) -> GitSandbox:
        """Create a linked worktree beneath the same temporary root."""
        if self.expected_bare:
            raise ValueError("create linked worktrees from a non-bare sandbox")
        if not name or Path(name).name != name:
            raise ValueError(f"invalid linked-worktree name: {name!r}")
        path = _contained(
            repo_path or self.root / "worktrees" / name,
            self.root,
            label="worktree path",
        )
        branch_name = branch or name
        self.run("worktree", "add", "--quiet", "-b", branch_name, str(path), start)
        linked = GitSandbox(
            root=self.root,
            path=path,
            env=self.env,
            expected_bare=False,
        )
        linked.verify()
        return linked

    def git_dir(self) -> Path:
        value = self.run("rev-parse", "--path-format=absolute", "--git-dir").stdout.strip()
        return Path(value).resolve()

    def common_dir(self) -> Path:
        value = self.run("rev-parse", "--path-format=absolute", "--git-common-dir").stdout.strip()
        return Path(value).resolve()

    def worktree_config(self) -> Path:
        value = self.run(
            "rev-parse", "--path-format=absolute", "--git-path", "config.worktree"
        ).stdout.strip()
        return Path(value).resolve()

    def objects_dir(self) -> Path:
        value = self.run(
            "rev-parse", "--path-format=absolute", "--git-path", "objects"
        ).stdout.strip()
        return Path(value).resolve()

    def refs_dir(self) -> Path:
        value = self.run("rev-parse", "--path-format=absolute", "--git-path", "refs").stdout.strip()
        return Path(value).resolve()

    def verify(self) -> None:
        """Fail if repository resolution escaped or its bare state changed.

        One question to git rather than eight. Every path this checks, whether
        the repository is bare, and where its worktree is, come back from a
        single :code:`rev-parse`; :code:`--git-path hooks` honours
        :code:`core.hooksPath`, so the separate config read folds in too.

        :code:`--show-toplevel` rides along only when the repository should
        have a worktree, because git refuses it in a bare one — but it refuses
        it *after* printing the six answers that always resolve, so a sandbox
        that is unexpectedly bare still reaches the assertion below rather than
        dying on the exit code. Any shorter answer means something other than
        that went wrong, and git's own error is the better report.

        This runs before and after every sandbox test, and some helpers run
        it per git command; its cost is every consumer's cost. Now that
        building a sandbox is a template copy, this call IS that cost.
        """
        _contained(self.path, self.root, label="repository path")
        options = [
            "rev-parse",
            "--path-format=absolute",
            "--git-dir",
            "--git-common-dir",
            "--git-path",
            "objects",
            "--git-path",
            "refs",
            "--git-path",
            "hooks",
            "--is-bare-repository",
        ]
        if not self.expected_bare:
            options.append("--show-toplevel")
        result = self.run(*options, check=False)
        answers = [line.strip() for line in result.stdout.splitlines()]
        if len(answers) < 6:
            result.check_returncode()
        git_dir, common_dir, objects_dir, refs_dir, hooks_dir, bare = answers[:6]
        _contained(Path(git_dir).resolve(), self.root, label="git directory")
        _contained(Path(common_dir).resolve(), self.root, label="git common directory")
        objects_path = _contained(Path(objects_dir).resolve(), self.root, label="objects directory")
        _contained(Path(refs_dir).resolve(), self.root, label="refs directory")
        for key, label in (
            ("HOME", "home directory"),
            ("XDG_CONFIG_HOME", "XDG config directory"),
            ("XDG_CACHE_HOME", "XDG cache directory"),
            ("XDG_DATA_HOME", "XDG data directory"),
            ("CURL_HOME", "curl home directory"),
            ("GIT_CONFIG_GLOBAL", "global Git config"),
            ("GIT_TEMPLATE_DIR", "template directory"),
            ("GIT_ASKPASS", "askpass helper"),
            ("GIT_SSH", "SSH transport helper"),
            ("SSH_ASKPASS", "SSH askpass helper"),
        ):
            _contained(Path(self.env[key]), self.root, label=label)
        _contained(Path(hooks_dir), self.root, label="hooks directory")
        alternates = objects_path / "info" / "alternates"
        if alternates.exists():
            for line in alternates.read_text(encoding="utf-8").splitlines():
                if not line or line.startswith("#"):
                    continue
                alternate = Path(line)
                if not alternate.is_absolute():
                    alternate = objects_path / alternate
                _contained(alternate, self.root, label="object alternate")
        actual_bare = bare == "true"
        assert actual_bare is self.expected_bare, (
            f"expected {'bare' if self.expected_bare else 'non-bare'} repository at "
            f"{self.path}, got core.bare={str(actual_bare).lower()}"
        )
        if not self.expected_bare:
            top_level = Path(answers[6]).resolve()
            assert top_level == self.path, (
                f"worktree escaped sandbox repository: expected {self.path}, got {top_level}"
            )


@dataclass
class GitSandboxFactory:
    """Own and verify every temporary repository needed by one test."""

    root: Path
    environ: Mapping[str, str] | None = field(default=None, repr=False)
    _sandboxes: list[GitSandbox] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.root = self.root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        if not name or Path(name).name != name:
            raise ValueError(f"invalid sandbox name: {name!r}")
        path = self.root / name
        if any(sandbox.path == path for sandbox in self._sandboxes) or path.exists():
            raise ValueError(f"sandbox already exists: {name}")
        return path

    def create(self, name: str = "repo", *, bare: bool = False) -> GitSandbox:
        """Initialize and track a named repository beneath the factory root."""
        sandbox = GitSandbox.create(
            self.root,
            repo_path=self._path(name),
            bare=bare,
            environ=self.environ,
        )
        self._sandboxes.append(sandbox)
        return sandbox

    def clone(self, source: GitSandbox, name: str, *, depth: int | None = None) -> GitSandbox:
        """Clone a tracked repository without alternates or local hard links.

        *depth* uses a :code:`file://` URL so Git honours shallow-clone semantics
        for the local, hermetic source repository.
        """
        source.verify()
        _contained(source.path, self.root, label="clone source")
        if depth is not None and depth < 1:
            raise ValueError("clone depth must be positive")
        path = self._path(name)
        env = sandbox_git_env(self.root, self.environ)
        command = [git_binary(), "clone", "--quiet", "--no-local"]
        if depth is not None:
            command.extend(("--depth", str(depth)))
        source_url = f"file://{source.path}" if depth is not None else str(source.path)
        command.extend((source_url, str(path)))
        subprocess.run(
            command,
            cwd=self.root,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        sandbox = GitSandbox(root=self.root, path=path, env=env)
        sandbox.verify()
        self._sandboxes.append(sandbox)
        return sandbox

    def verify(self) -> None:
        """Verify every repository owned by this test."""
        for sandbox in self._sandboxes:
            sandbox.verify()


@dataclass(frozen=True)
class HostileGitEnvironment:
    """A temporary linked-worktree sentinel modeling Git hook exports."""

    root: Path
    main: GitSandbox
    linked: GitSandbox
    env: dict[str, str] = field(repr=False)
    _config_snapshot: dict[Path, bytes | None] = field(repr=False)

    @classmethod
    def create(cls, root: Path) -> HostileGitEnvironment:
        root = root.resolve()
        main = GitSandbox.create(root, repo_path=root / "main")
        main.write("README.md", "sentinel\n")
        main.commit("sentinel")
        main.run("config", "extensions.worktreeConfig", "true")
        linked = main.add_worktree("linked", branch="sentinel-linked")
        config_paths = {
            main.common_dir() / "config",
            main.worktree_config(),
            linked.worktree_config(),
        }
        snapshot = {path: path.read_bytes() if path.exists() else None for path in config_paths}
        hostile_env = main.env | {
            "GIT_DIR": str(linked.git_dir()),
            "GIT_COMMON_DIR": str(linked.common_dir()),
            "GIT_INDEX_FILE": str(linked.git_dir() / "index"),
            "GIT_WORK_TREE": str(linked.path),
        }
        return cls(
            root=root,
            main=main,
            linked=linked,
            env=hostile_env,
            _config_snapshot=snapshot,
        )

    def apply(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Inject only the hook-style repository redirectors into :data:`os.environ`."""
        for key in ("GIT_DIR", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE"):
            monkeypatch.setenv(key, self.env[key])

    def verify(self) -> None:
        """Assert the sentinel and every config file are unchanged."""
        self.main.verify()
        self.linked.verify()
        for path, expected in self._config_snapshot.items():
            actual = path.read_bytes() if path.exists() else None
            assert actual == expected, f"hostile Git sentinel config changed: {path}"
