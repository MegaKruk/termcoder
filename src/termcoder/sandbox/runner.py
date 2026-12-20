"""Command execution backends.

Phase 1 ran shell commands directly on the host. Phase 2 introduces a sandbox:
the agent process still runs on the host, but commands it wants to run are
executed inside an ephemeral, rootless container (Podman by default, Docker as
a fallback). The container drops all capabilities, disables new privileges, has
no network by default, and is resource limited.

The :class:`CommandRunner` protocol keeps the run_command tool independent of
which backend is in use. A later phase can add a microVM backend by
implementing the same protocol, with no change to the tool.
"""

from __future__ import annotations

import os
import secrets
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..cancel import CancelToken
from ..config import SandboxSettings
from ..errors import ConfigError

# Backstop added to the container wall-clock timeout for the host-side process,
# so the host call does not give up before the container's own timeout fires.
_HOST_TIMEOUT_SLACK_SECONDS = 15

# How often a running command is checked for a request to stop it.
_CANCEL_POLL_SECONDS = 0.1


def _wait_for_process(
    process: subprocess.Popen, timeout: float, cancel: CancelToken | None
) -> tuple[str, str, str]:
    """Wait for a process, giving up on a timeout or a request to stop.

    Returns (stdout, stderr, state), where state is "done", "timeout" or
    "interrupted". For the last two the process is still running and the
    caller is responsible for stopping it. Retrying ``communicate`` after a
    timeout loses no output, which is what makes polling safe.
    """
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return "", "", "timeout"
        step = remaining if cancel is None else min(remaining, _CANCEL_POLL_SECONDS)
        try:
            stdout, stderr = process.communicate(timeout=step)
        except subprocess.TimeoutExpired:
            if cancel is not None and cancel.tripped:
                return "", "", "interrupted"
            continue
        return stdout or "", stderr or "", "done"


def _process_creation_kwargs() -> dict:
    """Return Popen kwargs that isolate the child so a timeout can kill its tree.

    On POSIX, a new session makes the child its own process group leader, so
    the whole group can be signalled. On Windows, a new process group is the
    closest standard-library equivalent.
    """
    if os.name == "posix":
        return {"start_new_session": True}
    creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    return {"creationflags": creationflags}


def _kill_tree_windows(process: subprocess.Popen) -> None:
    """Terminate a process and all its children on Windows.

    With ``shell=True`` the immediate child is cmd.exe and the real work runs
    in grandchildren, so killing only the child leaves them running and holding
    the output pipes open. ``taskkill /T`` terminates the whole tree by PID;
    if it is somehow unavailable, fall back to killing the direct child.
    """
    try:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_HOST_TIMEOUT_SLACK_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        try:
            process.kill()
        except OSError:
            pass


def _host_uses_powershell() -> bool:
    """True when the host shell is PowerShell (Windows).

    Detected via PSModulePath, the same signal platform_info uses, so the
    runner executes commands in the same shell the model was told to target.
    """
    return os.name == "nt" and bool(os.environ.get("PSModulePath"))


def _popen_invocation(command: str) -> tuple[object, bool]:
    """Return the (args, shell) pair to launch a shell command with.

    On Windows under PowerShell, the default shell=True would run the command
    through cmd.exe, which does not understand PowerShell cmdlets such as
    Get-ChildItem. So PowerShell commands are run explicitly through
    powershell.exe. Everywhere else, shell=True uses the platform's default
    shell (cmd.exe on plain Windows, the login shell on POSIX).
    """
    if _host_uses_powershell():
        executable = shutil.which("pwsh") or shutil.which("powershell") or "powershell"
        # PowerShell parses a command that starts with a quoted string as a
        # string literal, not an invocation, so a quoted executable path (for
        # example "C:\Program Files\tool.exe" --flag) would not run. Prefix
        # just that case with the call operator '&'. Bare commands and
        # PowerShell language constructs (such as $env:X = 'y') are left alone.
        prepared = command
        if command.lstrip()[:1] in "\"'":
            prepared = f"& {command}"
        return [executable, "-NoProfile", "-Command", prepared], False
    return command, True


@dataclass
class CommandResult:
    """The outcome of running a single command."""

    returncode: int
    stdout: str
    stderr: str
    backend: str
    timed_out: bool = False
    oom_killed: bool = False
    error: str | None = None
    interrupted: bool = False

    @property
    def ok(self) -> bool:
        """True when the command ran to completion successfully."""
        return (
            self.returncode == 0
            and not self.timed_out
            and not self.interrupted
            and self.error is None
        )


class CommandRunner(Protocol):
    """Anything that can run a shell command and report the result."""

    @property
    def backend(self) -> str:
        """Short backend identifier, for example 'host' or 'podman'."""
        ...

    @property
    def is_sandboxed(self) -> bool:
        """True when commands run in an isolated environment."""
        ...

    def describe(self) -> str:
        """A short sentence shown to the user before a command is approved."""
        ...

    def environment_for_model(self) -> str | None:
        """Describe where commands run, for the system prompt.

        Returns None when commands run in the host's own shell, in which case
        the prompt describes that shell instead.
        """
        ...

    def run(
        self, command: str, timeout: int, cancel: CancelToken | None = None
    ) -> CommandResult:
        """Run a command and return its result.

        When ``cancel`` trips while the command is running, the command is
        stopped and the result is marked as interrupted.
        """
        ...


class HostCommandRunner:
    """Run commands directly on the host, with the workspace as the directory.

    This has no isolation, so the run_command tool asks for approval before
    every single command and warns the user. It is used when the user bypasses
    the sandbox on purpose, and as the fallback when no container engine is
    available.
    """

    backend = "host"
    is_sandboxed = False

    def __init__(self, workspace_root: Path):
        self._root = Path(workspace_root)

    def describe(self) -> str:
        return (
            "NO SANDBOX: this command runs directly on your machine with your "
            "user account's full access. Read it, and any script it runs, "
            "before approving."
        )

    def environment_for_model(self) -> str | None:
        return None

    def run(
        self, command: str, timeout: int, cancel: CancelToken | None = None
    ) -> CommandResult:
        """Run the command, killing the whole process tree on timeout or stop.

        ``subprocess.run(timeout=...)`` only kills the immediate child; any
        background children it spawned would survive. On POSIX the child starts
        a new session so the process group can be signalled; on Windows a job
        is approximated by terminating the child, which is the best the standard
        library offers without extra dependencies.
        """
        creation = _process_creation_kwargs()
        args, use_shell = _popen_invocation(command)
        process = subprocess.Popen(
            args,
            shell=use_shell,
            cwd=str(self._root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **creation,
        )
        try:
            stdout, stderr, state = _wait_for_process(process, timeout, cancel)
        except BaseException:
            # Ctrl-C or any other abrupt exit must not leave the command
            # running behind the session's back.
            self._kill_tree(process)
            raise
        if state != "done":
            stdout, stderr = self._kill_tree(process)
            return CommandResult(
                returncode=130 if state == "interrupted" else 124,
                stdout=stdout,
                stderr=stderr,
                backend=self.backend,
                timed_out=state == "timeout",
                interrupted=state == "interrupted",
            )
        return CommandResult(
            returncode=process.returncode,
            stdout=stdout,
            stderr=stderr,
            backend=self.backend,
        )

    @staticmethod
    def _kill_tree(process: subprocess.Popen) -> tuple[str, str]:
        """Stop the process tree and return whatever output it had produced."""
        if os.name == "posix":
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                process.kill()
        else:
            _kill_tree_windows(process)
        try:
            stdout, stderr = process.communicate(timeout=_HOST_TIMEOUT_SLACK_SECONDS)
        except (subprocess.TimeoutExpired, ValueError):
            return "", ""
        return stdout or "", stderr or ""


class ContainerCommandRunner:
    """Run commands inside an ephemeral, rootless container.

    The workspace is bind-mounted read-write so edits and build artifacts are
    visible on the host. For Podman, ``--userns=keep-id`` maps the container
    user to the host user, so files created in the container are owned by you.
    """

    is_sandboxed = True

    def __init__(self, engine: str, settings: SandboxSettings, workspace_root: Path):
        self._engine = engine
        self._settings = settings
        self._root = Path(workspace_root)

    @property
    def backend(self) -> str:
        return self._engine

    def describe(self) -> str:
        network = "network enabled" if self._settings.network else "no network"
        rootfs = ", read-only rootfs" if self._settings.read_only else ""
        return (
            f"This command runs in a rootless {self._engine} container "
            f"(image {self._settings.image}, {network}, workspace mounted "
            f"read-write{rootfs})."
        )

    def environment_for_model(self) -> str | None:
        network = (
            "network access is enabled"
            if self._settings.network
            else "there is no network access"
        )
        return (
            f"a sandbox: an ephemeral Linux container (image "
            f"{self._settings.image}) that runs each command with 'sh -c', with "
            f"the workspace mounted at /workspace as the working directory; "
            f"{network}. Use POSIX shell syntax whatever the host operating "
            "system is. Nothing outside the workspace persists between "
            "commands, so packages installed by one command are gone in the next."
        )

    def run(
        self, command: str, timeout: int, cancel: CancelToken | None = None
    ) -> CommandResult:
        name = f"termcoder-{secrets.token_hex(4)}"
        argv = self._build_argv(command, name)
        try:
            # The engine gets its own process group, like a host command, so
            # that stopping it also stops any helper it started. A helper left
            # behind would keep the output pipes open and delay the stop.
            process = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                **_process_creation_kwargs(),
            )
        except FileNotFoundError:
            return CommandResult(
                returncode=127,
                stdout="",
                stderr="",
                backend=self._engine,
                error=f"'{self._engine}' was not found on PATH.",
            )
        try:
            stdout, stderr, state = _wait_for_process(
                process, timeout + _HOST_TIMEOUT_SLACK_SECONDS, cancel
            )
        except BaseException:
            self._stop_container(name, process)
            raise
        if state != "done":
            stdout, stderr = self._stop_container(name, process)
            return CommandResult(
                returncode=130 if state == "interrupted" else 124,
                stdout=stdout,
                stderr=stderr,
                backend=self._engine,
                timed_out=state == "timeout",
                interrupted=state == "interrupted",
            )
        # A 137 exit code is SIGKILL, which for a memory-limited container is
        # most often the out-of-memory killer.
        oom = process.returncode == 137
        return CommandResult(
            returncode=process.returncode,
            stdout=stdout,
            stderr=stderr,
            backend=self._engine,
            oom_killed=oom,
        )

    def _stop_container(
        self, name: str, process: subprocess.Popen
    ) -> tuple[str, str]:
        """Remove the container, end the engine process, return partial output."""
        self._force_remove(name)
        return HostCommandRunner._kill_tree(process)

    def _build_argv(self, command: str, name: str) -> list[str]:
        """Assemble the container run command.

        The user command is passed as a single argument to the container's
        shell, so it is never interpreted by a host shell.
        """
        argv = [self._engine, "run", "--rm", "--name", name]
        if self._engine == "podman":
            argv.append("--userns=keep-id")
        argv += ["--cap-drop", "ALL", "--security-opt", "no-new-privileges"]
        if not self._settings.network:
            argv += ["--network", "none"]
        if self._settings.memory:
            argv += ["--memory", self._settings.memory]
        if self._settings.cpus:
            argv += ["--cpus", str(self._settings.cpus)]
        if self._settings.pids_limit:
            argv += ["--pids-limit", str(self._settings.pids_limit)]
        if self._settings.read_only:
            argv += ["--read-only", "--tmpfs", "/tmp"]
        argv += ["--volume", f"{self._root}:/workspace", "--workdir", "/workspace"]
        argv += [self._settings.image, "sh", "-c", command]
        return argv

    def _force_remove(self, name: str) -> None:
        for action in (["kill", name], ["rm", "-f", name]):
            try:
                subprocess.run(
                    [self._engine, *action],
                    capture_output=True,
                    text=True,
                    timeout=_HOST_TIMEOUT_SLACK_SECONDS,
                )
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass


HOST_EXECUTION_NOTICE = (
    "Commands the agent runs now execute directly on this machine, not in the "
    "sandbox container.",
    "They run with your user account's full access: every file you can reach, "
    "your network, your credentials. Nothing confines them to the workspace, "
    "and /undo cannot revert what a command does.",
    "Review every command, and every script it runs, before you approve it. "
    "Each command asks for approval; 'allow for the session' is disabled for "
    "commands in this mode.",
    "Switch back with /sandbox on as soon as you no longer need to run on the "
    "host.",
)


def build_command_runner(
    settings: SandboxSettings, workspace_root: Path
) -> CommandRunner:
    """Pick a command runner based on settings and what is installed.

    With the default 'auto' backend, a container engine is used when available
    and the host runner is the last resort. An explicit 'podman' or 'docker'
    backend that is not installed is a configuration error.
    """
    backend = (settings.backend or "auto").lower()
    if backend == "host":
        return HostCommandRunner(workspace_root)
    if backend in ("podman", "docker"):
        if shutil.which(backend) is None:
            raise ConfigError(
                f"Sandbox backend '{backend}' was requested but '{backend}' is "
                "not installed. Install it, or set sandbox.backend to 'auto' or "
                "'host'."
            )
        return ContainerCommandRunner(backend, settings, workspace_root)
    for engine in ("podman", "docker"):
        if shutil.which(engine) is not None:
            return ContainerCommandRunner(engine, settings, workspace_root)
    return HostCommandRunner(workspace_root)