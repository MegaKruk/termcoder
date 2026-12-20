"""Tests for running commands on the host on purpose (the sandbox bypass).

The bypass is opt-in and loud: a boxed notice explains the risk, every command
asks for approval with no session-wide shortcut, the model is told which shell
it is really using, and the switch cannot be flipped from a remote client.
"""

from __future__ import annotations

import io
from dataclasses import replace
from pathlib import Path

import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from typer.testing import CliRunner

from termcoder import cli
from termcoder.agent.system_prompt import build_system_prompt
from termcoder.approval.types import ApprovalRequest, Decision
from termcoder.config import SandboxSettings, load_config
from termcoder.sandbox import runner as runner_module
from termcoder.sandbox.runner import (
    HOST_EXECUTION_NOTICE,
    ContainerCommandRunner,
    HostCommandRunner,
)
from termcoder.tools.run_command import RunCommandArgs, RunCommandTool
from termcoder.ui.approver import ConsoleApprover
from termcoder.ui.renderer import Renderer
from termcoder.ui.repl import Repl


def _approver(pipe) -> tuple[ConsoleApprover, io.StringIO]:
    sink = io.StringIO()
    renderer = Renderer(console=Console(file=sink, force_terminal=False, width=100))
    session = PromptSession(input=pipe, output=DummyOutput())
    return ConsoleApprover(renderer, prompt_session=session), sink


def _command_request(always_ask: bool) -> ApprovalRequest:
    return ApprovalRequest(
        tool_name="run_command",
        summary="Run a shell command",
        detail="ls",
        detail_kind="command",
        always_ask=always_ask,
    )


def test_host_commands_require_approval_every_time(tmp_path):
    tool = RunCommandTool(runner=HostCommandRunner(tmp_path))
    preview = tool._preview(RunCommandArgs(command="ls"), None)
    assert preview.always_ask is True
    assert "NO SANDBOX" in preview.note
    assert "ON THE HOST" in preview.summary


def test_sandboxed_commands_may_be_session_approved(tmp_path):
    runner = ContainerCommandRunner("podman", SandboxSettings(), tmp_path)
    preview = RunCommandTool(runner=runner)._preview(RunCommandArgs(command="ls"), None)
    assert preview.always_ask is False
    assert "in a sandbox" in preview.summary


def test_session_approval_does_not_cover_always_ask_requests():
    with create_pipe_input() as pipe:
        approver, _ = _approver(pipe)
        # The tool is allowed for the session while sandboxed...
        pipe.send_text("a\n")
        assert approver.request(_command_request(False)).decision is Decision.APPROVE_FOR_SESSION
        assert approver.request(_command_request(False)).approved  # no prompt needed
        # ...but once commands run on the host, each one prompts again.
        pipe.send_text("n\n\n")
        assert approver.request(_command_request(True)).decision is Decision.REJECT


def test_always_ask_prompt_refuses_the_session_choice():
    with create_pipe_input() as pipe:
        approver, sink = _approver(pipe)
        pipe.send_text("a\ny\n")
        outcome = approver.request(_command_request(True))
        assert outcome.decision is Decision.APPROVE
        assert "has to be approved each time" in sink.getvalue()
        # Nothing was remembered: the next request prompts again.
        pipe.send_text("y\n")
        assert approver.request(_command_request(True)).decision is Decision.APPROVE


def test_system_prompt_describes_the_sandbox_shell_even_on_windows(tmp_path):
    runner = ContainerCommandRunner("docker", SandboxSettings(), tmp_path)
    prompt = build_system_prompt(
        Path("C:/w"), ["run_command"], "Windows", shell_family="powershell",
        command_environment=runner.environment_for_model(),
    )
    assert "Linux container" in prompt
    assert "POSIX shell syntax" in prompt
    assert "there is no network access" in prompt
    assert "PowerShell" not in prompt


def test_system_prompt_says_when_commands_run_on_the_host(tmp_path):
    assert HostCommandRunner(tmp_path).environment_for_model() is None
    prompt = build_system_prompt(
        Path("C:/w"), ["run_command"], "Windows", shell_family="powershell"
    )
    assert "directly on the user's machine, not in a sandbox" in prompt
    assert "PowerShell" in prompt


def _repl(tmp_path, monkeypatch, engine: str | None, backend: str = "auto"):
    """Build a real Repl offline, with a chosen container engine 'installed'."""
    monkeypatch.setattr(
        runner_module.shutil, "which",
        lambda name: f"/usr/bin/{name}" if name == engine else None,
    )
    config = load_config(tmp_path)
    config = replace(
        config,
        sandbox=replace(config.sandbox, backend=backend),
        repomap=replace(config.repomap, enabled=False),
    )
    with create_pipe_input() as pipe:
        monkeypatch.setattr(
            "termcoder.ui.repl.PromptSession",
            lambda **kwargs: PromptSession(input=pipe, output=DummyOutput(), **kwargs),
        )
        repl = Repl(config)
    sink = io.StringIO()
    repl._renderer._console = Console(file=sink, force_terminal=False, width=120)
    return repl, sink


def test_sandbox_command_switches_to_host_and_back(tmp_path, monkeypatch):
    repl, sink = _repl(tmp_path, monkeypatch, engine="podman")
    tool = repl._tools.get("run_command")
    assert tool.runner.is_sandboxed
    assert "Linux container" in repl._system_prompt

    repl._handle_command("/sandbox off")
    assert isinstance(tool.runner, HostCommandRunner)
    output = sink.getvalue()
    assert "Sandbox off" in output
    for line in HOST_EXECUTION_NOTICE:
        assert line.split(".")[0][:40] in output
    assert "/sandbox on" in output
    assert "not in a sandbox" in repl._system_prompt
    assert repl._agent._system_prompt == repl._system_prompt

    repl._handle_command("/sandbox on")
    assert tool.runner.is_sandboxed
    assert "Linux container" in repl._system_prompt
    assert "Sandbox on" in sink.getvalue()


def test_sandbox_cannot_be_switched_from_a_remote_client(tmp_path, monkeypatch):
    repl, sink = _repl(tmp_path, monkeypatch, engine="podman")
    repl._handle_command("/sandbox off", source="remote")
    assert repl._tools.get("run_command").runner.is_sandboxed
    assert "only be used from the terminal" in sink.getvalue()


def test_sandbox_on_reports_a_missing_engine(tmp_path, monkeypatch):
    repl, sink = _repl(tmp_path, monkeypatch, engine=None)
    assert not repl._runner.is_sandboxed
    repl._warn_if_unsandboxed()
    assert "No container engine" in sink.getvalue()
    repl._handle_command("/sandbox on")
    assert not repl._runner.is_sandboxed
    assert "Cannot switch the sandbox on" in sink.getvalue()


def test_startup_notice_only_when_unsandboxed(tmp_path, monkeypatch):
    repl, sink = _repl(tmp_path, monkeypatch, engine="podman")
    repl._warn_if_unsandboxed()
    assert sink.getvalue() == ""
    repl, sink = _repl(tmp_path, monkeypatch, engine="podman", backend="host")
    repl._warn_if_unsandboxed()
    assert "Sandbox off" in sink.getvalue()
    assert "Review every command" in sink.getvalue()
    assert repl._sandbox_label() == "this machine (no sandbox)"


@pytest.mark.parametrize(
    ("flags", "configured", "expected"),
    [
        ([], "auto", "auto"),
        (["--no-sandbox"], "auto", "host"),
        (["--sandbox"], "host", "auto"),
        (["--sandbox"], "docker", "docker"),
    ],
)
def test_cli_flag_selects_the_backend(tmp_path, monkeypatch, flags, configured, expected):
    config_dir = tmp_path / ".termcoder"
    config_dir.mkdir()
    (config_dir / "config.toml").write_text(
        f'[sandbox]\nbackend = "{configured}"\n', encoding="utf-8"
    )
    seen = {}
    monkeypatch.setattr("termcoder.ui.repl.run_repl", lambda config: seen.update(c=config))
    monkeypatch.setattr(cli, "configure_litellm", lambda: None)
    result = CliRunner().invoke(cli.app, ["chat", "-w", str(tmp_path), *flags])
    assert result.exit_code == 0, result.output
    assert seen["c"].sandbox.backend == expected


def test_remote_session_approval_is_downgraded_for_always_ask():
    import threading
    import time

    from termcoder.approval.types import ApprovalOutcome
    from termcoder.remote.bus import EventBus

    with create_pipe_input() as pipe:
        sink = io.StringIO()
        renderer = Renderer(console=Console(file=sink, force_terminal=False, width=100))
        bus = EventBus()
        session = PromptSession(input=pipe, output=DummyOutput())
        approver = ConsoleApprover(renderer, prompt_session=session, bus=bus)
        box: dict = {}
        thread = threading.Thread(
            target=lambda: box.update(outcome=approver.request(_command_request(True)))
        )
        thread.start()
        time.sleep(0.4)
        requested = bus.history()[0].to_payload()
        assert requested["always_ask"] is True
        bus.resolve_approval(
            bus.current_pending_id(),
            ApprovalOutcome(Decision.APPROVE_FOR_SESSION),
            resolved_by="remote",
        )
        thread.join(timeout=3)
        assert box["outcome"].decision is Decision.APPROVE
        assert bus.history()[-1].to_payload()["decision"] == "approve"
        assert "run_command" not in approver._approved_tools
