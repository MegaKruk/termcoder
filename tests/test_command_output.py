"""Tests for showing command output to the user and trimming long output."""

from __future__ import annotations

import io
import sys

import pytest
from rich.console import Console

from termcoder.approval.auto import AutoApprover
from termcoder.config import CommandOutputSettings, load_config
from termcoder.errors import ConfigError
from termcoder.remote.bus import EventBus
from termcoder.sandbox.runner import CommandResult, HostCommandRunner
from termcoder.text import trim_output
from termcoder.tools.base import ToolContext, ToolResult
from termcoder.tools.run_command import (
    MAX_OUTPUT_HEAD_CHARS,
    MAX_OUTPUT_TAIL_CHARS,
    RunCommandArgs,
    RunCommandTool,
)
from termcoder.ui.broadcast import BroadcastingRenderer
from termcoder.ui.renderer import Renderer
from termcoder.ui.repl import Repl
from termcoder.workspace.paths import WorkspaceGuard


def test_trim_output_keeps_short_text_whole():
    assert trim_output("hello\n", 10, 10) == "hello"


def test_trim_output_keeps_head_and_tail():
    text = "A" * 50 + "B" * 50 + "C" * 50
    trimmed = trim_output(text, 10, 20)
    assert trimmed.startswith("A" * 10 + "\n")
    assert trimmed.endswith("\n" + "C" * 20)
    assert "[120 characters hidden]" in trimmed


def test_trim_output_one_sided_and_unlimited():
    text = "start" + "x" * 100 + "end"
    assert trim_output(text, 5, 0).startswith("start\n")
    assert not trim_output(text, 5, 0).endswith("end")
    assert trim_output(text, 0, 3).endswith("\nend")
    assert not trim_output(text, 0, 3).startswith("start")
    assert trim_output(text, 0, 0) == text


class _FakeRunner:
    backend = "fake"
    is_sandboxed = True

    def __init__(self, result: CommandResult):
        self._result = result

    def describe(self) -> str:
        return "fake runner"

    def run(self, command: str, timeout: int) -> CommandResult:
        return self._result


def _run(tmp_path, result: CommandResult) -> ToolResult:
    context = ToolContext(workspace=WorkspaceGuard(tmp_path), approver=AutoApprover())
    tool = RunCommandTool(runner=_FakeRunner(result))
    return tool.execute(RunCommandArgs(command="x"), context)


def test_run_command_result_carries_streams(tmp_path):
    result = _run(tmp_path, CommandResult(2, "out text\n", "err text\n", "fake"))
    assert result.streams == (("stdout", "out text\n"), ("stderr", "err text\n"))
    assert result.display == "fake exit 2"


def test_run_command_omits_empty_streams(tmp_path):
    result = _run(tmp_path, CommandResult(0, "", "  \n", "fake"))
    assert result.streams == ()
    assert "(no output)" in result.content


def test_model_receives_head_and_tail_of_long_output(tmp_path):
    long_output = "BEGIN" + "x" * 50_000 + "FINAL ERROR"
    result = _run(tmp_path, CommandResult(1, long_output, "", "fake"))
    assert "BEGIN" in result.content
    assert "FINAL ERROR" in result.content
    assert "characters hidden" in result.content
    assert len(result.content) < MAX_OUTPUT_HEAD_CHARS + MAX_OUTPUT_TAIL_CHARS + 500


def test_host_runner_keeps_partial_output_on_timeout(tmp_path):
    script = tmp_path / "_partial.py"
    script.write_text(
        "import sys, time\nprint('before timeout', flush=True)\ntime.sleep(30)\n",
        encoding="utf-8",
    )
    result = HostCommandRunner(tmp_path).run(f'"{sys.executable}" "{script}"', timeout=2)
    assert result.timed_out
    assert "before timeout" in result.stdout


def _result() -> ToolResult:
    return ToolResult(
        content="for the model",
        display="podman exit 1",
        ok=False,
        streams=(("stdout", "collected 3 items"), ("stderr", "E assert [1] == [2]")),
    )


def _render(settings: CommandOutputSettings | None) -> str:
    sink = io.StringIO()
    console = Console(file=sink, force_terminal=False, width=100)
    getter = (lambda: settings) if settings is not None else None
    Renderer(console=console, command_output=getter).tool_finished("run_command", _result())
    return sink.getvalue()


def test_output_hidden_by_default():
    for settings in (None, CommandOutputSettings()):
        output = _render(settings)
        assert "podman exit 1" in output
        assert "collected 3 items" not in output


def test_output_shown_when_enabled_with_literal_brackets():
    output = _render(CommandOutputSettings(show=True))
    assert "stdout" in output and "collected 3 items" in output
    assert "stderr" in output and "E assert [1] == [2]" in output


def test_shown_output_is_trimmed_to_the_limits():
    sink = io.StringIO()
    console = Console(file=sink, force_terminal=False, width=100)
    settings = CommandOutputSettings(show=True, head_chars=0, tail_chars=10)
    result = ToolResult(content="", streams=(("stdout", "a" * 500 + "the ending"),))
    Renderer(console=console, command_output=lambda: settings).tool_finished("run", result)
    output = sink.getvalue()
    assert "the ending" in output
    assert "[500 characters hidden]" in output
    assert "aaaa" not in output


def test_remote_clients_get_output_only_when_shown():
    def events(settings):
        bus = EventBus()
        console = Console(file=io.StringIO(), force_terminal=False, width=100)
        BroadcastingRenderer(
            bus, console=console, command_output=lambda: settings
        ).tool_finished("run_command", _result())
        return [event.to_payload() for event in bus.history()]

    assert [e["kind"] for e in events(CommandOutputSettings())] == ["tool_finished"]
    shown = events(CommandOutputSettings(show=True))
    assert [e["kind"] for e in shown] == ["tool_finished", "status", "status"]
    assert shown[1]["text"] == "stdout:\ncollected 3 items"


def test_describe_explains_the_limits():
    assert CommandOutputSettings().describe() == "off"
    assert "first 1500 + last 1500" in CommandOutputSettings(show=True).describe()
    assert "last 200 characters" in CommandOutputSettings(True, 0, 200).describe()
    assert "everything" in CommandOutputSettings(True, 0, 0).describe()


def _repl_with_output(settings: CommandOutputSettings):
    repl = Repl.__new__(Repl)
    sink = io.StringIO()
    repl._renderer = Renderer(console=Console(file=sink, force_terminal=False, width=100))
    repl._command_output = settings
    return repl, sink


def test_output_command_toggles_and_sets_limits():
    repl, sink = _repl_with_output(CommandOutputSettings())
    repl._cmd_output("")
    assert repl._command_output.show is True
    repl._cmd_output("")
    assert repl._command_output.show is False
    repl._cmd_output("tail 300")
    assert repl._command_output == CommandOutputSettings(True, 1500, 300)
    repl._cmd_output("head 0")
    assert repl._command_output == CommandOutputSettings(True, 0, 300)
    repl._cmd_output("all")
    assert repl._command_output == CommandOutputSettings(True, 0, 0)
    repl._cmd_output("off")
    assert repl._command_output.show is False
    repl._cmd_output("on")
    assert repl._command_output.show is True
    assert "command output: on (everything" in sink.getvalue()


def test_output_command_rejects_bad_arguments():
    repl, sink = _repl_with_output(CommandOutputSettings())
    repl._cmd_output("head lots")
    assert repl._command_output == CommandOutputSettings()
    assert "Usage: /output" in sink.getvalue()


def test_config_reads_command_output_table(tmp_path):
    config_dir = tmp_path / ".termcoder"
    config_dir.mkdir()
    (config_dir / "config.toml").write_text(
        "[command_output]\nshow = true\nhead_chars = 0\ntail_chars = 800\n",
        encoding="utf-8",
    )
    assert load_config(tmp_path).command_output == CommandOutputSettings(True, 0, 800)


def test_config_rejects_negative_limits(tmp_path):
    config_dir = tmp_path / ".termcoder"
    config_dir.mkdir()
    (config_dir / "config.toml").write_text(
        "[command_output]\nhead_chars = -1\n", encoding="utf-8"
    )
    with pytest.raises(ConfigError):
        load_config(tmp_path)
