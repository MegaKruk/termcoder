"""Run a shell command, gated by approval, through a pluggable runner.

The tool itself does not know whether the command runs on the host or in a
sandbox container. It delegates to a :class:`CommandRunner`, which is chosen
from configuration. The approval prompt shows the command plus a note from the
runner describing where it will run, so the user always knows the risk before
approving.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from ..sandbox.runner import CommandResult, CommandRunner, HostCommandRunner
from ..text import trim_output
from .base import MutatingTool, ToolContext, ToolPreview, ToolResult

# How much of each output stream the model receives. Long output keeps its
# start and its end, since errors are usually reported in the last lines.
MAX_OUTPUT_HEAD_CHARS = 8_000
MAX_OUTPUT_TAIL_CHARS = 12_000


class RunCommandArgs(BaseModel):
    """Arguments for the run_command tool."""

    command: str = Field(
        description="Shell command to run within the workspace."
    )
    timeout_seconds: int = Field(
        default=60,
        ge=1,
        le=600,
        description="Maximum number of seconds to allow the command to run.",
    )


def _shortened(text: str) -> str:
    return trim_output(text, MAX_OUTPUT_HEAD_CHARS, MAX_OUTPUT_TAIL_CHARS)


def _format_result(result: CommandResult, shorten: bool = True) -> str:
    _for_model = _shortened if shorten else str.rstrip
    parts = [f"Exit code: {result.returncode}"]
    if result.interrupted:
        parts.append("The user interrupted the command and it was stopped.")
    if result.timed_out:
        parts.append("The command timed out and was stopped.")
    if result.oom_killed:
        parts.append("The command was killed, most likely for exceeding the memory limit.")
    if result.stdout.strip():
        parts.append("Standard output:\n" + _for_model(result.stdout))
    if result.stderr.strip():
        parts.append("Standard error:\n" + _for_model(result.stderr))
    if not result.stdout.strip() and not result.stderr.strip():
        parts.append("(no output)")
    return "\n\n".join(parts)


class RunCommandTool(MutatingTool):
    """Run a shell command within the workspace, on the host or in a sandbox."""

    name = "run_command"
    description = (
        "Run a shell command with the workspace as the working directory. "
        "Requires explicit user approval each time. Use it when necessary, for "
        "example to run tests or a build. It has no sudo or admin rights. "
        "Depending on configuration it runs in a sandbox container or on the "
        "host."
    )
    args_model = RunCommandArgs
    save_long_output = True

    def __init__(self, runner: CommandRunner | None = None, workspace_root: Path | None = None):
        self._runner = runner or HostCommandRunner(workspace_root or Path.cwd())

    @property
    def runner(self) -> CommandRunner:
        return self._runner

    def set_runner(self, runner: CommandRunner) -> None:
        """Switch where commands run, for example between sandbox and host."""
        self._runner = runner

    def _preview(self, args: RunCommandArgs, context: ToolContext) -> ToolPreview:
        sandboxed = self._runner.is_sandboxed
        location = "in a sandbox" if sandboxed else "ON THE HOST, no sandbox"
        return ToolPreview(
            summary=f"Run a shell command ({location})",
            detail=args.command,
            detail_kind="command",
            destructive=True,
            # Without a sandbox, a session-wide approval would let the model
            # run anything on the machine unseen, so every command must ask.
            always_ask=not sandboxed,
            note=self._runner.describe(),
        )

    def _apply(
        self, args: RunCommandArgs, context: ToolContext, preview: ToolPreview
    ) -> ToolResult:
        if context.cancel is not None:
            result = self._runner.run(
                args.command, args.timeout_seconds, cancel=context.cancel
            )
        else:
            result = self._runner.run(args.command, args.timeout_seconds)
        if result.error:
            return ToolResult(
                content=f"Could not run the command: {result.error}",
                ok=False,
                display="error",
            )
        if result.interrupted:
            display = "interrupted"
        elif result.timed_out:
            display = "timeout"
        else:
            display = f"{result.backend} exit {result.returncode}"
        content = _format_result(result)
        full = _format_result(result, shorten=False)
        streams = tuple(
            (label, text)
            for label, text in (("stdout", result.stdout), ("stderr", result.stderr))
            if text.strip()
        )
        return ToolResult(
            content=content,
            ok=result.ok,
            display=display,
            streams=streams,
            full_content=full if len(full) > len(content) else None,
        )
