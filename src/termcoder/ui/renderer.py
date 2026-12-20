"""Terminal rendering with Rich.

The renderer owns all styled output: streamed assistant text, tool activity,
diffs and command previews for approval, and status lines. Streaming uses
markup-free printing so tokens that contain characters like '[' are shown
literally and never parsed as markup.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from rich import box
from rich.console import Console, Group
from rich.padding import Padding
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from ..approval.types import ApprovalRequest
from ..config import CommandOutputSettings
from ..context.compaction import ClearingResult, CompactionResult
from ..providers.usage import UsageStats
from ..snapshots.store import UndoResult
from ..text import trim_output
from ..tools.base import ToolResult

_ARGS_PREVIEW_LIMIT = 200
_ARG_VALUE_LIMIT = 80


@dataclass(frozen=True)
class Glyphs:
    """The small set of symbols used to mark lines in the terminal.

    Two sets exist because not every terminal can show Unicode: a console
    whose encoding is not UTF (some Windows setups, redirected output) gets
    the plain ASCII set so nothing ever fails to encode.
    """

    tool: str
    ok: str
    fail: str
    prompt: str


_UNICODE_GLYPHS = Glyphs(tool="\u25cf", ok="\u2713", fail="\u2717", prompt="\u276f")
_ASCII_GLYPHS = Glyphs(tool="*", ok="+", fail="x", prompt=">")


def glyphs_for(console: Console) -> Glyphs:
    """Pick the symbol set the console can display."""
    encoding = (console.encoding or "").lower()
    if encoding.startswith("utf") and not console.legacy_windows:
        return _UNICODE_GLYPHS
    return _ASCII_GLYPHS


def aligned_rows(rows: Sequence[Sequence[str]], indent: str = "  ") -> str:
    """Lay rows out as plain text with every column padded to one width.

    Used wherever a table has to travel as plain text (the remote page), so
    the columns line up there exactly as they do in the terminal.
    """
    if not rows:
        return ""
    widths = [
        max(len(row[index]) for row in rows if index < len(row))
        for index in range(max(len(row) for row in rows))
    ]
    lines = []
    for row in rows:
        cells = [cell.ljust(widths[index]) for index, cell in enumerate(row)]
        lines.append((indent + "  ".join(cells)).rstrip())
    return "\n".join(lines)


def shown_streams(
    result: ToolResult, settings: CommandOutputSettings
) -> list[tuple[str, str]]:
    """The (label, trimmed text) pairs to show for a result, possibly none."""
    if not settings.show:
        return []
    return [
        (label, trim_output(text, settings.head_chars, settings.tail_chars))
        for label, text in result.streams
        if text.strip()
    ]


def format_tool_args(raw_args: str, limit: int = _ARGS_PREVIEW_LIMIT) -> str:
    """Summarize a tool call's JSON arguments as readable key=value pairs.

    Falls back to the flattened raw text when the arguments are not a JSON
    object, which happens while a small model is producing malformed output.
    """
    try:
        data = json.loads(raw_args or "{}")
    except (TypeError, ValueError):
        return _shorten(raw_args or "", limit)
    if not isinstance(data, dict):
        return _shorten(raw_args or "", limit)
    parts = []
    for key, value in data.items():
        text = value if isinstance(value, str) else json.dumps(value)
        parts.append(f"{key}={_shorten(text, _ARG_VALUE_LIMIT)}")
    return _shorten(" ".join(parts), limit)


def _shorten(text: str, limit: int = _ARGS_PREVIEW_LIMIT) -> str:
    flattened = " ".join(text.split())
    if len(flattened) <= limit:
        return flattened
    return flattened[: limit - 3] + "..."


def _format_tokens(count: int) -> str:
    """Format a token count compactly: 840 stays 840, 12400 becomes 12.4k."""
    if count < 1000:
        return str(count)
    return f"{count / 1000:.1f}k"


def _format_cost(cost: float) -> str:
    """Format a dollar cost with enough precision to be informative."""
    if cost >= 0.01:
        return f"${cost:.2f}"
    return f"${cost:.4f}"


def _format_scope(stats: UsageStats) -> str:
    text = (
        f"{_format_tokens(stats.prompt_tokens)} in + "
        f"{_format_tokens(stats.completion_tokens)} out"
    )
    if stats.cached_tokens:
        text += f" ({_format_tokens(stats.cached_tokens)} cached)"
    return text


def usage_line(turn: UsageStats, session: UsageStats) -> str:
    """Build the one-line usage readout shown after a turn."""
    line = (
        f"[usage] turn: {turn.calls} call(s), {_format_scope(turn)}; "
        f"session: {_format_scope(session)}"
    )
    if session.cost_usd > 0:
        line += f" (~{_format_cost(session.cost_usd)})"
    return line


def compacted_line(result: CompactionResult) -> str:
    """Build the one-line note shown when the conversation is compacted."""
    return (
        f"[context] compacted {result.summarized_turns} earlier turn(s), "
        f"about {result.before_tokens} -> {result.after_tokens} tokens."
    )


def cleared_line(result: ClearingResult) -> str:
    """Build the one-line note shown when old tool results are cleared."""
    return (
        f"[context] cleared {result.cleared_results} old tool result(s), "
        f"about {result.before_tokens} -> {result.after_tokens} tokens."
    )


class Renderer:
    """Render assistant output, tool activity and approval prompts."""

    def __init__(
        self,
        console: Console | None = None,
        thinking_visible: Callable[[], bool] | None = None,
        command_output: Callable[[], CommandOutputSettings] | None = None,
    ):
        self._command_output = command_output
        self._console = console or Console()
        self._glyphs = glyphs_for(self._console)
        self._label_pending = False
        self._streamed = False
        self._thinking_visible = thinking_visible
        self._thinking_label_pending = False
        self._thinking_streamed = False
        # Counts reasoning characters received, shown or not, so the session
        # can tell "the model sent no reasoning" from "the display is off".
        self.thinking_chars_received = 0

    @property
    def console(self) -> Console:
        return self._console

    @property
    def glyphs(self) -> Glyphs:
        return self._glyphs

    def banner(
        self,
        workspace: Path,
        model_name: str,
        sandbox: str | None = None,
        version: str | None = None,
    ) -> None:
        """Show the startup banner: a small panel with the session facts."""
        facts = Table.grid(padding=(0, 2))
        facts.add_column(style="dim", no_wrap=True)
        facts.add_column(overflow="fold")
        facts.add_row("workspace", Text(str(workspace)))
        facts.add_row("model", Text(model_name, style="cyan"))
        if sandbox:
            unsafe = "no sandbox" in sandbox
            facts.add_row("commands", Text(sandbox, style="bold red" if unsafe else ""))
        title = Text("termcoder", style="bold cyan")
        if version:
            title.append(f" {version}", style="dim")
        self._console.print(
            Panel(
                facts,
                title=title,
                title_align="left",
                border_style="cyan",
                box=box.ROUNDED,
                expand=False,
                padding=(0, 1),
            )
        )
        self._console.print(
            "Type a message, or /help for commands. Ctrl-D to exit.", style="dim"
        )

    # Every line printer below turns Rich markup off. The text they receive is
    # data (file contents, model names, usage strings such as "/model [name]"),
    # and with markup on, anything in square brackets is read as a style tag
    # and silently dropped from the output.

    def info(self, text: str) -> None:
        self._console.print(text, style="cyan", markup=False, highlight=False)

    def status(self, text: str) -> None:
        """Print a dim status line, used for startup facts like the repo map."""
        self._console.print(text, style="dim", markup=False, highlight=False)

    def warning(self, text: str) -> None:
        self._console.print(text, style="yellow", markup=False, highlight=False)

    def error(self, text: str) -> None:
        self._console.print(text, style="bold red", markup=False, highlight=False)

    def plain(self, text: str) -> None:
        self._console.print(text, markup=False, highlight=False)

    def tool_progress(self, text: str) -> None:
        self._console.print(f"  {text}", style="dim", markup=False, highlight=False)

    def notice(self, title: str, lines: Sequence[str], style: str = "red") -> None:
        """Print a boxed notice that must not be missed, one bullet per line."""
        body = Table.grid(padding=(0, 1))
        body.add_column(no_wrap=True)
        body.add_column(overflow="fold")
        for line in lines:
            body.add_row(Text("-", style=style), Text(line))
        self._console.print(
            Panel(
                body,
                title=Text(title, style=f"bold {style}"),
                title_align="left",
                border_style=style,
                box=box.HEAVY,
                padding=(0, 1),
            )
        )

    def table(
        self,
        rows: Sequence[Sequence[str]],
        headers: Sequence[str] | None = None,
        title: str | None = None,
    ) -> None:
        """Print rows as columns that line up, the first column highlighted.

        Rich measures each column, so alignment never depends on hand-typed
        spaces. Cells are plain text: square brackets are shown literally.
        """
        if title:
            self._console.print(title, style="bold", markup=False, highlight=False)
        if not rows:
            return
        grid = Table(
            box=None,
            show_header=bool(headers),
            header_style="dim",
            padding=(0, 2, 0, 0),
            pad_edge=False,
        )
        column_count = max(len(row) for row in rows)
        for index in range(column_count):
            header = headers[index] if headers and index < len(headers) else ""
            if index == 0:
                grid.add_column(header, style="cyan", no_wrap=True)
            else:
                grid.add_column(header, overflow="fold")
        for row in rows:
            cells = [Text(cell) for cell in row]
            cells += [Text("")] * (column_count - len(cells))
            grid.add_row(*cells)
        self._console.print(Panel(grid, box=box.SIMPLE, expand=False, padding=(0, 1)))

    def begin_assistant(self) -> None:
        """Prepare for assistant output. Labels are printed lazily."""
        self._label_pending = True
        self._streamed = False
        self._thinking_label_pending = True
        self._thinking_streamed = False

    def stream_assistant(self, text: str) -> None:
        """Print a streamed token from the assistant."""
        if self._label_pending:
            self._close_thinking_block()
            self._console.print()
            self._console.print("assistant", style="bold green")
            self._label_pending = False
        self._streamed = True
        self._console.print(text, end="", markup=False, highlight=False, soft_wrap=True)

    def stream_thinking(self, text: str) -> None:
        """Print a streamed reasoning token, when reasoning display is enabled.

        Reasoning is hidden by default so the terminal looks exactly as before.
        When the session toggle enables it, the reasoning streams in dim text
        under its own label, which reassures the user that a slow local model
        is working rather than hung.
        """
        self.thinking_chars_received += len(text)
        if self._thinking_visible is None or not self._thinking_visible():
            return
        if self._thinking_label_pending:
            self._console.print()
            self._console.print("thinking", style="dim italic")
            self._thinking_label_pending = False
        self._thinking_streamed = True
        self._console.print(
            text, end="", style="dim", markup=False, highlight=False, soft_wrap=True
        )

    def end_assistant(self) -> None:
        """Finish an assistant turn, adding a newline only if text was printed."""
        if not self._streamed:
            self._close_thinking_block()
        if self._streamed:
            self._console.print()
        self._label_pending = False
        self._streamed = False
        self._thinking_label_pending = False

    def _close_thinking_block(self) -> None:
        """End a streamed reasoning block with a newline, once."""
        if self._thinking_streamed:
            self._console.print()
            self._thinking_streamed = False

    def tool_started(self, name: str, raw_args: str) -> None:
        line = Text("  ")
        line.append(f"{self._glyphs.tool} ", style="cyan")
        line.append(name, style="bold")
        preview = format_tool_args(raw_args)
        if preview:
            line.append(f"  {preview}", style="dim")
        self._console.print(line, highlight=False)

    def tool_finished(self, name: str, result: ToolResult) -> None:
        summary = result.display or ("ok" if result.ok else "failed")
        style = "green" if result.ok else "red"
        mark = self._glyphs.ok if result.ok else self._glyphs.fail
        line = Text("  ")
        line.append(f"{mark} ", style=style)
        line.append(name, style=style)
        line.append(f"  {summary}", style="dim")
        self._console.print(line, highlight=False)
        for label, text in self._streams_to_show(result):
            self._print_stream(label, text)

    def _streams_to_show(self, result: ToolResult) -> list[tuple[str, str]]:
        if self._command_output is None:
            return []
        return shown_streams(result, self._command_output())

    def _print_stream(self, label: str, text: str) -> None:
        """Print one output stream in a dim box under its tool line.

        ANSI color codes in the output are interpreted, so colored test or
        compiler output looks the way it would in a terminal.
        """
        border = "red" if label == "stderr" else "bright_black"
        panel = Panel(
            Text.from_ansi(text),
            title=Text(label, style=border),
            title_align="left",
            border_style=border,
            box=box.ROUNDED,
            padding=(0, 1),
        )
        self._console.print(Padding(panel, (0, 0, 0, 2)))

    def context_cleared(self, result: ClearingResult) -> None:
        """Note that old tool results were cleared to save context space."""
        self.tool_progress(cleared_line(result))

    def queued(self, text: str) -> None:
        """Confirm that a message typed during a turn will be sent after it.

        This can arrive while the model's reply is streaming, so the line in
        progress is ended first.
        """
        if self._streamed or self._thinking_streamed:
            self._console.print()
        self.tool_progress(f"queued for after this turn: {text}")

    def compacted(self, result: CompactionResult) -> None:
        """Note that the conversation was compacted to save context space."""
        self._console.print(f"  {compacted_line(result)}", style="dim", markup=False)

    def usage(self, turn: UsageStats, session: UsageStats) -> None:
        """Show a one-line token and cost readout after a turn."""
        self._console.print(
            f"  {usage_line(turn, session)}", style="dim", markup=False
        )

    def usage_report(self, session: UsageStats) -> None:
        """Show the full session usage report for the /usage command."""
        if session.calls == 0:
            self.info("No model calls yet this session.")
            return
        cached = (
            f" ({_format_tokens(session.cached_tokens)} served from cache)"
            if session.cached_tokens
            else ""
        )
        rows = [
            ("model calls", str(session.calls)),
            ("input", f"{session.prompt_tokens:,} tokens{cached}"),
            ("output", f"{session.completion_tokens:,} tokens"),
        ]
        if session.cost_usd > 0:
            rows.append(("estimated cost", _format_cost(session.cost_usd)))
        self.table(rows, title="Session usage")
        self.tool_progress(
            "Figures are estimates and include compaction summary calls."
        )

    def undone(self, result: UndoResult | None) -> None:
        """Report the outcome of an undo request."""
        if result is None:
            self.info("There is nothing to undo.")
            return
        counts = []
        if result.restored:
            counts.append(f"restored {len(result.restored)}")
        if result.deleted:
            counts.append(f"removed {len(result.deleted)}")
        if result.skipped:
            counts.append(f"skipped {len(result.skipped)}")
        summary = ", ".join(counts) if counts else "no files affected"
        self.info(f"Undid '{result.label}': {summary}.")
        for path in result.restored:
            self.tool_progress(f"restored {path}")
        for path in result.deleted:
            self.tool_progress(f"removed {path}")
        for path in result.skipped:
            self.tool_progress(f"skipped {path} (could not restore)")

    def render_approval(self, request: ApprovalRequest) -> None:
        """Show what is about to happen so the user can decide."""
        self._console.print()
        border = "red" if request.destructive else "yellow"
        parts: list = [Text(request.summary, style="bold")]
        if request.detail:
            parts.append(self._detail_renderable(request))
        self._console.print(
            Panel(
                Group(*parts),
                title=Text("Approval needed", style=f"bold {border}"),
                title_align="left",
                border_style=border,
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )
        if request.note:
            self.warning(request.note)

    @staticmethod
    def _detail_renderable(request: ApprovalRequest):
        if request.detail_kind == "diff":
            return Syntax(request.detail, "diff", theme="ansi_dark", word_wrap=True)
        if request.detail_kind == "command":
            return Syntax(request.detail, "bash", theme="ansi_dark", word_wrap=True)
        return Text(request.detail)
