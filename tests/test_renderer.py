"""Tests for terminal rendering: aligned tables, literal brackets, glyphs."""

from __future__ import annotations

import io

from rich.console import Console

from termcoder.approval.types import ApprovalRequest
from termcoder.remote.bus import EventBus
from termcoder.tools.base import ToolResult
from termcoder.ui.broadcast import BroadcastingRenderer
from termcoder.ui.renderer import (
    Renderer,
    aligned_rows,
    format_tool_args,
    glyphs_for,
)

_ROWS = [
    ("/help", "Show this help."),
    ("/model [name]", "Show the active model, or switch."),
    ("/memory [reload|section]", "Show project memory."),
]


def _renderer(width: int = 100) -> tuple[Renderer, io.StringIO]:
    sink = io.StringIO()
    return Renderer(console=Console(file=sink, force_terminal=False, width=width)), sink


def _description_columns(output: str, rows) -> set[int]:
    columns = set()
    for usage, description in rows:
        line = next(line for line in output.splitlines() if description in line)
        assert usage in line
        columns.add(line.index(description))
    return columns


def test_table_keeps_square_brackets_and_aligns_columns():
    renderer, sink = _renderer()
    renderer.table(_ROWS, title="Commands")
    output = sink.getvalue()
    assert "/model [name]" in output
    assert "/memory [reload|section]" in output
    assert len(_description_columns(output, _ROWS)) == 1


def test_plain_and_info_show_brackets_literally():
    renderer, sink = _renderer()
    renderer.plain("usage: /map [refresh]")
    renderer.info("see [docs]")
    renderer.warning("bad [value]")
    renderer.error("failed [red]now[/red]")
    output = sink.getvalue()
    assert "/map [refresh]" in output
    assert "see [docs]" in output
    assert "bad [value]" in output
    assert "failed [red]now[/red]" in output


def test_aligned_rows_pads_every_column():
    text = aligned_rows(_ROWS)
    assert len(_description_columns(text, _ROWS)) == 1
    assert aligned_rows([]) == ""


def test_broadcast_table_publishes_one_aligned_block():
    bus = EventBus()
    console = Console(file=io.StringIO(), force_terminal=False, width=100)
    BroadcastingRenderer(bus, console=console).table(_ROWS, title="Commands")
    events = [event.to_payload() for event in bus.history()]
    assert len(events) == 1
    text = events[0]["text"]
    assert text.startswith("Commands\n")
    assert len(_description_columns(text, _ROWS)) == 1


def test_format_tool_args_summarizes_json_objects():
    assert format_tool_args('{"path": "a.txt", "start_line": 3}') == "path=a.txt start_line=3"
    assert format_tool_args("") == ""
    assert format_tool_args("{not json") == "{not json"
    assert format_tool_args("[1, 2]") == "[1, 2]"
    long_value = format_tool_args('{"content": "' + "x" * 500 + '"}')
    assert len(long_value) < 120 and long_value.endswith("...")


def test_tool_lines_name_the_tool_and_outcome():
    renderer, sink = _renderer()
    renderer.tool_started("read_file", '{"path": "[a].txt"}')
    renderer.tool_finished("read_file", ToolResult(content="x", display="read [a].txt"))
    renderer.tool_finished("run_command", ToolResult(content="x", ok=False))
    output = sink.getvalue()
    assert "read_file  path=[a].txt" in output
    assert "read_file  read [a].txt" in output
    assert "run_command  failed" in output


def test_glyphs_fall_back_to_ascii_without_utf():
    ascii_console = Console(file=io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))
    for glyph in vars(glyphs_for(ascii_console)).values():
        assert glyph.isascii()
    utf_console = Console(file=io.TextIOWrapper(io.BytesIO(), encoding="utf-8"))
    assert not glyphs_for(utf_console).ok.isascii()


def test_banner_and_approval_render_their_facts():
    renderer, sink = _renderer()
    renderer.banner("/work/space", "ollama_chat/devstral", sandbox="podman container", version="9.9")
    renderer.render_approval(
        ApprovalRequest(
            tool_name="run_command",
            summary="Run a shell command (in a sandbox)",
            detail="echo [hi]",
            detail_kind="command",
            note="Runs in a container.",
        )
    )
    output = sink.getvalue()
    for expected in (
        "termcoder 9.9", "/work/space", "ollama_chat/devstral", "podman container",
        "Approval needed", "Run a shell command (in a sandbox)", "echo [hi]",
        "Runs in a container.",
    ):
        assert expected in output
