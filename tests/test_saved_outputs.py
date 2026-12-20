"""Tests for saving long tool output to files the model can read back."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from agent_helpers import ScriptedLLM, make_agent, make_config, reply, tool_call
from termcoder.context import ContextManager
from termcoder.sessions.outputs import OutputStore
from termcoder.sessions.store import SessionStore
from termcoder.tools import build_default_registry
from termcoder.tools.base import ReadOnlyTool, ToolResult


class _Args(BaseModel):
    lines: int = 0
    marker: str = "line"


def _text(lines, marker="line"):
    return "\n".join(f"{marker} {number}" for number in range(1, lines + 1))


class _VerboseTool(ReadOnlyTool):
    """Stands in for a command with long output."""

    name = "verbose"
    description = "prints many lines"
    args_model = _Args
    save_long_output = True
    parallel_safe = False

    def _run(self, args, context):
        return ToolResult(content=_text(args.lines, args.marker))


class _PreShortenedTool(_VerboseTool):
    """A tool that shortens its own output, as run_command does."""

    name = "preshortened"

    def _run(self, args, context):
        return ToolResult(content="start ... end", full_content=_text(args.lines))


class _UnsavedTool(_VerboseTool):
    name = "unsaved"
    save_long_output = False


def _setup(tmp_path, replies, *, save=True, limit=1000, context_manager=None):
    config = make_config(tmp_path)
    registry = build_default_registry(config)
    for tool in (_VerboseTool(), _PreShortenedTool(), _UnsavedTool()):
        registry.register(tool)
    llm = ScriptedLLM(replies)
    outputs_dir = tmp_path / ".termcoder" / "outputs" / "session-1"
    agent, session, ui = make_agent(
        tmp_path,
        llm,
        registry=registry,
        max_tool_result_chars=limit,
        outputs=OutputStore(outputs_dir, tmp_path) if save else None,
        context_manager=context_manager,
    )
    return agent, session, llm, outputs_dir


def _verbose(call_id, lines, name="verbose", marker="line"):
    return tool_call(call_id, name, json.dumps({"lines": lines, "marker": marker}))


def test_store_numbers_files_and_reports_workspace_relative_paths(tmp_path):
    store = OutputStore(tmp_path / ".termcoder" / "outputs" / "abc", tmp_path)
    first = store.save("run_command", "one\ntwo\nthree")
    second = store.save("mcp__server__tool/with:odd chars", "x")
    assert first.path == ".termcoder/outputs/abc/0001-run_command.txt"
    assert (first.chars, first.lines) == (13, 3)
    assert second.path.startswith(".termcoder/outputs/abc/0002-mcp__server__tool_with_odd_chars")
    assert (tmp_path / first.path).read_text() == "one\ntwo\nthree\n"
    # Numbering continues after a restart of the program.
    again = OutputStore(tmp_path / ".termcoder" / "outputs" / "abc", tmp_path)
    assert again.save("run_command", "y").path.endswith("0003-run_command.txt")


def test_long_output_is_saved_and_the_result_says_where(tmp_path):
    agent, session, _, outputs_dir = _setup(
        tmp_path, [reply(calls=[_verbose("c1", 500)]), reply("done")]
    )
    agent.run_turn("run it")
    result = session.messages[2]["content"]
    saved = list(outputs_dir.glob("*.txt"))
    assert len(saved) == 1
    relative = saved[0].relative_to(tmp_path).as_posix()
    assert relative in result
    assert "500 lines" in result and "read_file" in result
    # The model still gets the start and the end directly.
    assert result.startswith("line 1\n") and "line 500" in result
    assert len(result) < 1600
    # The file holds everything.
    assert saved[0].read_text() == _text(500) + "\n"
    # The session remembers the file and which message it belongs to.
    entry = session.meta.saved_outputs[0]
    assert entry["path"] == relative and entry["tool"] == "verbose"
    assert entry["lines"] == 500 and entry["message_index"] == 2
    assert session.messages[entry["message_index"]]["role"] == "tool"


def test_the_model_can_read_the_saved_file_back_with_read_file(tmp_path):
    agent, session, llm, outputs_dir = _setup(
        tmp_path, [reply(calls=[_verbose("c1", 500)]), reply("looking")]
    )
    agent.run_turn("run it")
    path = session.meta.saved_outputs[0]["path"]
    llm._replies.extend(
        [
            reply(calls=[tool_call(
                "c2", "read_file",
                json.dumps({"path": path, "start_line": 250, "end_line": 252}),
            )]),
            reply("found it"),
        ]
    )
    agent.run_turn("what was in the middle?")
    read_back = session.messages[-2]["content"]
    assert "line 250" in read_back and "line 252" in read_back
    assert "line 249" not in read_back


def test_output_shortened_by_the_tool_itself_is_saved_in_full(tmp_path):
    agent, session, _, outputs_dir = _setup(
        tmp_path, [reply(calls=[_verbose("c1", 300, name="preshortened")]), reply("ok")]
    )
    agent.run_turn("run it")
    result = session.messages[2]["content"]
    assert result.startswith("start ... end")
    saved = list(outputs_dir.glob("*.txt"))
    assert len(saved) == 1 and saved[0].read_text() == _text(300) + "\n"
    assert saved[0].relative_to(tmp_path).as_posix() in result


def test_short_output_and_other_tools_are_not_saved(tmp_path):
    agent, session, _, outputs_dir = _setup(
        tmp_path,
        [
            reply(calls=[_verbose("c1", 5), _verbose("c2", 500, name="unsaved")]),
            reply("ok"),
        ],
    )
    agent.run_turn("run it")
    assert not outputs_dir.exists()
    assert session.meta.saved_outputs == []
    assert session.messages[2]["content"] == _text(5)
    assert "Ask for a narrower slice" in session.messages[3]["content"]


def test_saving_can_be_switched_off(tmp_path):
    agent, session, _, outputs_dir = _setup(
        tmp_path, [reply(calls=[_verbose("c1", 500)]), reply("ok")], save=False
    )
    agent.run_turn("run it")
    assert not outputs_dir.exists()
    assert "Ask for a narrower slice" in session.messages[2]["content"]


def test_a_failed_save_falls_back_to_the_plain_shortened_result(tmp_path):
    agent, session, _, outputs_dir = _setup(
        tmp_path, [reply(calls=[_verbose("c1", 500)]), reply("ok")]
    )
    # A file where the directory should be makes every save fail.
    outputs_dir.parent.mkdir(parents=True)
    outputs_dir.write_text("in the way")
    agent.run_turn("run it")
    result = session.messages[2]["content"]
    assert "Ask for a narrower slice" in result
    assert session.meta.saved_outputs == []
    assert session.messages[-1]["content"] == "ok"


def test_saved_outputs_survive_reloading_the_session(tmp_path):
    agent, session, _, _ = _setup(
        tmp_path, [reply(calls=[_verbose("c1", 500)]), reply("ok")]
    )
    agent.run_turn("run it")
    reloaded = SessionStore(make_config(tmp_path).sessions_dir).open(session.meta.id)
    assert reloaded.meta.saved_outputs == session.meta.saved_outputs


def _manager(window=100_000, **options):
    options.setdefault("clear_tool_results", True)
    return ContextManager(
        auto_compact=True,
        compact_threshold=0.8,
        keep_recent_turns=1,
        context_window=window,
        **options,
    )


def test_the_file_is_named_in_the_placeholder_once_the_result_is_cleared(tmp_path):
    manager = _manager()
    agent, session, llm, _ = _setup(
        tmp_path,
        [reply(calls=[_verbose("c1", 500)]), reply("ok"), reply("second"), reply("third")],
        context_manager=manager,
        limit=2000,
    )
    agent.run_turn("run it")
    agent.run_turn("next")
    path = session.meta.saved_outputs[0]["path"]
    # Clear everything before the last turn.
    session.set_cleared_through(len(session.messages) - 2)
    agent.run_turn("and again")
    sent = llm.requests[-1]
    cleared = [m for m in sent if m.get("role") == "tool"][0]["content"]
    assert "was cleared to save context space" in cleared
    assert path in cleared and "read_file" in cleared
    # The transcript on disk still has the original result.
    assert session.messages[2]["content"].startswith("line 1\n")


def test_the_file_is_listed_for_the_model_once_its_turn_is_summarized(tmp_path):
    manager = _manager()
    agent, session, llm, _ = _setup(
        tmp_path,
        [reply(calls=[_verbose("c1", 500)]), reply("ok"), reply("second"), reply("third")],
        context_manager=manager,
    )
    agent.run_turn("run it")
    path = session.meta.saved_outputs[0]["path"]
    agent.run_turn("next")
    # While the result is still in the conversation the file is not listed twice.
    assert manager.saved_outputs_text(session) is None
    assert path not in llm.requests[-1][0]["content"]

    # Summarize the first turn away, as compaction would.
    session.set_summary("The user ran a verbose command.", 4)
    agent.run_turn("what did that command print?")
    sent = llm.requests[-1]
    system = sent[0]["content"]
    assert "Summary of earlier conversation" in system
    assert path in system and "500 lines" in system and "verbose" in system
    assert "read_file" in system
    # Nothing else in the request mentions the file any more.
    assert all(path not in str(m.get("content")) for m in sent[1:])
    # And the file itself is still there to be read.
    assert (tmp_path / path).is_file()


def test_only_the_most_recent_saved_files_are_listed(tmp_path):
    manager = _manager()
    session = SessionStore(tmp_path / "sessions").create(model="t")
    for number in range(30):
        session.add_saved_output(
            {"path": f"out/{number:04d}.txt", "tool": "run_command",
             "about": f"cmd {number}", "chars": 10, "lines": 1, "message_index": number}
        )
    session.set_summary("summary", 100)
    text = manager.saved_outputs_text(session)
    assert "out/0029.txt" in text and "out/0010.txt" in text
    assert "out/0009.txt" not in text
