"""Tests for clearing old tool results before the conversation is compacted."""

from __future__ import annotations

import io
from dataclasses import replace

import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from agent_helpers import ScriptedLLM, conversation_is_valid, make_agent, reply, tool_call
from termcoder.config import load_config
from termcoder.context import ContextManager
from termcoder.errors import ConfigError
from termcoder.sandbox import runner as runner_module
from termcoder.sessions.store import SessionStore
from termcoder.ui.repl import Repl

# Varied text, so that every tokenizer counts it as a large result.
BIG = " ".join(f"word{number}" for number in range(800))


def _session(tmp_path):
    return SessionStore(tmp_path / "sessions").create(model="test")


def _add_tool_turn(session, number, result=BIG, tool="read_file"):
    """One turn: a question, a tool call with its result, and an answer."""
    session.append({"role": "user", "content": f"question {number}"})
    session.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"call_{number}",
                    "type": "function",
                    "function": {"name": tool, "arguments": "{}"},
                }
            ],
        }
    )
    session.append({"role": "tool", "tool_call_id": f"call_{number}", "content": result})
    session.append({"role": "assistant", "content": f"answer {number}"})


def _manager(window=10_000, **options):
    options.setdefault("clear_tool_results", True)
    options.setdefault("clear_threshold", 0.5)
    options.setdefault("clear_after_turns", 2)
    options.setdefault("system_prompt_tokens", 0)
    return ContextManager(
        auto_compact=False,
        compact_threshold=0.8,
        keep_recent_turns=2,
        context_window=window,
        **options,
    )


def _tool_contents(messages):
    return [m["content"] for m in messages if m["role"] == "tool"]


def test_nothing_is_cleared_while_the_context_has_room(tmp_path):
    session = _session(tmp_path)
    for number in range(5):
        _add_tool_turn(session, number)
    manager = _manager(window=1_000_000)
    assert manager.maybe_clear(session) is None
    assert session.meta.cleared_through == 0
    assert manager.tail_messages(session) == session.messages


def test_results_older_than_the_kept_turns_are_cleared(tmp_path):
    session = _session(tmp_path)
    for number in range(5):
        _add_tool_turn(session, number)
    manager = _manager()
    result = manager.maybe_clear(session)

    assert result.cleared_results == 3
    assert result.after_tokens < result.before_tokens
    # The last two turns start at message 12.
    assert session.meta.cleared_through == 12
    shown = _tool_contents(manager.tail_messages(session))
    assert all("was cleared to save context space" in text for text in shown[:3])
    assert all(f"{len(BIG):,} characters" in text for text in shown[:3])
    assert shown[3:] == [BIG, BIG]


def test_only_tool_results_change(tmp_path):
    session = _session(tmp_path)
    for number in range(5):
        _add_tool_turn(session, number)
    manager = _manager()
    manager.maybe_clear(session)
    shown = manager.tail_messages(session)
    original = session.messages
    assert len(shown) == len(original)
    for before, after in zip(original, shown):
        if before["role"] == "tool":
            assert after["tool_call_id"] == before["tool_call_id"]
        else:
            assert after == before
    assert conversation_is_valid(shown)


def test_the_transcript_on_disk_is_never_altered(tmp_path):
    session = _session(tmp_path)
    for number in range(5):
        _add_tool_turn(session, number)
    _manager().maybe_clear(session)
    assert _tool_contents(session.messages) == [BIG] * 5
    reopened = SessionStore(tmp_path / "sessions").open(session.meta.id)
    assert _tool_contents(reopened.messages) == [BIG] * 5
    # The clearing position is remembered across restarts.
    assert reopened.meta.cleared_through == 12


def test_small_results_and_the_task_list_are_left_alone(tmp_path):
    session = _session(tmp_path)
    _add_tool_turn(session, 0, result="short result")
    _add_tool_turn(session, 1, result="Task list saved:\n" + "[ ] step\n" * 100,
                   tool="update_todos")
    for number in range(2, 6):
        _add_tool_turn(session, number)
    manager = _manager()
    result = manager.maybe_clear(session)
    shown = _tool_contents(manager.tail_messages(session))
    assert shown[0] == "short result"
    assert shown[1].startswith("Task list saved:")
    assert "was cleared" in shown[2] and "was cleared" in shown[3]
    assert result.cleared_results == 2


def test_clearing_does_not_move_again_until_the_threshold_is_passed_again(tmp_path):
    session = _session(tmp_path)
    for number in range(5):
        _add_tool_turn(session, number)
    manager = _manager()
    assert manager.maybe_clear(session) is not None
    first = manager.tail_messages(session)
    # Now under the threshold: later calls leave everything as it is, so the
    # start of the conversation stays byte-identical for prompt caching.
    assert manager.maybe_clear(session) is None
    _add_tool_turn(session, 5, result="small")
    assert manager.maybe_clear(session) is None
    assert session.meta.cleared_through == 12
    assert manager.tail_messages(session)[: len(first)] == first

    # Filling the context again moves the position forward.
    for number in range(6, 9):
        _add_tool_turn(session, number)
    again = manager.maybe_clear(session)
    assert again is not None and session.meta.cleared_through > 12


def test_nothing_happens_when_there_are_no_older_turns(tmp_path):
    session = _session(tmp_path)
    for number in range(2):
        _add_tool_turn(session, number, result="y" * 30_000)
    assert _manager().maybe_clear(session) is None
    assert session.meta.cleared_through == 0


def test_nothing_happens_when_older_turns_hold_no_large_results(tmp_path):
    session = _session(tmp_path)
    for number in range(3):
        _add_tool_turn(session, number, result="tiny")
    for number in range(3, 5):
        _add_tool_turn(session, number, result="y" * 30_000)
    assert _manager().maybe_clear(session) is None
    assert session.meta.cleared_through == 0


def test_clearing_can_be_switched_off_and_on(tmp_path):
    session = _session(tmp_path)
    for number in range(5):
        _add_tool_turn(session, number)
    manager = _manager(clear_tool_results=False)
    assert manager.maybe_clear(session) is None
    assert manager.tail_messages(session) == session.messages

    manager.set_clear_tool_results(True)
    assert manager.clears_tool_results
    assert manager.maybe_clear(session) is not None

    # Switching it off again keeps what was cleared, and clears nothing new.
    manager.set_clear_tool_results(False)
    for number in range(5, 9):
        _add_tool_turn(session, number)
    assert manager.maybe_clear(session) is None
    shown = _tool_contents(manager.tail_messages(session))
    assert sum("was cleared" in text for text in shown) == 3


def test_it_is_off_by_default_for_a_bare_context_manager(tmp_path):
    session = _session(tmp_path)
    for number in range(5):
        _add_tool_turn(session, number)
    manager = ContextManager(
        auto_compact=False, compact_threshold=0.8, keep_recent_turns=2,
        context_window=10_000,
    )
    assert manager.maybe_clear(session) is None


def test_no_known_context_window_means_no_clearing(tmp_path):
    session = _session(tmp_path)
    for number in range(5):
        _add_tool_turn(session, number)
    assert _manager(window=None).maybe_clear(session) is None


def test_clearing_works_together_with_a_summary(tmp_path):
    session = _session(tmp_path)
    for number in range(6):
        _add_tool_turn(session, number)
    # The first two turns are already summarized.
    session.set_summary("earlier work", 8)
    manager = _manager()
    result = manager.maybe_clear(session)
    assert result.cleared_results == 2
    tail = manager.tail_messages(session)
    assert tail[0] == {"role": "user", "content": "question 2"}
    shown = _tool_contents(tail)
    assert ["was cleared" in text for text in shown] == [True, True, False, False]


def test_compaction_summarizes_the_cleared_form(tmp_path):
    session = _session(tmp_path)
    for number in range(5):
        _add_tool_turn(session, number)

    class Summarizer:
        def __init__(self):
            self.seen = ""

        def complete(self, messages, tools=None, on_text=None):
            self.seen = "\n".join(str(m.get("content")) for m in messages)
            return type("R", (), {"message": type("M", (), {"content": "SUM"})(), "raw": None})()

    summarizer = Summarizer()
    manager = ContextManager(
        auto_compact=True, compact_threshold=0.8, keep_recent_turns=1,
        context_window=10_000, summarizer=summarizer,
        clear_tool_results=True, clear_threshold=0.5, clear_after_turns=2,
    )
    manager.maybe_clear(session)
    assert manager.force_compact(session) is not None
    assert "was cleared to save context space" in summarizer.seen
    # Turn 3 is summarized but was not cleared, so its result is there once.
    assert summarizer.seen.count(BIG) <= 1


def test_the_agent_clears_before_it_calls_the_model(tmp_path):
    manager = _manager()
    llm = ScriptedLLM([reply("final answer")])
    agent, session, ui = make_agent(tmp_path, llm, context_manager=manager)
    for number in range(5):
        _add_tool_turn(session, number)
    agent.run_turn("one more question")
    sent = llm.requests[0]
    contents = _tool_contents(sent)
    assert sum("was cleared" in text for text in contents) >= 3
    assert conversation_is_valid(sent)
    assert len(ui.cleared) == 1 and ui.cleared[0].cleared_results >= 3


# Settings and the /context command


def test_settings_are_read_from_the_config_file(tmp_path):
    (tmp_path / ".termcoder").mkdir()
    (tmp_path / ".termcoder" / "config.toml").write_text(
        "max_parallel_tools = 2\ninterrupt_keys = false\ntodo_tool = true\n"
        "[context]\nclear_tool_results = false\nclear_threshold = 0.5\n"
        "clear_after_turns = 5\nsave_long_outputs = false\n"
    )
    config = load_config(tmp_path)
    assert config.context.clear_tool_results is False
    assert config.context.clear_threshold == 0.5
    assert config.context.clear_after_turns == 5
    assert config.context.save_long_outputs is False
    assert config.max_parallel_tools == 2
    assert config.interrupt_keys is False and config.todo_tool is True


def test_defaults_when_the_config_file_says_nothing(tmp_path):
    config = load_config(tmp_path)
    assert config.context.clear_tool_results is True
    assert config.context.clear_threshold == 0.6
    assert config.context.clear_after_turns == 3
    assert config.context.save_long_outputs is True
    assert config.max_parallel_tools == 4
    assert config.interrupt_keys is True and config.todo_tool is False


@pytest.mark.parametrize(
    "text",
    [
        "[context]\nclear_threshold = 1.5\n",
        "[context]\nclear_threshold = 0\n",
        "[context]\nclear_after_turns = 0\n",
        "max_parallel_tools = 0\n",
    ],
)
def test_invalid_settings_are_rejected(tmp_path, text):
    (tmp_path / ".termcoder").mkdir()
    (tmp_path / ".termcoder" / "config.toml").write_text(text)
    with pytest.raises(ConfigError):
        load_config(tmp_path)


@pytest.fixture
def repl(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_module.shutil, "which", lambda name: None)
    config = load_config(tmp_path)
    config = replace(
        config, allow_run_command=False, repomap=replace(config.repomap, enabled=False)
    )
    with create_pipe_input() as pipe:
        monkeypatch.setattr(
            "termcoder.ui.repl.PromptSession",
            lambda **kwargs: PromptSession(input=pipe, output=DummyOutput(), **kwargs),
        )
        instance = Repl(config)
        sink = io.StringIO()
        instance._renderer._console = Console(file=sink, force_terminal=False, width=140)
        instance.sink = sink
        yield instance


def test_context_command_shows_the_status(repl):
    repl._cmd_context("")
    shown = repl.sink.getvalue()
    assert "in context" in shown and "clearing" in shown and "compaction" in shown
    assert "older than 3 turn(s)" in shown


def test_context_command_switches_clearing(repl):
    assert repl._context_manager.clears_tool_results
    repl._cmd_context("clearing off")
    assert not repl._context_manager.clears_tool_results
    # The choice outlives a rebuilt context manager (a model switch, /new).
    repl._context_manager = repl._build_context_manager()
    assert not repl._context_manager.clears_tool_results
    repl._cmd_context("")
    assert "off" in repl.sink.getvalue()
    repl._cmd_context("clearing on")
    assert repl._context_manager.clears_tool_results


def test_context_command_explains_a_wrong_argument(repl):
    repl._cmd_context("clearing maybe")
    assert "Usage: /context" in repl.sink.getvalue()
    assert repl._context_manager.clears_tool_results
