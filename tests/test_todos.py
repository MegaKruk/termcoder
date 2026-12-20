"""Tests for the optional task-list tool and the /todo command."""

from __future__ import annotations

import io
import json
from dataclasses import replace

import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from agent_helpers import ScriptedLLM, make_agent, make_config, reply, tool_call
from termcoder.config import load_config
from termcoder.context import ContextManager
from termcoder.sandbox import runner as runner_module
from termcoder.sessions.store import SessionStore
from termcoder.tools import build_default_registry
from termcoder.tools.todos import TODO_TOOL_NAME, TodoList, UpdateTodosTool
from termcoder.ui.repl import Repl


def _items(*pairs):
    return [{"content": content, "status": status} for content, status in pairs]


def _update(call_id, *pairs):
    return tool_call(call_id, TODO_TOOL_NAME, json.dumps({"items": _items(*pairs)}))


# The list itself


def test_list_renders_as_a_checklist_with_a_summary():
    todos = TodoList()
    assert todos.render() == "(the task list is empty)" and todos.summary() == "empty"
    todos.replace(
        _items(("read the code", "done"), ("write the fix", "in_progress"), ("test", "pending"))
    )
    assert todos.lines() == ["[x] read the code", "[>] write the fix", "[ ] test"]
    assert todos.summary() == "1 of 3 done, 1 in progress"
    assert len(todos) == 3


def test_changes_are_persisted_but_loading_is_not():
    saved = []
    todos = TodoList(on_change=saved.append)
    todos.load(_items(("a", "pending")))
    assert saved == []
    todos.replace(_items(("a", "done"), ("  ", "pending")))
    # Blank items are dropped.
    assert saved == [_items(("a", "done"))]
    # What is handed out is a copy.
    todos.items[0]["content"] = "changed"
    assert todos.items[0]["content"] == "a"


# The tool


def _agent(tmp_path, replies, todos=None, **options):
    todos = todos if todos is not None else TodoList()
    registry = build_default_registry(make_config(tmp_path))
    registry.register(UpdateTodosTool(todos))
    llm = ScriptedLLM(replies)
    agent, session, ui = make_agent(
        tmp_path, llm, registry=registry, todos=todos, **options
    )
    todos._on_change = session.set_todos
    return agent, session, ui, llm, todos


def test_the_tool_replaces_the_list_and_stores_it_with_the_session(tmp_path):
    agent, session, ui, _, todos = _agent(
        tmp_path,
        [
            reply(calls=[_update("c1", ("plan", "in_progress"), ("build", "pending"))]),
            reply(calls=[_update("c2", ("plan", "done"), ("build", "in_progress"))]),
            reply("done"),
        ],
    )
    agent.run_turn("do the task")
    assert todos.lines() == ["[x] plan", "[>] build"]
    result = session.messages[2]["content"]
    assert result.startswith("Task list saved:") and "[>] plan" in result
    assert ui.finished[-1][1].display == "1 of 2 done, 1 in progress"
    # It needs no approval and survives a restart.
    reopened = SessionStore(make_config(tmp_path).sessions_dir).open(session.meta.id)
    assert reopened.meta.todos == _items(("plan", "done"), ("build", "in_progress"))
    restored = TodoList()
    restored.load(reopened.meta.todos)
    assert restored.lines() == todos.lines()


def test_invalid_updates_are_reported_to_the_model_and_change_nothing(tmp_path):
    bad_status = tool_call(
        "c1", TODO_TOOL_NAME, '{"items": [{"content": "x", "status": "started"}]}'
    )
    empty_content = tool_call("c2", TODO_TOOL_NAME, '{"items": [{"content": ""}]}')
    agent, session, _, _, todos = _agent(
        tmp_path, [reply(calls=[bad_status, empty_content]), reply("ok")]
    )
    todos.load(_items(("keep me", "pending")))
    agent.run_turn("go")
    results = [m["content"] for m in session.messages if m["role"] == "tool"]
    assert all(text.startswith("Tool error:") for text in results)
    assert todos.lines() == ["[ ] keep me"]


def test_updates_in_one_step_are_applied_in_order_not_at_once(tmp_path):
    assert UpdateTodosTool(TodoList()).parallel_safe is False
    agent, _, _, _, todos = _agent(
        tmp_path,
        [
            reply(calls=[_update("c1", ("first", "pending")), _update("c2", ("second", "done"))]),
            reply("ok"),
        ],
        max_parallel_tools=4,
    )
    agent.run_turn("go")
    assert todos.lines() == ["[x] second"]


def test_the_list_is_restated_only_when_no_update_is_left_in_view(tmp_path):
    manager = ContextManager(
        auto_compact=False, compact_threshold=0.8, keep_recent_turns=1,
        context_window=100_000,
    )
    agent, session, _, llm, todos = _agent(
        tmp_path,
        [
            reply(calls=[_update("c1", ("plan", "done"), ("build", "in_progress"))]),
            reply("working"),
            reply("still here"),
            reply("after summary"),
        ],
        context_manager=manager,
    )
    agent.run_turn("do the task")
    agent.run_turn("continue")
    # The update call is still in the conversation: nothing is added.
    assert "Your current task list" not in llm.requests[-1][0]["content"]

    # Once the turn holding the update is summarized away, the list is restated.
    session.set_summary("The agent planned the task.", 4)
    agent.run_turn("continue")
    system = llm.requests[-1][0]["content"]
    assert "Your current task list" in system
    assert "[x] plan" in system and "[>] build" in system


def test_nothing_is_restated_for_an_empty_list_or_without_the_tool(tmp_path):
    agent, _, _, llm, _ = _agent(tmp_path, [reply("hi")])
    agent.run_turn("hello")
    assert "Your current task list" not in llm.requests[-1][0]["content"]

    todos = TodoList()
    todos.load(_items(("left over", "pending")))
    plain_llm = ScriptedLLM([reply("hi")])
    plain_agent, _, _ = make_agent(tmp_path, plain_llm, todos=None)
    plain_agent.run_turn("hello")
    assert "left over" not in plain_llm.requests[-1][0]["content"]


# The /todo command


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
        instance.config = config
        yield instance


class _FakeAgent:
    def __init__(self):
        self.turns = []

    def run_turn(self, line, cancel=None):
        self.turns.append(line)


def test_the_tool_is_off_until_asked_for(repl):
    assert TODO_TOOL_NAME not in repl._tools.names()
    assert TODO_TOOL_NAME not in repl._system_prompt
    repl._cmd_todo("")
    shown = repl.sink.getvalue()
    assert "Task-list tool: off" in shown and "/todo <what to do>" in shown


def test_todo_on_and_off_switch_the_tool_and_the_system_prompt(repl):
    repl._cmd_todo("on")
    assert TODO_TOOL_NAME in repl._tools.names()
    assert TODO_TOOL_NAME in repl._system_prompt
    assert TODO_TOOL_NAME in [s["function"]["name"] for s in repl._tools.schemas()]
    # Switching on twice is harmless.
    repl._cmd_todo("on")
    assert repl._tools.names().count(TODO_TOOL_NAME) == 1

    repl._cmd_todo("off")
    assert TODO_TOOL_NAME not in repl._tools.names()
    assert TODO_TOOL_NAME not in repl._system_prompt
    repl._cmd_todo("off")


def test_todo_with_a_task_switches_the_tool_on_and_runs_a_planning_turn(repl):
    repl._cmd_todo("on")
    repl._cmd_todo("off")
    fake = _FakeAgent()
    repl._build_agent = lambda: fake
    repl._agent = fake
    repl._cmd_todo("migrate the tests to pytest")
    assert TODO_TOOL_NAME in repl._tools.names()
    assert len(fake.turns) == 1
    sent = fake.turns[0]
    assert "Task: migrate the tests to pytest" in sent
    assert TODO_TOOL_NAME in sent


def test_todo_shows_and_clears_the_list(repl):
    repl._cmd_todo("on")
    repl._todos.replace(_items(("plan", "done"), ("build", "pending")))
    # The list is stored with the session as it changes.
    assert repl._session.meta.todos == _items(("plan", "done"), ("build", "pending"))
    repl._cmd_todo("")
    shown = repl.sink.getvalue()
    assert "[x] plan" in shown and "[ ] build" in shown and "1 of 2 done" in shown

    repl._cmd_todo("clear")
    assert len(repl._todos) == 0 and repl._session.meta.todos == []
    # Switching the tool off keeps the list; clearing is a separate choice.
    repl._todos.replace(_items(("again", "pending")))
    repl._cmd_todo("off")
    assert len(repl._todos) == 1


def test_the_list_follows_the_session(repl):
    repl._cmd_todo("on")
    repl._todos.replace(_items(("first session task", "pending")))
    first_id = repl._session.meta.id
    repl._cmd_new("")
    assert len(repl._todos) == 0
    repl._cmd_resume(first_id)
    assert repl._todos.lines() == ["[ ] first session task"]


def test_the_tool_can_be_on_from_the_start(repl, monkeypatch):
    config = replace(repl.config, todo_tool=True)
    with create_pipe_input() as pipe:
        monkeypatch.setattr(
            "termcoder.ui.repl.PromptSession",
            lambda **kwargs: PromptSession(input=pipe, output=DummyOutput(), **kwargs),
        )
        other = Repl(config)
    assert TODO_TOOL_NAME in other._tools.names()
    assert TODO_TOOL_NAME in other._system_prompt


def test_todo_is_listed_in_help(repl):
    names = [command.name for command in repl._commands]
    assert any(name.startswith("/todo") for name in names)
    assert any(name.startswith("/context") for name in names)
