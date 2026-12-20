"""Tests for stopping a running turn.

They cover each layer the stop request passes through: the cancel token and
the helper that abandons blocked work, the model client's stream, the command
runners, MCP calls, the agent loop, the key watcher, the approval prompt, the
remote stop message, and the REPL's handling of what was typed meanwhile.
Everything runs offline; "the user presses Esc" is a call to ``cancel.trip``
or a byte written to a test keyboard.
"""

from __future__ import annotations

import asyncio
import io
import os
import sys
import threading
import time
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest
from pydantic import BaseModel
from prompt_toolkit import PromptSession
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.keys import Keys
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from agent_helpers import (
    RecordingUI,
    ScriptedLLM,
    conversation_is_valid,
    make_agent,
    reply,
    tool_call,
)
from termcoder.agent.loop import INTERRUPTED_MARK
from termcoder.approval.auto import AutoApprover
from termcoder.approval.types import ApprovalRequest
from termcoder.cancel import CancelToken, run_abandonable
from termcoder.config import ModelConfig, load_config
from termcoder.errors import ProviderError, TurnInterrupted
from termcoder.mcp.client import _BackgroundLoop
from termcoder.providers.llm_client import CompletionResult, LLMClient
from termcoder.remote.bus import EventBus
from termcoder.remote.server import make_client_message_handler
from termcoder.sandbox import runner as runner_module
from termcoder.sandbox.runner import ContainerCommandRunner, HostCommandRunner
from termcoder.config import SandboxSettings
from termcoder.tools.base import ReadOnlyTool, ToolContext, ToolRegistry, ToolResult
from termcoder.tools.run_command import RunCommandArgs, RunCommandTool
from termcoder.ui.approver import ConsoleApprover
from termcoder.ui.keys import TurnKeys, TypedText
from termcoder.ui.renderer import Renderer
from termcoder.ui.repl import Repl
from termcoder.workspace.paths import WorkspaceGuard

posix_only = pytest.mark.skipif(os.name != "posix", reason="uses POSIX shell commands")


def _wait_until(condition, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


# The cancel token and abandonable work


def test_token_trips_once_and_notifies_listeners():
    token = CancelToken()
    seen = []
    remove = token.add_listener(lambda: seen.append("a"))
    token.add_listener(lambda: seen.append("b"))
    remove()
    assert not token.tripped
    token.trip()
    token.trip()
    assert token.tripped and seen == ["b"]
    # A listener added afterwards runs at once.
    token.add_listener(lambda: seen.append("late"))
    assert seen == ["b", "late"]


def test_abandonable_work_returns_its_result_and_its_errors():
    assert run_abandonable(lambda: 7, None) == 7
    assert run_abandonable(lambda: 7, CancelToken()) == 7

    def fail():
        raise ProviderError("boom")

    with pytest.raises(ProviderError, match="boom"):
        run_abandonable(fail, CancelToken())


def test_abandonable_work_is_left_behind_when_the_token_trips():
    token = CancelToken()
    release = threading.Event()
    finished = threading.Event()

    def blocked():
        release.wait(10)
        finished.set()
        return "late"

    threading.Timer(0.1, token.trip).start()
    started = time.monotonic()
    with pytest.raises(TurnInterrupted):
        run_abandonable(blocked, token)
    # The caller got control back long before the work could finish.
    assert time.monotonic() - started < 2
    assert not finished.is_set()
    release.set()
    assert finished.wait(2)


def test_abandonable_work_does_not_start_after_a_trip():
    token = CancelToken()
    token.trip()
    ran = []
    with pytest.raises(TurnInterrupted):
        run_abandonable(lambda: ran.append(1), token)
    assert ran == []


def test_ctrl_c_while_waiting_trips_the_token(monkeypatch):
    token = CancelToken()
    release = threading.Event()

    class Interrupting:
        """An event whose wait is hit by Ctrl-C."""

        def __init__(self):
            self._event = threading.Event()

        def set(self):
            self._event.set()

        def is_set(self):
            return self._event.is_set()

        def wait(self, timeout=None):
            raise KeyboardInterrupt

    import termcoder.cancel as cancel_module

    real_event = threading.Event
    created = []

    def fake_event():
        # The second event created by run_abandonable is the one waited on.
        created.append(1)
        return Interrupting() if len(created) == 2 else real_event()

    monkeypatch.setattr(cancel_module.threading, "Event", fake_event)
    try:
        with pytest.raises(KeyboardInterrupt):
            run_abandonable(lambda: release.wait(5), token)
    finally:
        release.set()
    assert token.tripped


# The model client


class _Stream:
    """A streamed response that records whether it was closed."""

    def __init__(self, chunks):
        self._chunks = iter(chunks)
        self.closed = False
        self.delivered = 0

    def __iter__(self):
        return self

    def __next__(self):
        chunk = next(self._chunks)
        self.delivered += 1
        return chunk

    def close(self):
        self.closed = True


def _chunk(text):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])


def _fake_litellm(monkeypatch, stream):
    fake = ModuleType("litellm")
    fake.completion = lambda messages=None, stream=False, **kwargs: stream_object
    stream_object = stream

    def stream_chunk_builder(collected, messages=None):
        text = "".join(c.choices[0].delta.content for c in collected)
        message = SimpleNamespace(content=text, tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    fake.stream_chunk_builder = stream_chunk_builder
    monkeypatch.setitem(sys.modules, "litellm", fake)


def _client():
    return LLMClient(ModelConfig(name="t", model="ollama_chat/x", cache_prompts=False))


def test_stream_is_closed_when_asked_to_stop(monkeypatch):
    stream = _Stream([_chunk("one "), _chunk("two "), _chunk("three")])
    _fake_litellm(monkeypatch, stream)
    seen = []
    with pytest.raises(TurnInterrupted):
        _client().complete(
            [{"role": "user", "content": "hi"}],
            on_text=seen.append,
            should_stop=lambda: len(seen) >= 1,
        )
    assert seen == ["one "]
    assert stream.closed
    # Nothing further was pulled from the server after the stop.
    assert stream.delivered == 2


def test_stream_runs_to_the_end_when_not_stopped(monkeypatch):
    stream = _Stream([_chunk("one "), _chunk("two")])
    _fake_litellm(monkeypatch, stream)
    result = _client().complete(
        [{"role": "user", "content": "hi"}], should_stop=lambda: False
    )
    assert result.message.content == "one two"
    assert not stream.closed


def test_stream_is_closed_when_it_fails_midway(monkeypatch):
    class Failing(_Stream):
        def __next__(self):
            if self.delivered == 1:
                raise RuntimeError("connection reset")
            return super().__next__()

    stream = Failing([_chunk("one "), _chunk("two")])
    _fake_litellm(monkeypatch, stream)
    with pytest.raises(ProviderError, match="connection reset"):
        _client().complete([{"role": "user", "content": "hi"}])
    assert stream.closed


# Command runners


@posix_only
def test_host_command_is_stopped_when_the_token_trips(tmp_path):
    token = CancelToken()
    marker = tmp_path / "finished"
    threading.Timer(0.3, token.trip).start()
    started = time.monotonic()
    result = HostCommandRunner(tmp_path).run(
        f"echo started; sleep 20; touch {marker}", timeout=60, cancel=token
    )
    assert time.monotonic() - started < 10
    assert result.interrupted and not result.timed_out and not result.ok
    assert "started" in result.stdout
    # The whole process tree was killed: the command never reached its end.
    time.sleep(0.3)
    assert not marker.exists()


@posix_only
def test_host_command_still_times_out_and_finishes_with_a_token(tmp_path):
    token = CancelToken()
    runner = HostCommandRunner(tmp_path)
    timed_out = runner.run("sleep 20", timeout=1, cancel=token)
    assert timed_out.timed_out and not timed_out.interrupted
    done = runner.run("echo fine", timeout=30, cancel=token)
    assert done.ok and done.stdout.strip() == "fine" and not done.interrupted


@posix_only
def test_host_command_is_killed_on_ctrl_c(tmp_path, monkeypatch):
    killed = []
    real_kill = HostCommandRunner._kill_tree

    def spy(process):
        killed.append(process.pid)
        return real_kill(process)

    monkeypatch.setattr(HostCommandRunner, "_kill_tree", staticmethod(spy))

    def interrupted(process, timeout, cancel):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner_module, "_wait_for_process", interrupted)
    with pytest.raises(KeyboardInterrupt):
        HostCommandRunner(tmp_path).run("sleep 20", timeout=60)
    assert len(killed) == 1


@posix_only
def test_container_is_removed_when_the_token_trips(tmp_path, monkeypatch):
    """The engine process is stopped and the container force-removed."""
    engine = tmp_path / "fake-engine"
    engine.write_text("#!/bin/sh\necho container-started\nsleep 20\n")
    engine.chmod(0o755)
    runner = ContainerCommandRunner(str(engine), SandboxSettings(), tmp_path)
    removed = []
    monkeypatch.setattr(runner, "_force_remove", removed.append)
    token = CancelToken()
    threading.Timer(0.3, token.trip).start()
    started = time.monotonic()
    result = runner.run("anything", timeout=60, cancel=token)
    assert time.monotonic() - started < 10
    assert result.interrupted and not result.ok
    assert "container-started" in result.stdout
    assert len(removed) == 1 and removed[0].startswith("termcoder-")


def test_missing_container_engine_is_still_reported(tmp_path):
    runner = ContainerCommandRunner("no-such-engine-xyz", SandboxSettings(), tmp_path)
    result = runner.run("true", timeout=5, cancel=CancelToken())
    assert result.error and "not found" in result.error


@posix_only
def test_run_command_tool_reports_an_interrupted_command(tmp_path):
    token = CancelToken()
    tool = RunCommandTool(runner=HostCommandRunner(tmp_path))
    context = ToolContext(
        workspace=WorkspaceGuard(tmp_path), approver=AutoApprover(), cancel=token
    )
    threading.Timer(0.3, token.trip).start()
    result = tool.execute(RunCommandArgs(command="sleep 20"), context)
    assert not result.ok and result.display == "interrupted"
    assert "The user interrupted the command" in result.content


def test_run_command_tool_works_with_runners_that_take_no_token(tmp_path):
    class OldRunner:
        backend = "old"
        is_sandboxed = True

        def describe(self):
            return "old"

        def run(self, command, timeout):
            return runner_module.CommandResult(0, "ok", "", "old")

    tool = RunCommandTool(runner=OldRunner())
    context = ToolContext(workspace=WorkspaceGuard(tmp_path), approver=AutoApprover())
    assert tool.execute(RunCommandArgs(command="x"), context).ok


# MCP calls


def test_mcp_call_is_cancelled_when_the_token_trips():
    loop = _BackgroundLoop()
    state = {}

    async def slow():
        try:
            await asyncio.sleep(20)
        except asyncio.CancelledError:
            state["cancelled"] = True
            raise

    token = CancelToken()
    threading.Timer(0.2, token.trip).start()
    started = time.monotonic()
    try:
        with pytest.raises(TurnInterrupted):
            loop.run(slow(), timeout=30, cancel=token)
        assert time.monotonic() - started < 5
        assert _wait_until(lambda: state.get("cancelled"))

        async def quick():
            return "value"

        # The loop is still usable, with and without a token.
        assert loop.run(quick(), timeout=5, cancel=CancelToken()) == "value"
        assert loop.run(quick(), timeout=5) == "value"
        with pytest.raises(TimeoutError):
            loop.run(asyncio.sleep(20), timeout=0.2, cancel=CancelToken())
    finally:
        loop.stop()


# The agent loop


class BlockingLLM:
    """A model that streams some text and then hangs until told to stop."""

    model_name = "blocking"

    def __init__(self, first_text="", then=None):
        self._first_text = first_text
        self._then = list(then or [])
        self.streaming = threading.Event()
        self.stopped = threading.Event()
        self.calls = 0
        self.requests = []

    def complete(
        self, messages, tools=None, on_text=None, on_thinking=None, should_stop=None
    ):
        self.calls += 1
        self.requests.append(messages)
        if self.calls > 1:
            message = self._then.pop(0)
            if on_text and message.content:
                on_text(message.content)
            return CompletionResult(message=message, raw=None)
        if self._first_text and on_text:
            on_text(self._first_text)
        self.streaming.set()
        while not should_stop():
            time.sleep(0.01)
        self.stopped.set()
        # A chunk that arrives after the stop must not be shown.
        if on_text:
            on_text("LATE TEXT")
        raise TurnInterrupted()


def test_interrupting_a_streaming_reply_keeps_what_was_written(tmp_path):
    llm = BlockingLLM(first_text="Here is the first part")
    agent, session, ui = make_agent(tmp_path, llm)
    token = CancelToken()

    def press_esc():
        llm.streaming.wait(5)
        token.trip()

    threading.Thread(target=press_esc, daemon=True).start()
    started = time.monotonic()
    with pytest.raises(TurnInterrupted):
        agent.run_turn("write a long essay", cancel=token)
    assert time.monotonic() - started < 5

    messages = session.messages
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["content"].startswith("Here is the first part")
    assert messages[1]["content"].endswith(INTERRUPTED_MARK)
    # The abandoned call noticed the stop, and its late text was not shown.
    assert llm.stopped.wait(5)
    time.sleep(0.05)
    assert "LATE TEXT" not in "".join(ui.text)
    assert "LATE TEXT" not in messages[1]["content"]


def test_interrupting_before_any_text_records_only_the_mark(tmp_path):
    llm = BlockingLLM()
    agent, session, _ = make_agent(tmp_path, llm)
    token = CancelToken()
    threading.Thread(
        target=lambda: (llm.streaming.wait(5), token.trip()), daemon=True
    ).start()
    with pytest.raises(TurnInterrupted):
        agent.run_turn("hello", cancel=token)
    assert session.messages[1] == {"role": "assistant", "content": INTERRUPTED_MARK}


def test_the_session_continues_normally_after_an_interrupt(tmp_path):
    llm = BlockingLLM(first_text="partial", then=[reply("All good now.")])
    agent, session, _ = make_agent(tmp_path, llm)
    token = CancelToken()
    threading.Thread(
        target=lambda: (llm.streaming.wait(5), token.trip()), daemon=True
    ).start()
    with pytest.raises(TurnInterrupted):
        agent.run_turn("first request", cancel=token)

    agent.run_turn("do something else instead", cancel=CancelToken())
    roles = [m["role"] for m in llm.requests[-1]]
    # The model sees a well-formed, alternating conversation.
    assert roles == ["system", "user", "assistant", "user"]
    assert session.messages[-1]["content"] == "All good now."
    # The token of the finished turn was dropped from the shared tool context.
    assert agent._context.cancel is None


def test_a_tripped_token_stops_the_turn_before_the_model_is_called(tmp_path):
    llm = ScriptedLLM([reply("never shown")])
    agent, session, _ = make_agent(tmp_path, llm)
    token = CancelToken()
    token.trip()
    with pytest.raises(TurnInterrupted):
        agent.run_turn("hello", cancel=token)
    assert llm.requests == []
    assert [m["role"] for m in session.messages] == ["user"]


class _NoArgs(BaseModel):
    pass


class _TrippingTool(ReadOnlyTool):
    """A tool during which the user presses Esc."""

    name = "trip"
    description = "trips the token"
    args_model = _NoArgs
    parallel_safe = False

    def __init__(self, token):
        self._token = token
        self.runs = 0

    def _run(self, args, context):
        self.runs += 1
        self._token.trip()
        return ToolResult(content="first tool finished")


def test_interrupt_between_tool_calls_leaves_a_valid_conversation(tmp_path):
    token = CancelToken()
    tool = _TrippingTool(token)
    registry = ToolRegistry()
    registry.register(tool)
    llm = ScriptedLLM(
        [
            reply(calls=[tool_call("c1", "trip"), tool_call("c2", "trip")]),
            reply("Continuing."),
        ]
    )
    agent, session, _ = make_agent(tmp_path, llm, registry=registry)
    with pytest.raises(TurnInterrupted):
        agent.run_turn("do two things", cancel=token)

    # The second call never ran and has no stored result.
    assert tool.runs == 1
    stored = session.messages
    assert [m["role"] for m in stored] == ["user", "assistant", "tool"]
    assert stored[2]["content"] == "first tool finished"

    # The next request fills in the unanswered call, so the provider accepts it.
    agent.run_turn("carry on")
    sent = llm.requests[-1]
    assert conversation_is_valid(sent)
    filled = [m for m in sent if m.get("tool_call_id") == "c2"]
    assert len(filled) == 1 and "interrupted" in filled[0]["content"]


class _InterruptedTool(_TrippingTool):
    name = "slow"

    def _run(self, args, context):
        self.runs += 1
        assert context.cancel is self._token
        self._token.trip()
        raise TurnInterrupted()


def test_a_tool_that_is_interrupted_gets_a_result_saying_so(tmp_path):
    token = CancelToken()
    registry = ToolRegistry()
    registry.register(_InterruptedTool(token))
    llm = ScriptedLLM([reply(calls=[tool_call("c1", "slow")])])
    agent, session, ui = make_agent(tmp_path, llm, registry=registry)
    with pytest.raises(TurnInterrupted):
        agent.run_turn("go", cancel=token)
    result_message = session.messages[-1]
    assert result_message["role"] == "tool"
    assert "interrupted by the user" in result_message["content"]
    assert ui.finished[0][1].display == "interrupted"
    assert conversation_is_valid(session.messages)


def test_turns_without_a_token_work_with_models_that_take_no_stop_callback(tmp_path):
    class OldLLM:
        model_name = "old"

        def complete(self, messages, tools=None, on_text=None, on_thinking=None):
            return CompletionResult(message=reply("fine"), raw=None)

    agent, session, _ = make_agent(tmp_path, OldLLM())
    agent.run_turn("hello")
    assert session.messages[-1]["content"] == "fine"


def test_provider_errors_still_surface_through_the_abandonable_call(tmp_path):
    class FailingLLM:
        model_name = "failing"

        def complete(self, messages, **kwargs):
            raise ProviderError("model is down")

    agent, session, _ = make_agent(tmp_path, FailingLLM())
    with pytest.raises(ProviderError, match="model is down"):
        agent.run_turn("hello", cancel=CancelToken())
    assert [m["role"] for m in session.messages] == ["user"]


# Typed text


def _type(typed: TypedText, text: str):
    return [typed.feed(char, char) for char in text]


def test_typed_text_queues_lines_and_keeps_the_rest():
    typed = TypedText()
    _type(typed, "run the tests")
    assert typed.feed(Keys.ControlM, "\r") == "line"
    _type(typed, "then com")
    assert typed.last_line() == "run the tests"
    assert typed.take_lines() == ["run the tests"]
    assert typed.take_lines() == []
    assert typed.take_unfinished() == "then com"
    assert typed.take_unfinished() == ""


def test_typed_text_editing_keys():
    typed = TypedText()
    _type(typed, "abcd")
    typed.feed(Keys.ControlH, "\x7f")
    typed.feed(Keys.ControlH, "\x7f")
    _type(typed, "X")
    assert typed.take_unfinished() == "abX"
    # Erasing an empty line is harmless, and Ctrl-U drops the line.
    typed.feed(Keys.ControlH, "\x7f")
    _type(typed, "discard me")
    typed.feed(Keys.ControlU, "\x15")
    assert typed.take_unfinished() == ""
    # An empty line is not queued.
    _type(typed, "   ")
    assert typed.feed(Keys.ControlM, "\r") is None
    assert typed.take_lines() == []


def test_typed_text_ignores_controls_and_accepts_pastes():
    typed = TypedText()
    assert typed.feed(Keys.Up, "\x1b[A") is None
    assert typed.feed(Keys.F5, "\x1b[15~") is None
    assert typed.feed(Keys.ControlA, "\x01") is None
    typed.feed(Keys.BracketedPaste, "two\nlines  here")
    assert typed.take_unfinished() == "two lines here"


def test_stop_keys_are_reported_and_do_not_touch_the_text():
    typed = TypedText()
    _type(typed, "abc")
    assert typed.feed(Keys.Escape, "\x1b") == "interrupt"
    assert typed.feed(Keys.ControlC, "\x03") == "interrupt"
    assert typed.take_unfinished() == "abc"


# The key watcher, against a test keyboard


def test_watcher_reports_esc_but_not_arrow_keys():
    with create_pipe_input() as keyboard:
        stops = []
        keys = TurnKeys(lambda: stops.append(1), input_factory=lambda: keyboard)
        assert keys.start()
        try:
            # An arrow key starts with the same byte as Esc.
            keyboard.send_text("\x1b[A")
            time.sleep(0.3)
            assert stops == []
            keyboard.send_text("\x1b")
            assert _wait_until(lambda: stops == [1])
            keyboard.send_text("\x03")
            assert _wait_until(lambda: stops == [1, 1])
        finally:
            keys.stop()
        assert not keys.running


def test_watcher_queues_lines_and_returns_unfinished_text():
    with create_pipe_input() as keyboard:
        lines = []
        keys = TurnKeys(lambda: None, lines.append, input_factory=lambda: keyboard)
        assert keys.start()
        keyboard.send_text("first message\rsecond message\rdraf")
        assert _wait_until(lambda: len(lines) == 2)
        _wait_until(lambda: False, timeout=0.1)
        keys.stop()
        assert lines == ["first message", "second message"]
        assert keys.typed.take_lines() == ["first message", "second message"]
        assert keys.typed.take_unfinished() == "draf"


def test_watcher_releases_the_keyboard_while_suspended():
    with create_pipe_input() as keyboard:
        stops = []
        keys = TurnKeys(lambda: stops.append(1), input_factory=lambda: keyboard)
        assert keys.start()
        with keys.suspended():
            assert not keys.running
            # Esc pressed at a prompt belongs to the prompt, not the watcher.
            keyboard.send_text("\x1b")
            time.sleep(0.2)
            assert stops == []
            assert keyboard.read_keys() or keyboard.flush_keys()
        assert keys.running
        keyboard.send_text("\x1b")
        assert _wait_until(lambda: stops == [1])
        keys.stop()


def test_watcher_stays_stopped_if_stopped_while_suspended():
    with create_pipe_input() as keyboard:
        keys = TurnKeys(lambda: None, input_factory=lambda: keyboard)
        assert keys.start()
        with keys.suspended():
            keys.stop()
        assert not keys.running
        # Stopping twice, and suspending a stopped watcher, are harmless.
        keys.stop()
        with keys.suspended():
            pass
        assert not keys.running


def test_watcher_survives_a_failing_callback():
    with create_pipe_input() as keyboard:
        calls = []

        def broken():
            calls.append(1)
            raise RuntimeError("callback failed")

        keys = TurnKeys(broken, input_factory=lambda: keyboard)
        assert keys.start()
        keyboard.send_text("\x1b")
        assert _wait_until(lambda: len(calls) == 1)
        keyboard.send_text("\x03")
        assert _wait_until(lambda: len(calls) == 2)
        keys.stop()


def test_watcher_reports_an_unusable_keyboard():
    def no_keyboard():
        raise OSError("not a terminal")

    keys = TurnKeys(lambda: None, input_factory=no_keyboard)
    assert keys.start() is False
    keys.stop()
    assert not keys.running


# The approval prompt


def test_approval_prompt_takes_the_keyboard_from_the_watcher():
    events = []

    class Guard:
        def __enter__(self):
            events.append("freed")

        def __exit__(self, *exc):
            events.append("returned")

    with create_pipe_input() as keyboard:
        keyboard.send_text("y\r")
        renderer = Renderer(Console(file=io.StringIO(), force_terminal=False))
        approver = ConsoleApprover(
            renderer,
            prompt_session=PromptSession(input=keyboard, output=DummyOutput()),
            keyboard_free=Guard,
        )
        outcome = approver.request(
            ApprovalRequest(tool_name="write_file", summary="Write a file")
        )
    assert outcome.approved
    assert events == ["freed", "returned"]


# The remote stop button


def test_remote_stop_message_reaches_the_running_turn():
    bus = EventBus()
    handle = make_client_message_handler(bus, lambda enabled: None)
    # With no turn running there is nobody to stop, and that is fine.
    handle({"type": "interrupt"})
    token = CancelToken()
    remove = bus.add_interrupt_listener(token.trip)
    handle({"type": "interrupt"})
    assert token.tripped
    remove()
    later = CancelToken()
    handle({"type": "interrupt"})
    assert not later.tripped


# The REPL


def _repl(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_module.shutil, "which", lambda name: None)
    monkeypatch.setenv("TERMCODER_STATE_DIR", str(tmp_path / "state"))
    config = load_config(tmp_path)
    config = replace(
        config,
        allow_run_command=False,
        repomap=replace(config.repomap, enabled=False),
    )
    pipe_context = create_pipe_input()
    pipe = pipe_context.__enter__()
    monkeypatch.setattr(
        "termcoder.ui.repl.PromptSession",
        lambda **kwargs: PromptSession(input=pipe, output=DummyOutput(), **kwargs),
    )
    repl = Repl(config)
    sink = io.StringIO()
    repl._renderer._console = Console(file=sink, force_terminal=False, width=120)
    return repl, sink, pipe, pipe_context


class _FakeAgent:
    def __init__(self, behaviour):
        self._behaviour = behaviour
        self.tokens = []

    def run_turn(self, line, cancel=None):
        self.tokens.append(cancel)
        self._behaviour(cancel)


class _FakeKeys:
    """Stands in for the watcher: the user 'typed' these things."""

    def __init__(self, lines, unfinished):
        self.typed = TypedText(unfinished)
        self.typed._lines = list(lines)
        self.stopped = False

    def stop(self):
        self.stopped = True


def test_repl_reports_an_interrupted_turn_and_stays_usable(tmp_path, monkeypatch):
    repl, sink, _, pipe_context = _repl(tmp_path, monkeypatch)
    try:
        def interrupted(cancel):
            raise TurnInterrupted()

        repl._agent = _FakeAgent(interrupted)
        repl._run_turn("do something long")
        assert "Interrupted." in sink.getvalue()
        assert repl._busy is False
        # The turn's token was tripped, so background work for it stops too.
        assert repl._agent.tokens[0].tripped
        # The remote stop listener was removed with the turn.
        repl._bus.request_interrupt()
        assert repl._bus._interrupt_listeners == []
    finally:
        pipe_context.__exit__(None, None, None)


def test_repl_treats_ctrl_c_like_an_interrupt(tmp_path, monkeypatch):
    repl, sink, _, pipe_context = _repl(tmp_path, monkeypatch)
    try:
        def ctrl_c(cancel):
            raise KeyboardInterrupt

        repl._agent = _FakeAgent(ctrl_c)
        repl._run_turn("do something long")
        assert "Interrupted." in sink.getvalue()
        assert repl._agent.tokens[0].tripped
    finally:
        pipe_context.__exit__(None, None, None)


def test_remote_stop_trips_the_token_of_the_running_turn(tmp_path, monkeypatch):
    repl, _, _, pipe_context = _repl(tmp_path, monkeypatch)
    try:
        seen = {}

        def turn(cancel):
            repl._bus.request_interrupt()
            seen["tripped"] = cancel.tripped

        repl._agent = _FakeAgent(turn)
        repl._run_turn("go")
        assert seen["tripped"] is True
    finally:
        pipe_context.__exit__(None, None, None)


def test_lines_typed_during_a_finished_turn_are_sent_next(tmp_path, monkeypatch):
    repl, sink, _, pipe_context = _repl(tmp_path, monkeypatch)
    try:
        keys = _FakeKeys(["run the tests", "then commit"], "and pu")
        repl._turn_keys = keys
        repl._finish_turn_keys(keys, completed=True)
        assert keys.stopped and repl._turn_keys is None
        assert repl._next_input() == ("terminal", "run the tests")
        assert repl._next_input() == ("terminal", "then commit")
        # They were typed unseen, so they are shown as they are sent.
        assert "run the tests" in sink.getvalue()
        # The unfinished text waits in the next prompt.
        assert repl._prefill == "and pu"
    finally:
        pipe_context.__exit__(None, None, None)


def test_nothing_is_sent_on_its_own_after_an_interrupted_turn(tmp_path, monkeypatch):
    repl, _, _, pipe_context = _repl(tmp_path, monkeypatch)
    try:
        keys = _FakeKeys(["run the tests", "then commit"], "and pu")
        repl._finish_turn_keys(keys, completed=False)
        assert not repl._queued_inputs
        assert repl._prefill == "run the tests then commit and pu"
    finally:
        pipe_context.__exit__(None, None, None)


def test_lines_still_waiting_are_not_sent_after_an_interrupt(tmp_path, monkeypatch):
    repl, _, _, pipe_context = _repl(tmp_path, monkeypatch)
    try:
        # Two lines were queued; the turn started by the first is interrupted.
        repl._queued_inputs.extend(["second message"])
        keys = _FakeKeys(["third message"], "")
        repl._finish_turn_keys(keys, completed=False)
        assert not repl._queued_inputs
        assert repl._prefill == "second message third message"
    finally:
        pipe_context.__exit__(None, None, None)


def test_unfinished_text_is_carried_through_a_turn_started_by_a_queued_line(
    tmp_path, monkeypatch
):
    repl, _, _, pipe_context = _repl(tmp_path, monkeypatch)
    try:
        # Turn 1 ends with one queued line and some unfinished text.
        repl._finish_turn_keys(_FakeKeys(["queued"], "half typ"), completed=True)
        assert repl._prefill == "half typ"
        assert repl._next_input() == ("terminal", "queued")
        # The queued line starts turn 2 before any prompt is shown. With no
        # watcher (as under test) the text simply stays for the prompt.
        assert repl._start_turn_keys(CancelToken()) is None
        repl._finish_turn_keys(None, completed=False)
        assert repl._prefill == "half typ"
        repl._finish_turn_keys(None, completed=True)
        assert repl._prefill == "half typ"
    finally:
        pipe_context.__exit__(None, None, None)


def test_the_watcher_continues_text_typed_before_the_turn():
    with create_pipe_input() as keyboard:
        keys = TurnKeys(
            lambda: None, input_factory=lambda: keyboard, initial_text="half typ"
        )
        assert keys.start()
        keyboard.send_text("ed")
        time.sleep(0.3)
        keys.stop()
        assert keys.typed.take_unfinished() == "half typed"


def test_carried_over_text_appears_in_the_next_prompt(tmp_path, monkeypatch):
    repl, _, pipe, pipe_context = _repl(tmp_path, monkeypatch)
    try:
        repl._prefill = "half a thou"
        pipe.send_text("ght\r")
        assert repl._next_input() == ("terminal", "half a thought")
        assert repl._prefill == ""
    finally:
        pipe_context.__exit__(None, None, None)


def test_no_watcher_without_a_terminal_or_when_switched_off(tmp_path, monkeypatch):
    repl, _, _, pipe_context = _repl(tmp_path, monkeypatch)
    try:
        # Under pytest stdin is not a terminal.
        assert repl._start_turn_keys(CancelToken()) is None
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
        repl._config = replace(repl._config, interrupt_keys=False)
        assert repl._start_turn_keys(CancelToken()) is None
        # With no watcher, prompts need nothing special.
        with repl._keyboard_free():
            pass
        repl._finish_turn_keys(None, completed=True)
    finally:
        pipe_context.__exit__(None, None, None)
