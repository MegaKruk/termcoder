"""Tests for running read-only tool calls of one model step at the same time."""

from __future__ import annotations

import threading
import time

import pytest
from pydantic import BaseModel

from agent_helpers import (
    ScriptedLLM,
    conversation_is_valid,
    make_agent,
    reply,
    tool_call,
)
from termcoder.approval.auto import AutoApprover
from termcoder.cancel import CancelToken
from termcoder.errors import ToolError, TurnInterrupted
from termcoder.tools.base import MutatingTool, ReadOnlyTool, ToolPreview, ToolRegistry, ToolResult


class _Args(BaseModel):
    label: str = ""
    seconds: float = 0.0
    fail: str = ""


class _Probe:
    """Records how many calls ran at once and in which order they started."""

    def __init__(self):
        self.lock = threading.Lock()
        self.running = 0
        self.most_at_once = 0
        self.order: list[str] = []

    def enter(self, label):
        with self.lock:
            self.running += 1
            self.most_at_once = max(self.most_at_once, self.running)
            self.order.append(label)

    def leave(self):
        with self.lock:
            self.running -= 1


class _ReadTool(ReadOnlyTool):
    name = "probe_read"
    description = "a read-only test tool"
    args_model = _Args

    def __init__(self, probe, release=None):
        self._probe = probe
        self._release = release

    def _run(self, args, context):
        self._probe.enter(args.label)
        try:
            if self._release is not None:
                self._release.wait(10)
            time.sleep(args.seconds)
            if args.fail == "tool":
                raise ToolError(f"{args.label} failed")
            if args.fail == "crash":
                raise RuntimeError(f"{args.label} crashed")
            return ToolResult(content=f"result of {args.label}")
        finally:
            self._probe.leave()


class _WriteTool(MutatingTool):
    name = "probe_write"
    description = "a state-changing test tool"
    args_model = _Args

    def __init__(self, probe):
        self._probe = probe

    def _preview(self, args, context):
        return ToolPreview(summary=f"write {args.label}")

    def _apply(self, args, context, preview):
        self._probe.enter(args.label)
        time.sleep(0.05)
        self._probe.leave()
        return ToolResult(content=f"wrote {args.label}")


def _read(call_id, label, seconds=0.0, fail=""):
    return tool_call(
        call_id,
        "probe_read",
        _Args(label=label, seconds=seconds, fail=fail).model_dump_json(),
    )


def _write(call_id, label):
    return tool_call(call_id, "probe_write", _Args(label=label).model_dump_json())


def _agent(tmp_path, calls, probe=None, release=None, **options):
    probe = probe or _Probe()
    registry = ToolRegistry()
    registry.register(_ReadTool(probe, release))
    registry.register(_WriteTool(probe))
    llm = ScriptedLLM([reply(calls=calls), reply("done")])
    options.setdefault("max_parallel_tools", 4)
    agent, session, ui = make_agent(tmp_path, llm, registry=registry, **options)
    return agent, session, ui, probe, llm


def _tool_results(session):
    return [m["content"] for m in session.messages if m["role"] == "tool"]


def test_read_only_calls_run_at_the_same_time(tmp_path):
    calls = [_read(f"c{i}", f"r{i}", seconds=0.3) for i in range(4)]
    agent, session, _, probe, _ = _agent(tmp_path, calls)
    started = time.monotonic()
    agent.run_turn("read four things")
    elapsed = time.monotonic() - started
    assert probe.most_at_once == 4
    # Four 0.3 s calls took about as long as one.
    assert elapsed < 0.9
    assert conversation_is_valid(session.messages)


def test_results_are_recorded_in_the_order_the_model_asked(tmp_path):
    # The first call is the slowest, so it finishes last.
    calls = [
        _read("c0", "slow", seconds=0.3),
        _read("c1", "medium", seconds=0.15),
        _read("c2", "fast"),
    ]
    agent, session, ui, _, _ = _agent(tmp_path, calls)
    agent.run_turn("go")
    assert _tool_results(session) == [
        "result of slow", "result of medium", "result of fast",
    ]
    ids = [m["tool_call_id"] for m in session.messages if m["role"] == "tool"]
    assert ids == ["c0", "c1", "c2"]
    assert [result.content for _, result in ui.finished] == _tool_results(session)
    # All calls were announced before any result was shown.
    assert ui.started == ["probe_read"] * 3


def test_one_failing_call_does_not_affect_the_others(tmp_path):
    calls = [
        _read("c0", "a"),
        _read("c1", "b", fail="tool"),
        _read("c2", "c", fail="crash"),
        _read("c3", "d"),
    ]
    agent, session, ui, _, llm = _agent(tmp_path, calls)
    agent.run_turn("go")
    results = _tool_results(session)
    assert results[0] == "result of a" and results[3] == "result of d"
    assert results[1] == "Tool error: b failed"
    assert results[2] == "Tool error: RuntimeError: c crashed"
    assert [result.ok for _, result in ui.finished] == [True, False, False, True]
    # The turn went on: the model was called again with all four results.
    assert session.messages[-1]["content"] == "done"
    assert conversation_is_valid(llm.requests[-1])


def test_invalid_arguments_and_unknown_tools_are_ordinary_results(tmp_path):
    calls = [
        _read("c0", "a"),
        tool_call("c1", "probe_read", "{not json"),
        tool_call("c2", "no_such_tool", "{}"),
        _read("c3", "d"),
    ]
    agent, session, _, probe, _ = _agent(tmp_path, calls)
    agent.run_turn("go")
    results = _tool_results(session)
    assert len(results) == 4
    assert results[0] == "result of a" and results[3] == "result of d"
    assert results[1].startswith("Tool error:")
    assert results[2].startswith("Tool error:")
    assert conversation_is_valid(session.messages)


def test_state_changing_calls_are_never_run_together(tmp_path):
    calls = [
        _read("c0", "r1", seconds=0.1),
        _read("c1", "r2", seconds=0.1),
        _write("c2", "w1"),
        _write("c3", "w2"),
        _read("c4", "r3", seconds=0.1),
        _read("c5", "r4", seconds=0.1),
    ]

    class Watching(_Probe):
        """Notes what else was running whenever a write started."""

        def __init__(self):
            super().__init__()
            self.alongside_writes = []

        def enter(self, label):
            super().enter(label)
            if label.startswith("w"):
                self.alongside_writes.append(self.running)

    probe = Watching()
    agent, session, _, _, _ = _agent(tmp_path, calls, probe=probe)
    agent.run_turn("go")
    # Each write ran alone, after the reads before it and before those after.
    assert probe.alongside_writes == [1, 1]
    assert set(probe.order[:2]) == {"r1", "r2"}
    assert probe.order[2:4] == ["w1", "w2"]
    assert set(probe.order[4:]) == {"r3", "r4"}
    assert probe.most_at_once == 2
    assert _tool_results(session) == [
        "result of r1", "result of r2", "wrote w1", "wrote w2",
        "result of r3", "result of r4",
    ]


def test_the_limit_on_simultaneous_calls_is_respected(tmp_path):
    calls = [_read(f"c{i}", f"r{i}", seconds=0.1) for i in range(6)]
    agent, session, _, probe, _ = _agent(tmp_path, calls, max_parallel_tools=2)
    agent.run_turn("go")
    assert probe.most_at_once == 2
    assert len(_tool_results(session)) == 6


def test_a_limit_of_one_runs_calls_one_after_another(tmp_path):
    calls = [_read(f"c{i}", f"r{i}", seconds=0.05) for i in range(3)]
    agent, session, _, probe, _ = _agent(tmp_path, calls, max_parallel_tools=1)
    agent.run_turn("go")
    assert probe.most_at_once == 1
    assert probe.order == ["r0", "r1", "r2"]


def test_a_single_read_only_call_takes_the_ordinary_path(tmp_path):
    agent, session, _, probe, _ = _agent(tmp_path, [_read("c0", "only")])
    agent.run_turn("go")
    assert _tool_results(session) == ["result of only"]
    assert not [t for t in threading.enumerate() if t.name.startswith("termcoder-tool")]


def test_interrupt_during_parallel_calls_answers_every_call(tmp_path):
    release = threading.Event()
    calls = [_read(f"c{i}", f"r{i}") for i in range(3)]
    agent, session, ui, probe, llm = _agent(tmp_path, calls, release=release)
    token = CancelToken()

    def press_esc():
        while probe.running < 3:
            time.sleep(0.01)
        token.trip()

    threading.Thread(target=press_esc, daemon=True).start()
    started = time.monotonic()
    try:
        with pytest.raises(TurnInterrupted):
            agent.run_turn("go", cancel=token)
        # The turn ended at once, without waiting for the blocked calls.
        assert time.monotonic() - started < 3
        results = _tool_results(session)
        assert len(results) == 3
        assert all("interrupted by the user" in text for text in results)
        assert [result.display for _, result in ui.finished] == ["interrupted"] * 3
        assert conversation_is_valid(session.messages)
        # The model was not called again in the interrupted turn.
        assert len(llm.requests) == 1
    finally:
        release.set()


def test_finished_results_are_kept_when_others_are_interrupted(tmp_path):
    release = threading.Event()
    probe = _Probe()
    registry = ToolRegistry()
    registry.register(_ReadTool(probe, release))

    class Quick(ReadOnlyTool):
        name = "quick"
        description = "returns at once"
        args_model = _Args

        def _run(self, args, context):
            return ToolResult(content="quick result")

    registry.register(Quick())
    calls = [tool_call("c0", "quick"), _read("c1", "blocked")]
    llm = ScriptedLLM([reply(calls=calls)])
    agent, session, _ = make_agent(
        tmp_path, llm, registry=registry, max_parallel_tools=4
    )
    token = CancelToken()

    def press_esc():
        while probe.running < 1:
            time.sleep(0.01)
        time.sleep(0.2)
        token.trip()

    threading.Thread(target=press_esc, daemon=True).start()
    try:
        with pytest.raises(TurnInterrupted):
            agent.run_turn("go", cancel=token)
        results = _tool_results(session)
        assert results[0] == "quick result"
        assert "interrupted by the user" in results[1]
    finally:
        release.set()


def test_real_file_tools_read_several_files_at_once(tmp_path):
    for index in range(5):
        (tmp_path / f"file{index}.txt").write_text(f"contents {index}\n")
    calls = [
        tool_call(f"c{i}", "read_file", '{"path": "file%d.txt"}' % i) for i in range(5)
    ]
    calls.append(tool_call("c5", "read_file", '{"path": "missing.txt"}'))
    llm = ScriptedLLM([reply(calls=calls), reply("done")])
    agent, session, _ = make_agent(
        tmp_path, llm, approver=AutoApprover(), max_parallel_tools=4
    )
    agent.run_turn("read them")
    results = _tool_results(session)
    for index in range(5):
        assert f"contents {index}" in results[index]
    assert "File not found" in results[5]
