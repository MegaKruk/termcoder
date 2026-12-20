"""Shared stand-ins for tests that drive the agent loop offline."""

from __future__ import annotations

import threading
from types import SimpleNamespace

from termcoder.agent.loop import Agent
from termcoder.approval.auto import AutoApprover
from termcoder.config import AppConfig, default_models
from termcoder.providers.llm_client import CompletionResult
from termcoder.sessions.store import SessionStore
from termcoder.tools import build_default_registry
from termcoder.tools.base import ToolContext
from termcoder.workspace.paths import WorkspaceGuard


class RecordingUI:
    """An AgentUI that records what the loop asked it to show."""

    def __init__(self):
        self.text: list[str] = []
        self.warnings: list[str] = []
        self.started: list[str] = []
        self.finished: list[tuple[str, object]] = []
        self.cleared: list[object] = []
        self.compactions: list[object] = []
        self._lock = threading.Lock()

    def begin_assistant(self):
        pass

    def stream_assistant(self, text):
        with self._lock:
            self.text.append(text)

    def stream_thinking(self, text):
        pass

    def end_assistant(self):
        pass

    def tool_started(self, name, raw_args):
        self.started.append(name)

    def tool_finished(self, name, result):
        self.finished.append((name, result))

    def warning(self, text):
        self.warnings.append(text)

    def compacted(self, result):
        self.compactions.append(result)

    def context_cleared(self, result):
        self.cleared.append(result)


def reply(content: str = "", calls=None):
    """An assistant message as the provider layer delivers it."""
    return SimpleNamespace(content=content, tool_calls=calls or None)


def tool_call(call_id: str, name: str, arguments: str = "{}"):
    return SimpleNamespace(
        id=call_id, function=SimpleNamespace(name=name, arguments=arguments)
    )


class ScriptedLLM:
    """Returns prepared replies in order and records the requests it saw."""

    model_name = "scripted"

    def __init__(self, replies):
        self._replies = list(replies)
        self.requests: list[list[dict]] = []

    def complete(
        self, messages, tools=None, on_text=None, on_thinking=None, should_stop=None
    ):
        self.requests.append(messages)
        message = self._replies.pop(0)
        if on_text and message.content:
            on_text(message.content)
        return CompletionResult(message=message, raw=None)


def make_config(tmp_path) -> AppConfig:
    return AppConfig(
        workspace=tmp_path,
        config_dir=tmp_path / ".termcoder",
        active_model="ollama",
        models=default_models(),
        allow_run_command=False,
    )


def make_agent(tmp_path, llm, registry=None, approver=None, ui=None, **options):
    """Build an agent over a real session and the default file tools."""
    config = make_config(tmp_path)
    registry = registry if registry is not None else build_default_registry(config)
    context = ToolContext(
        workspace=WorkspaceGuard(tmp_path), approver=approver or AutoApprover()
    )
    session = SessionStore(config.sessions_dir).create(model="scripted")
    ui = ui or RecordingUI()
    agent = Agent(
        llm=llm,
        tools=registry,
        context=context,
        session=session,
        ui=ui,
        system_prompt="SYSTEM",
        **options,
    )
    return agent, session, ui


def conversation_is_valid(messages: list[dict]) -> bool:
    """Whether every tool call is answered right after the message asking for it."""
    index = 0
    while index < len(messages):
        message = messages[index]
        index += 1
        calls = message.get("tool_calls") or []
        expected = {call["id"] for call in calls}
        answered = set()
        while index < len(messages) and messages[index].get("role") == "tool":
            answered.add(messages[index]["tool_call_id"])
            index += 1
        if expected != answered:
            return False
    return True
