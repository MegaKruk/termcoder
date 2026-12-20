"""The agent loop.

This is the deterministic core: assemble the message list, call the model,
render any streamed text, then either finish (no tool calls) or run each
requested tool and feed the results back. Every tool call produces a tool
result message, including on error, so the conversation stays valid for the
next model turn.

Two Phase 2 concerns are woven in here without changing that shape:

* Before each model call the context manager may compact older turns so the
  conversation stays within the model's context window. The summary it produces
  is folded into the system message; the transcript on disk is untouched.
* At the start of every turn a snapshot group is opened so the file tools can
  record prior file states, which powers undo.

The loop talks to the terminal through a small :class:`AgentUI` protocol rather
than importing the UI package directly. This keeps the dependency one-way (the
UI imports the agent, not the reverse) and makes the loop easy to test.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..context.compaction import CompactionResult, ContextManager
from ..errors import MalformedModelOutputError, ToolError, WorkspaceViolationError
from ..llm.messages import (
    assistant_message_to_dict,
    close_open_tool_calls,
    system_message,
    tool_message,
    user_message,
    without_stale_reasoning,
)
from ..providers.llm_client import CompletionResult, LLMClient
from ..sessions.store import Session
from ..text import trim_output
from ..tools.base import ToolContext, ToolRegistry, ToolResult

_TURN_LABEL_LIMIT = 50

# Small local models occasionally emit malformed tool-call JSON, which makes
# the provider layer raise MalformedModelOutputError. The failure is usually
# nondeterministic, so the same request is retried a bounded number of times.
_MALFORMED_RETRIES = 2


def _turn_label(text: str) -> str:
    flattened = " ".join(text.split())
    if len(flattened) <= _TURN_LABEL_LIMIT:
        return flattened or "change"
    return flattened[: _TURN_LABEL_LIMIT - 3] + "..."


@runtime_checkable
class AgentUI(Protocol):
    """The terminal behaviors the agent loop relies on."""

    def begin_assistant(self) -> None: ...
    def stream_assistant(self, text: str) -> None: ...
    def stream_thinking(self, text: str) -> None: ...
    def end_assistant(self) -> None: ...
    def tool_started(self, name: str, raw_args: str) -> None: ...
    def tool_finished(self, name: str, result: ToolResult) -> None: ...
    def warning(self, text: str) -> None: ...
    def compacted(self, result: CompactionResult) -> None: ...


class Agent:
    """Drives one conversation: user message in, assistant actions out."""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        context: ToolContext,
        session: Session,
        ui: AgentUI,
        system_prompt: str,
        max_iterations: int = 25,
        context_manager: ContextManager | None = None,
        max_tool_result_chars: int | None = None,
    ):
        self._llm = llm
        self._tools = tools
        self._context = context
        self._session = session
        self._ui = ui
        self._system_prompt = system_prompt
        self._max_iterations = max_iterations
        self._context_manager = context_manager
        self._max_tool_result_chars = max_tool_result_chars

    def run_turn(self, user_text: str) -> None:
        """Handle one user message, running tools until the model is done."""
        self._session.maybe_set_title(user_text)
        self._context.snapshots.start_turn(_turn_label(user_text))
        self._session.append(user_message(user_text))
        self._loop()

    def _loop(self) -> None:
        for _ in range(self._max_iterations):
            self._maybe_compact()
            messages = self._build_messages()
            result = self._complete_with_retry(messages)

            stored = assistant_message_to_dict(
                result.message,
                reasoning_fields=getattr(self._llm, "replayed_reasoning_fields", ()),
            )
            self._session.append(stored)

            tool_calls = stored.get("tool_calls")
            if not tool_calls:
                return
            for call in tool_calls:
                self._handle_tool_call(call)
        self._ui.warning(
            "Reached the maximum number of tool steps for this turn. "
            "Send another message to continue."
        )

    def _complete_with_retry(self, messages: list[dict]) -> CompletionResult:
        """Call the model, retrying a bounded number of malformed responses.

        Each attempt streams normally; a failed attempt may therefore have
        already shown partial text, which the warning explains. Any other
        provider failure propagates immediately.
        """
        for attempt in range(1 + _MALFORMED_RETRIES):
            self._ui.begin_assistant()
            try:
                result = self._llm.complete(
                    messages,
                    tools=self._tools.schemas(),
                    on_text=self._ui.stream_assistant,
                    on_thinking=self._ui.stream_thinking,
                )
            except MalformedModelOutputError:
                self._ui.end_assistant()
                if attempt == _MALFORMED_RETRIES:
                    raise
                self._ui.warning(
                    "The model returned malformed output; retrying "
                    f"({attempt + 1} of {_MALFORMED_RETRIES})."
                )
                continue
            self._ui.end_assistant()
            return result
        raise AssertionError("unreachable")

    def _maybe_compact(self) -> None:
        if self._context_manager is None:
            return
        result = self._context_manager.maybe_compact(self._session)
        if result is not None:
            self._ui.compacted(result)
            return
        problem = self._context_manager.take_compaction_error()
        if problem:
            self._ui.warning(
                "The conversation is near the model's context limit, but "
                f"summarizing it failed: {problem} Continuing without "
                "compaction; try /compact, or /new to start fresh."
            )

    def _build_messages(self) -> list[dict]:
        system_content = self._system_prompt
        if self._context_manager is not None:
            summary = self._context_manager.summary_text(self._session)
            tail = self._context_manager.tail_messages(self._session)
        else:
            summary = None
            tail = self._session.messages
        if summary:
            system_content = (
                f"{system_content}\n\nSummary of earlier conversation:\n{summary}"
            )
        tail = without_stale_reasoning(close_open_tool_calls(tail))
        return [system_message(system_content), *tail]

    def _handle_tool_call(self, call: dict) -> None:
        name = call["function"]["name"]
        raw_args = call["function"]["arguments"]
        self._ui.tool_started(name, raw_args)
        result = self._run_tool(name, raw_args)
        self._ui.tool_finished(name, result)
        self._session.append(tool_message(call["id"], self._fit_result(result.content)))

    def _fit_result(self, content: str) -> str:
        """Cut an oversized tool result down to what the context can afford.

        A single huge result (a large file, verbose build output) can otherwise
        fill a small model's whole context window in one step. The start and
        the end are kept and the model is told how to get the rest.
        """
        limit = self._max_tool_result_chars
        if not limit or len(content) <= limit:
            return content
        head = limit // 2
        trimmed = trim_output(content, head, limit - head)
        return (
            f"{trimmed}\n\n(This result was {len(content):,} characters and was "
            "shortened to fit the context window. Ask for a narrower slice, for "
            "example a line range or a more specific search, to see the rest.)"
        )

    def _run_tool(self, name: str, raw_args: str) -> ToolResult:
        try:
            tool = self._tools.get(name)
            args = tool.parse_args(raw_args)
            return tool.execute(args, self._context)
        except WorkspaceViolationError as exc:
            return ToolResult(content=f"Blocked for safety: {exc}", ok=False)
        except ToolError as exc:
            return ToolResult(content=f"Tool error: {exc}", ok=False)
        except Exception as exc:
            # Any other failure inside a tool (an unreadable file, a broken MCP
            # server) is reported to the model as the tool's result. Letting it
            # escape would abort the turn and leave the tool call unanswered.
            return ToolResult(
                content=f"Tool error: {type(exc).__name__}: {exc}", ok=False
            )
