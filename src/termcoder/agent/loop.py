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

Three further concerns follow the same rule of not changing that shape:

* Interruption. A turn may carry a cancel token. The model call runs where it
  can be abandoned the moment the token trips, long-running tools watch the
  token themselves, and the loop checks it between steps. An interrupted turn
  ends with TurnInterrupted and leaves the conversation valid.
* Parallel reads. Consecutive calls to tools that change nothing and need no
  approval run at the same time; their results are recorded in the order the
  model asked for them.
* Long output. When a result has to be shortened to fit the context, the
  complete text of a command or external tool is saved to a file the model can
  read back, and the result says where.

The loop talks to the terminal through a small :class:`AgentUI` protocol rather
than importing the UI package directly. This keeps the dependency one-way (the
UI imports the agent, not the reverse) and makes the loop easy to test.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Protocol, runtime_checkable

from ..cancel import CancelToken, run_abandonable
from ..context.compaction import CompactionResult, ContextManager
from ..errors import (
    MalformedModelOutputError,
    ToolError,
    TurnInterrupted,
    WorkspaceViolationError,
)
from ..llm.messages import (
    assistant_message_to_dict,
    close_open_tool_calls,
    system_message,
    tool_message,
    user_message,
    without_stale_reasoning,
)
from ..providers.llm_client import CompletionResult, LLMClient
from ..sessions.outputs import OutputStore
from ..sessions.store import Session
from ..text import shorten, trim_output
from ..tools.base import Tool, ToolContext, ToolRegistry, ToolResult
from ..tools.todos import TODO_TOOL_NAME, TodoList

_TURN_LABEL_LIMIT = 50

# Small local models occasionally emit malformed tool-call JSON, which makes
# the provider layer raise MalformedModelOutputError. The failure is usually
# nondeterministic, so the same request is retried a bounded number of times.
_MALFORMED_RETRIES = 2

# Recorded after whatever the model had written when the user stopped it, so
# the model can tell later that the response is incomplete.
INTERRUPTED_MARK = "[The user interrupted this response before it was finished.]"

_INTERRUPTED_TOOL_RESULT = (
    "This tool call was interrupted by the user before it finished. Do not "
    "assume it ran."
)

_PARALLEL_POLL_S = 0.1
_ABOUT_LIMIT = 100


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
        max_parallel_tools: int = 1,
        outputs: OutputStore | None = None,
        todos: TodoList | None = None,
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
        self._max_parallel_tools = max(1, max_parallel_tools)
        self._outputs = outputs
        self._todos = todos
        self._cancel: CancelToken | None = None

    def run_turn(self, user_text: str, cancel: CancelToken | None = None) -> None:
        """Handle one user message, running tools until the model is done.

        When ``cancel`` trips, the turn stops at the next safe point and
        TurnInterrupted is raised. Everything completed up to then is kept.
        """
        self._session.maybe_set_title(user_text)
        self._context.snapshots.start_turn(_turn_label(user_text))
        self._session.append(user_message(user_text))
        self._cancel = cancel
        self._context.cancel = cancel
        try:
            self._loop()
        finally:
            self._cancel = None
            self._context.cancel = None

    def _loop(self) -> None:
        for _ in range(self._max_iterations):
            self._stop_if_interrupted()
            self._manage_context()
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
            self._run_tool_calls(tool_calls)
        self._ui.warning(
            "Reached the maximum number of tool steps for this turn. "
            "Send another message to continue."
        )

    # Interruption

    def _interrupted(self) -> bool:
        return self._cancel is not None and self._cancel.tripped

    def _stop_if_interrupted(self) -> None:
        if self._interrupted():
            raise TurnInterrupted()

    # The model call

    def _complete_with_retry(self, messages: list[dict]) -> CompletionResult:
        """Call the model, retrying a bounded number of malformed responses.

        Each attempt streams normally; a failed attempt may therefore have
        already shown partial text, which the warning explains. Any other
        provider failure propagates immediately.
        """
        for attempt in range(1 + _MALFORMED_RETRIES):
            self._ui.begin_assistant()
            written: list[str] = []
            try:
                result = self._complete(messages, written)
            except MalformedModelOutputError:
                self._ui.end_assistant()
                if attempt == _MALFORMED_RETRIES:
                    raise
                self._ui.warning(
                    "The model returned malformed output; retrying "
                    f"({attempt + 1} of {_MALFORMED_RETRIES})."
                )
                continue
            except (TurnInterrupted, KeyboardInterrupt):
                self._ui.end_assistant()
                self._record_interrupted_response("".join(written))
                raise
            self._ui.end_assistant()
            return result
        raise AssertionError("unreachable")

    def _complete(self, messages: list[dict], written: list[str]) -> CompletionResult:
        """Make one model call, abandoning it at once if the turn is stopped.

        ``written`` collects the visible text as it streams, so an interrupted
        response can be recorded as far as it got.
        """
        cancel = self._cancel

        def on_text(text: str) -> None:
            # A response being abandoned may still deliver a chunk or two.
            if cancel is not None and cancel.tripped:
                return
            written.append(text)
            self._ui.stream_assistant(text)

        def on_thinking(text: str) -> None:
            if cancel is not None and cancel.tripped:
                return
            self._ui.stream_thinking(text)

        if cancel is None:
            return self._llm.complete(
                messages,
                tools=self._tools.schemas(),
                on_text=on_text,
                on_thinking=on_thinking,
            )
        return run_abandonable(
            lambda: self._llm.complete(
                messages,
                tools=self._tools.schemas(),
                on_text=on_text,
                on_thinking=on_thinking,
                should_stop=lambda: cancel.tripped,
            ),
            cancel,
        )

    def _record_interrupted_response(self, written: str) -> None:
        """Store what the model had said when it was stopped, marked as cut off.

        Without this the next request would hold two user messages in a row
        and the model would not know its earlier answer never completed.
        """
        text = written.strip()
        content = f"{text}\n\n{INTERRUPTED_MARK}" if text else INTERRUPTED_MARK
        self._session.append({"role": "assistant", "content": content})

    # Context management

    def _manage_context(self) -> None:
        if self._context_manager is None:
            return
        cleared = self._context_manager.maybe_clear(self._session)
        if cleared is not None:
            report = getattr(self._ui, "context_cleared", None)
            if report is not None:
                report(cleared)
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
        saved = None
        if self._context_manager is not None:
            summary = self._context_manager.summary_text(self._session)
            tail = self._context_manager.tail_messages(self._session)
            saved = self._context_manager.saved_outputs_text(self._session)
        else:
            summary = None
            tail = self._session.messages
        if summary:
            system_content = (
                f"{system_content}\n\nSummary of earlier conversation:\n{summary}"
            )
        if saved:
            system_content = f"{system_content}\n\n{saved}"
        todos = self._todos_out_of_view(tail)
        if todos:
            system_content = f"{system_content}\n\n{todos}"
        tail = without_stale_reasoning(close_open_tool_calls(tail))
        return [system_message(system_content), *tail]

    def _todos_out_of_view(self, tail: list[dict]) -> str | None:
        """The task list, when no update of it is left in the conversation.

        The latest update_todos call normally shows the model its list. Once
        that call has been summarized away, the list is restated here so it
        is not lost.
        """
        if self._todos is None or not len(self._todos):
            return None
        for message in tail:
            for call in message.get("tool_calls") or []:
                if call.get("function", {}).get("name") == TODO_TOOL_NAME:
                    return None
        return (
            "Your current task list (keep it up to date with "
            f"{TODO_TOOL_NAME}):\n{self._todos.render()}"
        )

    # Tool calls

    def _run_tool_calls(self, calls: list[dict]) -> None:
        """Run the tool calls of one model step, in order.

        Runs of consecutive calls that are safe to run together are started
        at the same time; everything else runs one call after another.
        """
        index = 0
        while index < len(calls):
            self._stop_if_interrupted()
            group = self._parallel_group(calls, index)
            if len(group) > 1:
                self._run_parallel(group)
                index += len(group)
            else:
                self._handle_tool_call(calls[index])
                index += 1
        self._stop_if_interrupted()

    def _parallel_group(self, calls: list[dict], start: int) -> list[dict]:
        """The calls from ``start`` on that may all run at the same time."""
        if self._max_parallel_tools <= 1:
            return []
        group: list[dict] = []
        for call in calls[start:]:
            tool = self._find_tool(call["function"]["name"])
            if tool is None or not tool.parallel_safe:
                break
            group.append(call)
        return group

    def _find_tool(self, name: str) -> Tool | None:
        try:
            return self._tools.get(name)
        except ToolError:
            return None

    def _run_parallel(self, calls: list[dict]) -> None:
        """Run several read-only calls at once and record them in order.

        A failure in one call is that call's result and does not affect the
        others. If the turn is interrupted, calls that have not finished are
        recorded as interrupted and not waited for; they change nothing, so
        leaving them to finish in the background is harmless.
        """
        for call in calls:
            self._ui.tool_started(call["function"]["name"], call["function"]["arguments"])
        executor = ThreadPoolExecutor(
            max_workers=min(len(calls), self._max_parallel_tools),
            thread_name_prefix="termcoder-tool",
        )
        futures: list[Future] = [
            executor.submit(
                self._run_tool, call["function"]["name"], call["function"]["arguments"]
            )
            for call in calls
        ]
        try:
            pending = set(futures)
            while pending and not self._interrupted():
                _, pending = wait(pending, timeout=_PARALLEL_POLL_S)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
        for call, future in zip(calls, futures):
            self._record_result(call, self._parallel_result(future))

    @staticmethod
    def _parallel_result(future: Future) -> ToolResult:
        if not future.done() or future.cancelled():
            return ToolResult(
                content=_INTERRUPTED_TOOL_RESULT, ok=False, display="interrupted"
            )
        try:
            return future.result()
        except Exception as exc:
            return ToolResult(
                content=f"Tool error: {type(exc).__name__}: {exc}", ok=False
            )

    def _handle_tool_call(self, call: dict) -> None:
        name = call["function"]["name"]
        raw_args = call["function"]["arguments"]
        self._ui.tool_started(name, raw_args)
        self._record_result(call, self._run_tool(name, raw_args))

    def _record_result(self, call: dict, result: ToolResult) -> None:
        """Show a tool's result and add it to the conversation."""
        name = call["function"]["name"]
        self._ui.tool_finished(name, result)
        content = self._fit_result(name, call["function"]["arguments"], result)
        self._session.append(tool_message(call["id"], content))

    def _fit_result(self, name: str, raw_args: str, result: ToolResult) -> str:
        """Cut an oversized tool result down to what the context can afford.

        A single huge result (a large file, verbose build output) can otherwise
        fill a small model's whole context window in one step. The start and
        the end are kept. For a command or an external tool the complete
        output is saved to a file and the model is told where; for the other
        tools the model is told to ask for a narrower slice.
        """
        content = result.content
        limit = self._max_tool_result_chars
        too_long = bool(limit) and len(content) > limit
        if not too_long and result.full_content is None:
            return content
        if too_long:
            head = limit // 2
            content = trim_output(content, head, limit - head)
        complete = result.full_content if result.full_content is not None else result.content
        saved_note = self._save_output(name, raw_args, complete)
        if saved_note:
            return f"{content}\n\n{saved_note}"
        if too_long:
            return (
                f"{content}\n\n(This result was {len(result.content):,} characters "
                "and was shortened to fit the context window. Ask for a narrower "
                "slice, for example a line range or a more specific search, to "
                "see the rest.)"
            )
        return content

    def _save_output(self, name: str, raw_args: str, complete: str) -> str | None:
        """Save a complete output to a file; return the note for the model.

        Returns None when this tool's output is not saved or saving failed, in
        which case the shortened result stands on its own.
        """
        tool = self._find_tool(name)
        if self._outputs is None or tool is None or not tool.save_long_output:
            return None
        try:
            saved = self._outputs.save(name, complete)
        except OSError as exc:
            self._context.emit(f"could not save the full output: {exc}")
            return None
        self._session.add_saved_output(
            {
                "path": saved.path,
                "tool": name,
                "about": shorten(raw_args or "", _ABOUT_LIMIT),
                "chars": saved.chars,
                "lines": saved.lines,
                # The index the tool result is about to take in the transcript.
                "message_index": self._session.message_count,
            }
        )
        self._context.emit(f"full output saved to {saved.path}")
        return (
            f"(The output above was shortened. The complete output, {saved.chars:,} "
            f"characters in {saved.lines:,} lines, is saved in the file "
            f"{saved.path}. Read the part you need with read_file and a line "
            "range. The file stays available for the rest of this session.)"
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
        except TurnInterrupted:
            return ToolResult(
                content=_INTERRUPTED_TOOL_RESULT, ok=False, display="interrupted"
            )
        except Exception as exc:
            # Any other failure inside a tool (an unreadable file, a broken MCP
            # server) is reported to the model as the tool's result. Letting it
            # escape would abort the turn and leave the tool call unanswered.
            return ToolResult(
                content=f"Tool error: {type(exc).__name__}: {exc}", ok=False
            )
