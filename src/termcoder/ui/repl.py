"""The interactive read-eval-print loop.

This module wires the pieces together: configuration, the model client, the
workspace guard, the tool registry with its command runner, the session store,
the snapshot store, the context manager, the approver and the agent. It also
handles slash commands. It is the one place that knows about all the parts,
which keeps every other module small and independent.
"""

from __future__ import annotations

import contextlib
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import FileHistory

from .. import __version__
from ..agent.loop import Agent
from ..agent.system_prompt import build_system_prompt
from ..config import AppConfig
from ..context import ContextManager, TokenCounter
from ..errors import ConfigError, ProviderError, TermcoderError, TurnInterrupted
from ..approval.types import ApprovalRequest
from ..mcp import (
    MCPClient,
    MCPConnectionError,
    MCPTrustStore,
    diff_tools,
    namespaced_tool_name,
    register_mcp_tools,
    sync_server_tools,
)
from ..mcp.tools import clean_server_text
from ..memory.loader import ProjectMemory, load_project_memory
from ..platform_info import detect_platform
from ..providers.capabilities import ModelCapabilities, ollama_capabilities
from ..providers.llm_client import LLMClient
from ..providers.usage import UsageTracker
from ..remote import (
    EventBus,
    SessionStateEvent,
    ThinkingVisibilityEvent,
    TurnEndedEvent,
    UserMessageEvent,
    remote_available,
)
from ..repomap.builder import RepoMapBuilder, RepoMapResult
from ..sandbox.runner import (
    HOST_EXECUTION_NOTICE,
    HostCommandRunner,
    build_command_runner,
)
from ..semantic import SemanticIndex, lancedb_available
from ..sessions.outputs import OutputStore
from ..sessions.store import SessionStore
from ..skills import SkillRegistry
from ..snapshots.store import NullSnapshotStore, SnapshotStore
from ..tools import build_default_registry
from ..tools.base import ToolContext
from ..tools.todos import TODO_TOOL_NAME, TodoList, UpdateTodosTool
from ..workspace.paths import WorkspaceGuard
from .approver import ConsoleApprover
from .broadcast import BroadcastingRenderer
from .interruptible import CancelToken, PromptInterrupted, prompt_interruptible
from .keys import TurnKeys
from .renderer import Renderer

_MIN_TOOL_RESULT_CHARS = 6_000
_MAX_TOOL_RESULT_CHARS = 100_000


@dataclass(frozen=True)
class SlashCommand:
    """One in-chat command: how it is typed, what it does, and its handler.

    Help is generated from these entries, so the help text and the dispatch
    table cannot drift apart. ``handler`` receives the text after the command
    name and returns True only when the session should end.
    """

    usage: str
    description: str
    handler: Callable[[str], bool | None]
    aliases: tuple[str, ...] = ()
    # Commands that lower a safety barrier are only accepted from the keyboard
    # of the machine they affect, never from a remote client.
    terminal_only: bool = False

    @property
    def name(self) -> str:
        return self.usage.split()[0]


class Repl:
    """Run an interactive coding session in the terminal."""

    def __init__(self, config: AppConfig):
        self._config = config
        config.config_dir.mkdir(parents=True, exist_ok=True)

        self._bus = EventBus()
        self._show_thinking = config.show_thinking
        self._busy = False
        self._remote_server = None
        self._command_output = config.command_output
        self._renderer = BroadcastingRenderer(
            self._bus,
            thinking_visible=lambda: self._show_thinking,
            command_output=lambda: self._command_output,
        )
        self._prompt = PromptSession(history=FileHistory(str(config.history_path)))
        # Keyboard state around turns: the watcher of the running turn, the
        # messages typed during a turn that are waiting to be sent, and text
        # to place in the next prompt.
        self._turn_keys: TurnKeys | None = None
        self._queued_inputs: deque[str] = deque()
        self._prefill = ""
        self._approver = ConsoleApprover(
            self._renderer,
            prompt_session=self._prompt,
            bus=self._bus,
            keyboard_free=self._keyboard_free,
        )
        self._todos = TodoList(on_change=self._save_todos)
        self._clear_tool_results = config.context.clear_tool_results
        self._store = SessionStore(config.sessions_dir)
        self._workspace = WorkspaceGuard(config.workspace)
        self._runner = build_command_runner(config.sandbox, config.workspace)
        self._skills = self._load_skills()
        self._semantic_index = self._build_semantic_index()
        self._tools = build_default_registry(
            config,
            command_runner=self._runner,
            skills=self._skills,
            semantic_index=self._semantic_index,
        )
        self._mcp_client: MCPClient | None = None
        self._mcp_change_notified: set[str] = set()
        self._capabilities: dict[str, ModelCapabilities | None] = {}
        self._no_reasoning_notified: set[str] = set()
        self._mcp_tool_count = self._connect_mcp_servers()
        if config.todo_tool:
            self._tools.register(UpdateTodosTool(self._todos))
        self._context = ToolContext(
            workspace=self._workspace,
            approver=self._approver,
            emit=self._renderer.tool_progress,
            snapshots=NullSnapshotStore(),
        )

        self._usage = UsageTracker()
        self._llm = self._build_client()
        self._token_counter = TokenCounter()
        self._memory = self._load_memory()
        self._repo_map = self._build_repo_map()
        self._system_prompt = self._compose_system_prompt()
        self._context_manager = self._build_context_manager()
        self._session = self._store.create(model=config.active_model)
        self._snapshots = self._build_snapshots()
        self._context.snapshots = self._snapshots
        self._agent = self._build_agent()
        self._commands = self._build_commands()

    def run(self) -> None:
        """Start the main input loop."""
        self._renderer.banner(
            self._config.workspace,
            self._llm.model_name,
            sandbox=self._sandbox_label(),
            version=__version__,
        )
        self._warn_if_unsandboxed()
        self._report_model_limits()
        self._maybe_auto_index()
        self._show_understanding_status()
        if self._interrupt_keys_usable():
            self._renderer.status(
                "keys: Esc stops a running turn; what you type meanwhile is "
                "sent when it ends"
            )
        self._start_remote()
        try:
            self._loop()
        finally:
            self._close()
        self._renderer.info("Goodbye.")

    def _maybe_auto_index(self) -> None:
        """Build the semantic index at startup if enabled and set to auto."""
        if self._semantic_index is None or not self._config.semantic_search.auto_index:
            return
        self._renderer.status("semantic search: building index (first run may be slow)")
        status = self._semantic_index.build()
        if status.ok:
            self._renderer.status(
                f"semantic search: indexed {status.chunk_count} chunks from "
                f"{status.file_count} files"
            )
        else:
            self._renderer.status(f"semantic search: not indexed ({status.reason})")

    def _loop(self) -> None:
        while True:
            source, line = self._next_input()
            if line is None:
                break
            line = line.strip()
            if not line:
                continue
            self._bus.publish(UserMessageEvent(text=line, source=source))
            if source == "remote":
                self._echo_remote_input(line)
            done = False
            if line.startswith("/"):
                done = self._handle_command(line, source)
            else:
                self._run_turn(line)
            self._bus.publish(TurnEndedEvent())
            if done:
                break

    def _next_input(self) -> tuple[str, str | None]:
        """Wait for the next message from the terminal or a remote client.

        Remote input queued while the terminal prompt is open dismisses that
        prompt so the message is handled immediately. Returns the input source
        and the line, or None as the line when the terminal signals EOF.
        """
        while True:
            if self._queued_inputs:
                line = self._queued_inputs.popleft()
                self._echo_queued_input(line)
                return ("terminal", line)
            queued = self._bus.poll_input()
            if queued is not None:
                return ("remote", queued.text)
            cancel = CancelToken()
            remove = self._bus.add_input_listener(cancel.trip)
            prefill, self._prefill = self._prefill, ""
            try:
                line = prompt_interruptible(
                    self._prompt, self._input_prompt(), cancel, default=prefill
                )
            except PromptInterrupted:
                # A remote message arrived; what was typed so far is not
                # recoverable from the dismissed prompt, but the text carried
                # over from the last turn is.
                self._prefill = prefill
                continue
            except EOFError:
                return ("terminal", None)
            except KeyboardInterrupt:
                continue
            finally:
                remove()
            return ("terminal", line)

    def _input_prompt(self) -> FormattedText:
        """The styled prompt shown while waiting for the user's message."""
        return FormattedText(
            [
                ("", "\n"),
                ("bold ansicyan", "you"),
                ("ansicyan", f" {self._renderer.glyphs.prompt} "),
            ]
        )

    def _echo_queued_input(self, line: str) -> None:
        """Show a message that was typed during the previous turn.

        It was typed without being displayed, so it is shown now, as it is
        sent. The caller publishes it to remote clients like any other input.
        """
        self._renderer.console.print(
            f"\nyou {self._renderer.glyphs.prompt} {line}",
            style="cyan", markup=False, highlight=False,
        )

    def _echo_remote_input(self, line: str) -> None:
        """Show a remotely sent message on the terminal.

        Printed directly so it is not broadcast a second time; remote clients
        already learn about the message from its user_message event.
        """
        self._renderer.console.print(
            f"\nyou (phone) {self._renderer.glyphs.prompt} {line}",
            style="cyan", markup=False, highlight=False,
        )

    def _close(self) -> None:
        """Release resources held for the session, such as MCP servers."""
        if self._remote_server is not None:
            self._remote_server.stop()
            self._remote_server = None
        if self._mcp_client is not None:
            self._mcp_client.close()
            self._mcp_client = None

    def _run_turn(self, line: str) -> None:
        self._note_mcp_tool_changes()
        self._usage.begin_turn()
        reasoning_before = self._renderer.thinking_chars_received
        self._busy = True
        cancel = CancelToken()
        remove_remote_stop = self._bus.add_interrupt_listener(cancel.trip)
        keys = self._start_turn_keys(cancel)
        completed = False
        try:
            self._agent.run_turn(line, cancel=cancel)
            completed = True
        except ProviderError as exc:
            self._renderer.error(str(exc))
            self._renderer.warning(
                "Check that the selected model is reachable. For the default "
                "Ollama model, make sure Ollama is running and the model is "
                "pulled. For cloud models, check the API key environment "
                "variable."
            )
        except (TurnInterrupted, KeyboardInterrupt):
            # Tripping the token also stops anything still running in the
            # background for this turn.
            cancel.trip()
            self._renderer.warning(
                "Interrupted. What was done so far is kept; send a message to "
                "continue or to change direction."
            )
        finally:
            remove_remote_stop()
            self._finish_turn_keys(keys, completed)
            self._busy = False
            if self._config.show_usage and self._usage.turn.calls:
                self._renderer.usage(self._usage.turn, self._usage.session)
            if self._renderer.thinking_chars_received == reasoning_before:
                self._note_missing_reasoning()

    # Keyboard during a turn

    def _interrupt_keys_usable(self) -> bool:
        """Whether the keyboard can be watched while a turn runs."""
        if not self._config.interrupt_keys:
            return False
        try:
            return sys.stdin.isatty()
        except (AttributeError, ValueError):
            return False

    def _start_turn_keys(self, cancel: CancelToken) -> TurnKeys | None:
        """Start watching the keyboard for this turn, if that is possible."""
        if not self._interrupt_keys_usable():
            return None
        # Text left unfinished in an earlier turn is carried into this one, so
        # typing simply continues it. This happens when a queued message
        # starts the next turn before the prompt is shown again.
        keys = TurnKeys(
            on_interrupt=cancel.trip,
            on_line=self._renderer.queued,
            initial_text=self._prefill,
        )
        if not keys.start():
            keys.stop()
            return None
        self._prefill = ""
        self._turn_keys = keys
        return keys

    def _finish_turn_keys(self, keys: TurnKeys | None, completed: bool) -> None:
        """Stop the watcher and decide what happens to what was typed.

        After a turn that ran to its end, finished lines are sent as the next
        messages. After an interrupted or failed turn nothing is sent on its
        own: everything typed, including lines still waiting from earlier
        turns, goes into the next prompt, since the user most likely wants to
        reconsider it.
        """
        self._turn_keys = None
        lines: list[str] = []
        unfinished = self._prefill
        if keys is not None:
            keys.stop()
            lines = keys.typed.take_lines()
            unfinished = keys.typed.take_unfinished()
        if completed:
            self._queued_inputs.extend(lines)
            self._prefill = unfinished
            return
        waiting = [*self._queued_inputs, *lines]
        self._queued_inputs.clear()
        self._prefill = " ".join([*waiting, unfinished]).strip()

    def _keyboard_free(self) -> contextlib.AbstractContextManager:
        """Keep the turn's key watcher off the keyboard while a prompt is open."""
        keys = self._turn_keys
        if keys is None:
            return contextlib.nullcontext()
        return keys.suspended()

    # The agent's task list

    def _save_todos(self, items: list[dict]) -> None:
        self._session.set_todos(items)

    def _todo_tool_on(self) -> bool:
        return TODO_TOOL_NAME in self._tools.names()

    def _set_todo_tool(self, enabled: bool) -> None:
        if enabled == self._todo_tool_on():
            return
        if enabled:
            self._tools.register(UpdateTodosTool(self._todos))
        else:
            self._tools.unregister(TODO_TOOL_NAME)
        # The system prompt lists the tool names.
        self._rebuild_prompt_dependents()

    def _cmd_todo(self, argument: str = "") -> None:
        """Show the task list, switch the task-list tool, or plan a task."""
        text = argument.strip()
        choice = text.lower()
        if not text:
            state = "on" if self._todo_tool_on() else "off"
            self._renderer.info(f"Task-list tool: {state}.")
            if len(self._todos):
                self._renderer.plain(self._todos.render())
                self._renderer.status(self._todos.summary())
            elif self._todo_tool_on():
                self._renderer.status("The task list is empty.")
            else:
                self._renderer.status(
                    "Start a planned task with /todo <what to do>, or switch "
                    "the tool on with /todo on."
                )
            return
        if choice == "on":
            self._set_todo_tool(True)
            self._renderer.info(
                "Task-list tool on: the agent can keep a task list for work "
                "with several steps."
            )
            return
        if choice == "off":
            self._set_todo_tool(False)
            self._renderer.info("Task-list tool off. The list itself is kept.")
            return
        if choice == "clear":
            self._todos.replace([])
            self._renderer.info("Task list cleared.")
            return
        self._set_todo_tool(True)
        self._run_turn(
            "Plan this task with a task list and then carry it out. First call "
            f"{TODO_TOOL_NAME} with the steps. Then work through them one at a "
            "time, keeping the list up to date: mark the step you are working "
            "on as in_progress and each finished step as done.\n\n"
            f"Task: {text}"
        )

    # Context status

    def _cmd_context(self, argument: str = "") -> None:
        """Show how full the context is, or switch tool-result clearing."""
        words = argument.lower().split()
        if words[:1] == ["clearing"] and words[1:] in (["on"], ["off"]):
            self._clear_tool_results = words[1] == "on"
            self._context_manager.set_clear_tool_results(self._clear_tool_results)
            self._renderer.status(
                f"clearing of old tool results: {words[1]}"
            )
            return
        if words:
            self._renderer.warning(
                "Usage: /context, /context clearing on or /context clearing off."
            )
            return
        meta = self._session.meta
        settings = self._config.context
        window = self._config.model().context_window
        used = self._context_manager.estimate_tokens(self._session)
        size = f"about {used:,} tokens"
        if window:
            size += f" of {window:,} ({used * 100 // window}%)"
        if self._clear_tool_results:
            clearing = (
                f"on: past {settings.clear_threshold:.0%} full, tool results "
                f"older than {settings.clear_after_turns} turn(s) are cleared"
            )
        else:
            clearing = "off"
        compaction = (
            f"on: past {settings.compact_threshold:.0%} full, all but the last "
            f"{settings.keep_recent_turns} turn(s) are summarized"
            if settings.auto_compact
            else "off (use /compact)"
        )
        rows = [
            ("in context", size),
            ("messages", f"{self._session.message_count} in this session"),
            ("summarized", f"the first {meta.summary_through} message(s)"
             if meta.summary_through else "nothing yet"),
            ("tool results cleared", f"in the first {meta.cleared_through} message(s)"
             if meta.cleared_through else "none yet"),
            ("clearing", clearing),
            ("compaction", compaction),
            ("saved outputs", f"{len(meta.saved_outputs)} file(s)"),
        ]
        self._renderer.table(rows, title="Context")
        for entry in meta.saved_outputs[-5:]:
            self._renderer.tool_progress(str(entry.get("path")))

    def _sandbox_label(self) -> str:
        if not self._config.allow_run_command:
            return "disabled"
        if self._runner.is_sandboxed:
            network = "network on" if self._config.sandbox.network else "no network"
            return f"{self._runner.backend} sandbox ({network})"
        return "this machine (no sandbox)"

    # Sandbox bypass

    def _host_notice(self, fallback: bool = False) -> None:
        """Show the warning that commands run on the host without a sandbox."""
        lines = list(HOST_EXECUTION_NOTICE)
        if fallback:
            lines[0] = (
                "No container engine (Podman or Docker) was found, so commands "
                "the agent runs execute directly on this machine."
            )
            lines[-1] = (
                "Install rootless Podman or Docker to get the sandbox back, or "
                "set allow_run_command = false to remove the command tool."
            )
        self._renderer.notice("Sandbox off: commands run on this machine", lines)

    def _warn_if_unsandboxed(self) -> None:
        if not self._config.allow_run_command or self._runner.is_sandboxed:
            return
        requested = (self._config.sandbox.backend or "auto").lower() == "host"
        self._host_notice(fallback=not requested)

    def _set_runner(self, runner) -> None:
        """Swap the command runner everywhere it is used."""
        self._runner = runner
        self._tools.get("run_command").set_runner(runner)
        # The system prompt tells the model which shell its commands run in,
        # and that changes with the runner.
        self._rebuild_prompt_dependents()

    def _cmd_sandbox(self, argument: str = "") -> None:
        """Report where commands run, or switch between sandbox and host."""
        if not self._config.allow_run_command:
            self._renderer.info(
                "The command tool is disabled (allow_run_command = false), so "
                "there is nothing to sandbox."
            )
            return
        choice = argument.strip().lower()
        if not choice:
            self._renderer.info(f"Commands run in: {self._sandbox_label()}.")
            self._renderer.status(self._runner.describe())
            hint = "off" if self._runner.is_sandboxed else "on"
            self._renderer.status(f"Switch with /sandbox {hint}.")
            return
        if choice == "off":
            if self._runner.is_sandboxed:
                self._set_runner(HostCommandRunner(self._config.workspace))
            self._host_notice()
            return
        if choice == "on":
            if self._runner.is_sandboxed:
                self._renderer.info(f"Already sandboxed: {self._sandbox_label()}.")
                return
            settings = self._config.sandbox
            if (settings.backend or "auto").lower() == "host":
                settings = replace(settings, backend="auto")
            try:
                runner = build_command_runner(settings, self._config.workspace)
            except ConfigError as exc:
                self._renderer.error(str(exc))
                return
            if not runner.is_sandboxed:
                self._renderer.warning(
                    "Cannot switch the sandbox on: no container engine (Podman "
                    "or Docker) was found. Commands still run on this machine."
                )
                return
            self._set_runner(runner)
            self._renderer.info(
                f"Sandbox on: commands run in the {self._sandbox_label()}."
            )
            return
        self._renderer.warning("Usage: /sandbox, /sandbox on or /sandbox off.")

    # Remote control (Phase 6)

    def _start_remote(self) -> None:
        """Start the LAN remote server when configured, degrading gracefully."""
        if not self._config.remote.enabled:
            return
        if not remote_available():
            self._renderer.warning(
                "remote: enabled but the server dependencies are missing. "
                'Install them with: pip install -e ".[remote]"'
            )
            return
        from ..remote.server import RemoteServer, generate_token

        settings = self._config.remote
        token = settings.token or generate_token()
        server = RemoteServer(
            self._bus,
            host=settings.host,
            port=settings.port,
            token=token,
            session_state=self._session_state_event,
            set_thinking=self._set_thinking,
            notify=self._renderer.status,
        )
        if server.start():
            self._remote_server = server
            self._renderer.status(f"remote: listening on {server.url}")
            self._renderer.status(
                "remote: open this address on a phone on the same network"
            )
        else:
            self._renderer.warning(f"remote: failed to start ({server.error})")

    def _session_state_event(self) -> SessionStateEvent:
        """Snapshot the session for a newly connected remote client."""
        return SessionStateEvent(
            workspace=str(self._config.workspace),
            model=self._llm.model_name,
            busy=self._busy,
            show_thinking=self._show_thinking,
        )

    def _set_thinking(self, enabled: bool) -> None:
        """Switch the shared reasoning display on or off, telling everyone.

        Called from the /thinking command on the main thread and from remote
        clients on the server thread; both paths are safe because the bus and
        the console are thread-safe and the flag is a simple boolean.
        """
        self._show_thinking = bool(enabled)
        self._bus.publish(ThinkingVisibilityEvent(enabled=self._show_thinking))
        state = "on" if self._show_thinking else "off"
        self._renderer.status(f"thinking display: {state}")
        if self._show_thinking:
            self._explain_empty_reasoning_up_front()

    # What the active model can do

    def _model_capabilities(self) -> ModelCapabilities | None:
        """Capabilities of the active model when it is a local Ollama model.

        Looked up once per model and remembered, including a failed lookup, so
        an unreachable server is not queried again on every turn.
        """
        model = self._config.model()
        if model.model not in self._capabilities:
            self._capabilities[model.model] = ollama_capabilities(model)
        return self._capabilities[model.model]

    def _why_no_reasoning(self) -> str | None:
        """Explain up front why the reasoning display will stay empty, if known."""
        capabilities = self._model_capabilities()
        if capabilities is None or capabilities.thinking:
            return None
        name = self._config.model().ollama_model_name()
        return (
            f"note: {name} is not a reasoning model (Ollama lists no 'thinking' "
            "capability for it), so there is no reasoning to show. Models that "
            "do reason include qwen3, gpt-oss and deepseek-r1."
        )

    def _note_missing_reasoning(self) -> None:
        """After a turn with the display on but no reasoning, say why, once.

        An empty reasoning display looks like a bug. Usually the model simply
        sent none: it does not reason, or it is a cloud model that only
        returns reasoning when asked to.
        """
        if not self._show_thinking or not self._usage.turn.calls:
            return
        model = self._config.model()
        if model.model in self._no_reasoning_notified:
            return
        self._no_reasoning_notified.add(model.model)
        reason = self._why_no_reasoning()
        if reason is None:
            if model.is_ollama():
                reason = (
                    f"note: {model.ollama_model_name()} sent no reasoning this "
                    "turn. Check that it is a reasoning model with: ollama show "
                    f"{model.ollama_model_name()}"
                )
            elif not model.reasoning_effort:
                reason = (
                    f"note: {model.model} sent no reasoning this turn. Cloud "
                    "models return reasoning only when asked: set "
                    f'reasoning_effort = "medium" under [models.{model.name}] in '
                    ".termcoder/config.toml."
                )
            else:
                reason = (
                    f"note: {model.model} sent no reasoning this turn; this "
                    "provider does not expose it for this model."
                )
        self._renderer.status(reason)

    def _report_model_limits(self) -> None:
        """Warn at startup about things the active model cannot do."""
        capabilities = self._model_capabilities()
        if capabilities is None:
            return
        model = self._config.model()
        name = model.ollama_model_name()
        if not capabilities.tools:
            self._renderer.warning(
                f"{name} does not support tool calling (Ollama lists no 'tools' "
                "capability for it), so it cannot read files, edit or run "
                "commands here. Pick a tool-capable model with /model or in "
                "config."
            )
        limit = capabilities.context_length
        if limit and model.context_window and model.context_window > limit:
            self._renderer.warning(
                f"context_window is set to {model.context_window} but {name} "
                f"supports at most {limit} tokens. Lower context_window for this "
                "model in config."
            )
        if self._show_thinking:
            self._explain_empty_reasoning_up_front()

    def _explain_empty_reasoning_up_front(self) -> None:
        """Say now, once per model, if the model is known not to reason."""
        model = self._config.model().model
        reason = self._why_no_reasoning()
        if reason and model not in self._no_reasoning_notified:
            self._no_reasoning_notified.add(model)
            self._renderer.status(reason)

    def _cmd_remote(self, _: str = "") -> None:
        """Report the remote server status and the address to open."""
        if self._remote_server is not None:
            self._renderer.info(f"Remote control is on: {self._remote_server.url}")
            return
        if self._config.remote.enabled:
            self._renderer.info("Remote control failed to start for this session.")
            return
        self._renderer.info(
            "Remote control is off. Start with --remote, or set enabled = true "
            "in the remote section of .termcoder/config.toml."
        )

    def _build_client(self) -> LLMClient:
        return LLMClient(
            self._config.model(),
            stream=self._config.stream,
            usage_tracker=self._usage,
        )

    def _build_summarizer(self) -> LLMClient:
        """Build the client that writes compaction summaries.

        Uses ``context.summary_model`` when configured, so a cheap model can
        handle the largest prompt termcoder sends; otherwise the active model.
        """
        name = self._config.context.summary_model
        if name:
            model_config = self._config.models.get(name)
            if model_config is None:
                raise ConfigError(
                    f"context.summary_model '{name}' is not a configured model. "
                    "Add it under [models] or remove the setting."
                )
        else:
            model_config = self._config.model()
        return LLMClient(model_config, stream=False, usage_tracker=self._usage)

    def _load_memory(self) -> ProjectMemory | None:
        settings = self._config.memory
        if not settings.enabled or not settings.files:
            return None
        return load_project_memory(self._config.workspace, settings.files)

    def _load_skills(self) -> SkillRegistry:
        settings = self._config.skills
        if not settings.enabled or not settings.directories:
            return SkillRegistry()
        directories = [
            self._config.workspace / name for name in settings.directories
        ]
        return SkillRegistry.from_directories(directories)

    def _build_semantic_index(self) -> SemanticIndex | None:
        """Create the semantic index when the feature is enabled and available."""
        settings = self._config.semantic_search
        if not settings.enabled:
            return None
        if not lancedb_available():
            self._renderer.status(
                "semantic search: enabled in config but LanceDB is not "
                "installed (install the 'semantic' extra)"
            )
            return None
        return SemanticIndex(
            root=self._config.workspace,
            db_path=self._config.cache_dir / "semantic",
            settings=settings,
        )

    def _connect_mcp_servers(self) -> int:
        """Connect configured MCP servers and register their tools.

        Returns the number of tools registered. A server is only started once
        the user has approved its exact definition; a failure to reach one
        server is reported and skipped so the session still starts.
        """
        servers = [
            server
            for server in self._config.mcp_servers
            if server.enabled and self._mcp_server_approved(server)
        ]
        if not servers:
            return 0
        self._mcp_client = MCPClient(log_dir=self._config.cache_dir / "logs")
        return register_mcp_tools(
            self._tools, self._mcp_client, servers, self._renderer.status
        )

    def _mcp_server_approved(self, server) -> bool:
        """Ask before starting a server whose definition is new or has changed.

        The config file lives in the workspace, which may be a repository from
        someone else, and starting a server runs its command on this machine
        outside the sandbox. Approval is remembered per workspace and lapses
        as soon as the definition changes.
        """
        store = MCPTrustStore()
        if store.is_trusted(self._config.workspace, server):
            return True
        outcome = self._approver.request(
            ApprovalRequest(
                tool_name=f"mcp-server:{server.name}",
                summary=(
                    f"Start MCP server '{server.name}' (new or changed in "
                    ".termcoder/config.toml)"
                ),
                detail=server.launch_description(),
                detail_kind="text",
                destructive=True,
                always_ask=True,
                note=(
                    "Starting this server runs the command above on your machine, "
                    "outside the sandbox, and gives the agent its tools. Approve "
                    "only if you trust it. You will not be asked again unless "
                    "its definition changes."
                ),
            )
        )
        if not outcome.approved:
            self._renderer.status(f"MCP: '{server.name}' was not started.")
            return False
        store.trust(self._config.workspace, server)
        return True

    def _mcp_instructions(self) -> dict[str, str]:
        """Usage notes each connected server supplied, cleaned for the prompt."""
        if self._mcp_client is None:
            return {}
        return {
            status.name: clean_server_text(status.instructions, 4000)
            for status in self._mcp_client.servers()
            if status.instructions
        }

    def _note_mcp_tool_changes(self) -> None:
        """Tell the user once when a server announces that its tools changed."""
        if self._mcp_client is None:
            return
        for name in self._mcp_client.servers_with_changed_tools():
            if name in self._mcp_change_notified:
                continue
            self._mcp_change_notified.add(name)
            self._renderer.warning(
                f"MCP server '{name}' reports that its tools changed. The "
                "definitions you started with stay in use until you run "
                "/mcp refresh, which shows what changed."
            )

    def _cmd_mcp(self, argument: str = "") -> None:
        """List MCP servers, or reload their tool definitions."""
        choice = argument.strip().lower()
        if choice not in ("", "refresh"):
            self._renderer.warning("Usage: /mcp or /mcp refresh.")
            return
        if self._mcp_client is None:
            self._renderer.info(
                "No MCP servers are connected. Add [[mcp_servers]] entries to "
                ".termcoder/config.toml."
            )
            return
        if choice == "refresh":
            self._refresh_mcp_servers()
        rows = []
        for status in self._mcp_client.servers():
            if not status.connected:
                state = "disconnected"
            elif status.tools_changed:
                state = "tools changed"
            else:
                state = "connected"
            count = len(
                [t for t in self._tools if getattr(t, "server", None) == status.name]
            )
            rows.append(
                (
                    status.name,
                    status.transport,
                    status.protocol_version or "-",
                    state,
                    f"{count} tool(s)",
                )
            )
        self._renderer.table(
            rows, headers=("server", "transport", "protocol", "status", "tools")
        )

    def _refresh_mcp_servers(self) -> None:
        """Reload every server's tools, reconnecting dropped ones.

        Reports what was added, removed or redefined. A redefined tool loses
        any "allow for the session" approval, since that approval was given
        for the old definition.
        """
        client = self._mcp_client
        changed_anything = False
        for status in list(client.servers()):
            config = client.config_of(status.name)
            try:
                if status.connected:
                    tools, changes = client.refresh(status.name)
                else:
                    before = list(status.tools)
                    tools = client.connect(config)
                    changes = diff_tools(before, tools)
                    self._renderer.status(f"MCP: reconnected '{status.name}'")
            except MCPConnectionError as exc:
                self._renderer.error(f"MCP: {exc}")
                continue
            self._mcp_change_notified.discard(status.name)
            sync_server_tools(self._tools, client, config, tools, self._renderer.status)
            if not changes:
                self._renderer.status(f"MCP: '{status.name}' tools are unchanged.")
                continue
            changed_anything = True
            for label, names in (
                ("added", changes.added),
                ("removed", changes.removed),
                ("redefined", changes.changed),
            ):
                if names:
                    self._renderer.warning(
                        f"MCP: '{status.name}' {label}: {', '.join(names)}"
                    )
            self._approver.forget(
                namespaced_tool_name(status.name, name)
                for name in (*changes.changed, *changes.removed)
            )
        if changed_anything:
            self._renderer.status(
                "Review redefined tools before approving them again (/tools lists "
                "them)."
            )
        # The system prompt lists the tool names and the servers' notes.
        self._rebuild_prompt_dependents()

    def _build_repo_map(self) -> RepoMapResult | None:
        settings = self._config.repomap
        if not settings.enabled:
            return None
        builder = RepoMapBuilder(
            root=self._config.workspace,
            cache_path=self._config.cache_dir / "repomap.json",
            budget_tokens=settings.tokens,
            token_counter=self._token_counter,
        )
        return builder.build()

    def _compose_system_prompt(self) -> str:
        """Compose the full, session-stable system prompt."""
        map_text = self._repo_map.text if self._repo_map else None
        platform_info = detect_platform()
        return build_system_prompt(
            self._workspace.root,
            self._tools.names(),
            platform_info.os_name,
            memory=self._memory,
            repo_map=map_text,
            skill_catalog=self._skills.catalog(),
            shell_family=platform_info.shell_family(),
            command_environment=self._runner.environment_for_model(),
            mcp_instructions=self._mcp_instructions(),
        )

    def _show_understanding_status(self) -> None:
        """Report what context the agent starts with, in dim status lines."""
        if self._memory is not None:
            note = " (truncated)" if self._memory.truncated else ""
            self._renderer.status(f"memory: {self._memory.path.name}{note}")
        if self._repo_map is not None:
            if self._repo_map.text:
                self._renderer.status(
                    f"repo map: {self._repo_map.tag_count} symbols from "
                    f"{self._repo_map.file_count} files, "
                    f"about {self._repo_map.tokens} tokens"
                )
            else:
                self._renderer.status(f"repo map: off ({self._repo_map.reason})")
        if len(self._skills) > 0:
            self._renderer.status(f"skills: {len(self._skills)} loaded")
        if self._config.web_search.enabled:
            self._renderer.status(
                f"web search: on ({self._config.web_search.provider})"
            )
        if self._semantic_index is not None and not self._config.semantic_search.auto_index:
            self._renderer.status("semantic search: on (use /index to build)")
        if self._mcp_tool_count > 0:
            self._renderer.status(f"mcp: {self._mcp_tool_count} tool(s)")

    def _build_context_manager(self) -> ContextManager:
        settings = self._config.context
        return ContextManager(
            auto_compact=settings.auto_compact,
            compact_threshold=settings.compact_threshold,
            keep_recent_turns=settings.keep_recent_turns,
            context_window=self._config.model().context_window,
            summarizer=self._build_summarizer(),
            token_counter=self._token_counter,
            system_prompt_tokens=self._token_counter.count_text(self._system_prompt),
            clear_tool_results=self._clear_tool_results,
            clear_threshold=settings.clear_threshold,
            clear_after_turns=settings.clear_after_turns,
        )

    def _build_snapshots(self):
        if not self._config.enable_undo:
            return NullSnapshotStore()
        root = self._config.snapshots_dir / self._session.meta.id
        return SnapshotStore(root, self._workspace)

    def _build_agent(self) -> Agent:
        return Agent(
            llm=self._llm,
            tools=self._tools,
            context=self._context,
            session=self._session,
            ui=self._renderer,
            system_prompt=self._system_prompt,
            max_iterations=self._config.max_tool_iterations,
            context_manager=self._context_manager,
            max_tool_result_chars=self._max_tool_result_chars(),
            max_parallel_tools=self._config.max_parallel_tools,
            outputs=self._build_output_store(),
            # The list is only restated to the model while the tool is on.
            todos=self._todos if self._todo_tool_on() else None,
        )

    def _build_output_store(self) -> OutputStore | None:
        """Where this session's long tool outputs are saved, if enabled."""
        if not self._config.context.save_long_outputs:
            return None
        return OutputStore(
            self._config.outputs_dir / self._session.meta.id, self._config.workspace
        )

    def _max_tool_result_chars(self) -> int:
        """How large one tool result may be for the active model.

        A quarter of the context window (at roughly four characters a token),
        so one result can never crowd out the rest of the conversation, within
        fixed lower and upper bounds.
        """
        window = self._config.model().context_window or 32_000
        return max(_MIN_TOOL_RESULT_CHARS, min(_MAX_TOOL_RESULT_CHARS, window))

    def _rebuild_prompt_dependents(self) -> None:
        """Recompose the prompt and rebuild what depends on its size."""
        self._system_prompt = self._compose_system_prompt()
        self._context_manager = self._build_context_manager()
        self._agent = self._build_agent()

    def _rebind_session(self) -> None:
        """Refresh per-session state after the active session changes."""
        self._usage.reset()
        self._todos.load(self._session.meta.todos)
        self._snapshots = self._build_snapshots()
        self._context.snapshots = self._snapshots
        self._agent = self._build_agent()

    def _build_commands(self) -> list[SlashCommand]:
        """Declare every slash command once, in the order /help lists them."""
        return [
            SlashCommand("/help", "Show this help.", self._cmd_help),
            SlashCommand("/new", "Start a new chat session.", self._cmd_new),
            SlashCommand(
                "/sessions", "List chat sessions for this workspace.",
                self._cmd_sessions,
            ),
            SlashCommand(
                "/resume <id>", "Resume a previous session by id.", self._cmd_resume
            ),
            SlashCommand(
                "/model [name]",
                "Show the active model, or switch to another configured one.",
                self._cmd_model,
            ),
            SlashCommand(
                "/compact [focus]",
                "Summarize older turns now to free context space.",
                self._cmd_compact,
            ),
            SlashCommand(
                "/usage", "Show token and cost usage for this session.",
                self._cmd_usage,
            ),
            SlashCommand(
                "/map [refresh]",
                "Show the repository map, or rebuild it from the files.",
                self._cmd_map,
            ),
            SlashCommand(
                "/memory [reload|section]",
                "Show the project memory file or one section, or reload it.",
                self._cmd_memory,
            ),
            SlashCommand("/skills", "List the loaded skills.", self._cmd_skills),
            SlashCommand(
                "/index", "Rebuild the semantic search index (when enabled).",
                self._cmd_index,
            ),
            SlashCommand(
                "/undo", "Revert the file changes from the most recent turn.",
                self._cmd_undo,
            ),
            SlashCommand(
                "/thinking",
                "Toggle live display of the model's reasoning tokens.",
                self._cmd_thinking,
            ),
            SlashCommand(
                "/output [on|off|head N|tail N|all]",
                "Toggle showing command output, or set how much of it to show.",
                self._cmd_output,
            ),
            SlashCommand(
                "/sandbox [on|off]",
                "Show where commands run; 'off' runs them on this machine "
                "without the sandbox, 'on' switches back.",
                self._cmd_sandbox,
                terminal_only=True,
            ),
            SlashCommand(
                "/remote", "Show the remote control status and phone URL.",
                self._cmd_remote,
            ),
            SlashCommand(
                "/mcp [refresh]",
                "List MCP servers, or reload their tools and show what changed.",
                self._cmd_mcp,
            ),
            SlashCommand(
                "/todo [task|on|off|clear]",
                "Plan a task with a task list, show the list, or switch the "
                "task-list tool.",
                self._cmd_todo,
            ),
            SlashCommand(
                "/context [clearing on|off]",
                "Show how full the context is, or switch clearing of old tool "
                "results.",
                self._cmd_context,
            ),
            SlashCommand("/tools", "List the available tools.", self._cmd_tools),
            SlashCommand("/clear", "Clear the screen.", self._cmd_clear),
            SlashCommand(
                "/exit", "Leave termcoder (also /quit).", self._cmd_exit,
                aliases=("/quit",),
            ),
        ]

    def _handle_command(self, line: str, source: str = "terminal") -> bool:
        parts = line.split(maxsplit=1)
        name = parts[0].lower()
        argument = parts[1].strip() if len(parts) > 1 else ""
        for command in self._commands:
            if name == command.name or name in command.aliases:
                if command.terminal_only and source != "terminal":
                    self._renderer.warning(
                        f"{command.name} can only be used from the terminal, "
                        "not from a remote client."
                    )
                    return False
                return bool(command.handler(argument))
        self._renderer.warning(f"Unknown command: {name}. Try /help.")
        return False

    def _cmd_help(self, _: str = "") -> None:
        self._renderer.table(
            [(command.usage, command.description) for command in self._commands],
            title="Commands",
        )

    def _cmd_exit(self, _: str = "") -> bool:
        return True

    def _cmd_usage(self, _: str = "") -> None:
        self._renderer.usage_report(self._usage.session)

    def _cmd_thinking(self, _: str = "") -> None:
        self._set_thinking(not self._show_thinking)

    def _cmd_output(self, argument: str = "") -> None:
        """Switch command output display on or off, or change its limits.

        With no argument the display is toggled. ``head N`` and ``tail N`` set
        how many characters to show from the start and the end of each stream
        (0 drops that end), and ``all`` removes the limit; each of those also
        switches the display on.
        """
        current = self._command_output
        words = argument.lower().split()
        if not words:
            updated = replace(current, show=not current.show)
        elif words == ["on"] or words == ["off"]:
            updated = replace(current, show=words[0] == "on")
        elif words == ["all"]:
            updated = replace(current, show=True, head_chars=0, tail_chars=0)
        elif len(words) == 2 and words[0] in ("head", "tail") and words[1].isdigit():
            field_name = f"{words[0]}_chars"
            updated = replace(current, show=True, **{field_name: int(words[1])})
        else:
            self._renderer.warning(
                "Usage: /output, /output on, /output off, /output head <N>, "
                "/output tail <N>, or /output all."
            )
            return
        self._command_output = updated
        self._renderer.status(f"command output: {updated.describe()}")

    def _cmd_clear(self, _: str = "") -> None:
        self._renderer.console.clear()

    def _cmd_new(self, _: str = "") -> None:
        self._session = self._store.create(model=self._config.active_model)
        self._rebind_session()
        self._renderer.info(f"Started a new session ({self._session.meta.id}).")

    def _cmd_sessions(self, _: str = "") -> None:
        sessions = self._store.list()
        if not sessions:
            self._renderer.info("No sessions yet.")
            return
        current = self._session.meta.id
        self._renderer.table(
            [
                (meta.id, meta.model, meta.title, "current" if meta.id == current else "")
                for meta in sessions
            ],
            headers=("id", "model", "title", ""),
        )

    def _cmd_resume(self, session_id: str) -> None:
        if not session_id:
            self._renderer.warning("Usage: /resume <id>. See /sessions for ids.")
            return
        try:
            self._session = self._store.open(session_id)
        except FileNotFoundError as exc:
            self._renderer.error(str(exc))
            return
        self._rebind_session()
        self._renderer.info(
            f"Resumed session {self._session.meta.id} "
            f"({len(self._session.messages)} messages)."
        )

    def _cmd_model(self, name: str) -> None:
        if not name:
            active = self._config.active_model
            self._renderer.table(
                [
                    (key, model.model, "active" if key == active else "")
                    for key, model in sorted(self._config.models.items())
                ],
                headers=("name", "model", ""),
                title="Models (switch with /model <name>)",
            )
            return
        try:
            self._config = self._config.with_active_model(name)
        except ConfigError as exc:
            self._renderer.error(str(exc))
            return
        self._llm = self._build_client()
        self._context_manager = self._build_context_manager()
        self._session.set_model(name)
        self._agent = self._build_agent()
        self._renderer.info(f"Switched to model '{name}'.")
        self._report_model_limits()

    def _cmd_compact(self, instructions: str) -> None:
        try:
            result = self._context_manager.force_compact(
                self._session, instructions or None
            )
        except ProviderError as exc:
            self._renderer.error(str(exc))
            return
        if result is None:
            self._renderer.info("Nothing to compact yet.")
            return
        self._renderer.compacted(result)

    def _cmd_undo(self, _: str = "") -> None:
        if not self._config.enable_undo:
            self._renderer.warning(
                "Undo is turned off in configuration (set enable_undo = true)."
            )
            return
        self._renderer.undone(self._snapshots.undo_last())

    def _cmd_map(self, argument: str) -> None:
        if argument and argument.lower() != "refresh":
            self._renderer.warning("Usage: /map or /map refresh.")
            return
        if not self._config.repomap.enabled:
            self._renderer.info("The repo map is disabled (repomap.enabled = false).")
            return
        if argument:
            self._repo_map = self._build_repo_map()
            self._rebuild_prompt_dependents()
            self._renderer.info("Rebuilt the repository map from the current files.")
        if self._repo_map is None or self._repo_map.text is None:
            reason = self._repo_map.reason if self._repo_map else "not built"
            self._renderer.info(f"No repository map: {reason}.")
            return
        self._renderer.plain(self._repo_map.text)
        self._renderer.status(
            f"({self._repo_map.tag_count} symbols from {self._repo_map.file_count} "
            f"files, about {self._repo_map.tokens} of "
            f"{self._config.repomap.tokens} budgeted tokens)"
        )

    def _cmd_memory(self, argument: str) -> None:
        arg = argument.strip()
        if arg.lower() == "reload":
            if not self._config.memory.enabled:
                self._renderer.info(
                    "Project memory is disabled (memory.enabled = false)."
                )
                return
            self._memory = self._load_memory()
            self._rebuild_prompt_dependents()
            self._renderer.info("Reloaded project memory from disk.")
            arg = ""
        if not self._config.memory.enabled:
            self._renderer.info("Project memory is disabled (memory.enabled = false).")
            return
        if self._memory is None:
            names = ", ".join(self._config.memory.files)
            self._renderer.info(
                f"No project memory file found (looked for: {names}). Create "
                "one to give the agent durable project context."
            )
            return
        # /memory <section name> shows just that section.
        if arg:
            section = self._memory.find_section(arg)
            if section is None:
                titles = ", ".join(self._memory.section_titles()) or "(none)"
                self._renderer.warning(
                    f"No memory section matching '{arg}'. Sections: {titles}."
                )
                return
            self._renderer.status(f"memory section: {section.title}")
            self._renderer.plain(section.body or "(empty section)")
            return
        # Plain /memory shows the file path, a section outline, then the text.
        self._renderer.status(f"memory file: {self._memory.path}")
        titles = self._memory.section_titles()
        if len(titles) > 1:
            outline = ", ".join(titles)
            self._renderer.status(f"sections: {outline}")
        self._renderer.plain(self._memory.text)

    def _cmd_tools(self, _: str = "") -> None:
        self._renderer.table(
            [
                (
                    tool.name,
                    "runs without asking" if tool.is_read_only else "needs approval",
                )
                for tool in self._tools
            ],
            headers=("tool", "access"),
        )

    def _cmd_skills(self, _: str = "") -> None:
        if len(self._skills) == 0:
            directories = ", ".join(self._config.skills.directories) or "(none)"
            self._renderer.info(
                "No skills loaded. Add SKILL.md folders under one of these "
                f"directories: {directories}."
            )
            return
        self._renderer.table(
            [
                (name, self._skills.get(name).description)
                for name in self._skills.names()
            ],
            title=f"{len(self._skills)} skill(s) loaded",
        )

    def _cmd_index(self, _: str = "") -> None:
        if self._semantic_index is None:
            if not self._config.semantic_search.enabled:
                self._renderer.info(
                    "Semantic search is disabled (set semantic_search.enabled = "
                    "true in config)."
                )
            else:
                self._renderer.info(
                    "Semantic search is enabled but unavailable; install the "
                    "'semantic' extra."
                )
            return
        self._renderer.info("Rebuilding the semantic index...")
        status = self._semantic_index.build()
        if status.ok:
            self._renderer.info(
                f"Indexed {status.chunk_count} chunks from {status.file_count} files."
            )
        else:
            self._renderer.error(f"Could not build the index: {status.reason}.")


def run_repl(config: AppConfig) -> None:
    """Build and run a REPL, reporting configuration errors cleanly."""
    try:
        Repl(config).run()
    except TermcoderError as exc:
        Renderer().error(str(exc))
