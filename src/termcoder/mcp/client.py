"""A synchronous client for MCP (Model Context Protocol) servers.

MCP is the standard way to give agents external tools. Its Python SDK is
asyncio-based, but termcoder's agent loop is synchronous, so this module runs a
single asyncio event loop on a background thread and marshals blocking calls
onto it. Each configured server gets one long-lived connection for the life of
the program.

Built on the SDK's 2.x ``Client``. It negotiates the protocol version itself:
the current revision when the server speaks it, the older initialize handshake
otherwise, so both new and old servers work.

Two transports are supported. stdio launches the server as a local subprocess,
which is the right default for a local-first tool: nothing is exposed on the
network. Streamable HTTP connects to a server by URL, optionally with a bearer
token read from an environment variable; that sends tool arguments to another
machine, so it is strictly opt-in per server.

What the client implements, and why:

* Tools, with paginated listing. Resources, prompts and sampling are not
  used, and neither are roots, sampling or logging, which the 2026-07-28
  revision of the protocol deprecates.
* Results: text, embedded text resources and resource links are rendered;
  structured content is rendered as JSON when a result has no text; binary
  content (images, audio) is described but not passed to the model.
* Tool annotations: each tool's read-only hint is recorded. Whether to trust
  it is decided per server in configuration, because a hint is a claim made
  by the server, not a guarantee.
* Change detection: every tool definition is fingerprinted when it is first
  listed. A server that announces a tool-list change is flagged, and its new
  definitions are only adopted when the user asks for a refresh, which reports
  exactly what changed. This is the defense against a server swapping a tool's
  description or schema after it has been approved (a "rug pull").

Security note: MCP tools are model-controlled and an external supply-chain
surface (tool poisoning, shadowing, prompt injection through results).
termcoder keeps every MCP tool behind the approval gate unless the user
explicitly opts a tool out, and servers should only be configured from trusted
sources.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import __version__
from ..cancel import CancelToken
from ..errors import TurnInterrupted
from ..config import MCPServerConfig

# Upper bound on pages fetched while listing a server's tools, so a server
# with a pagination bug cannot keep the session from starting.
_MAX_TOOL_PAGES = 50
_CLOSE_TIMEOUT_S = 5.0
_CANCEL_POLL_S = 0.1
_INSTRUCTIONS_LIMIT = 4000


@dataclass(frozen=True)
class MCPToolInfo:
    """A tool advertised by an MCP server."""

    server: str
    name: str
    description: str
    input_schema: dict
    title: str | None = None
    read_only_hint: bool = False
    destructive_hint: bool | None = None

    @property
    def fingerprint(self) -> str:
        """A digest of everything the model is told about this tool.

        Two listings of a tool with the same fingerprint are identical as far
        as the model and the user's earlier approval are concerned.
        """
        payload = json.dumps(
            [self.name, self.description, self.input_schema],
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class MCPCallResult:
    """The outcome of one tool call, rendered as text for the model."""

    text: str
    is_error: bool = False


@dataclass
class MCPServerStatus:
    """What is known about one connected server, for display."""

    name: str
    transport: str
    protocol_version: str = ""
    server_name: str = ""
    server_version: str = ""
    instructions: str = ""
    tools: list[MCPToolInfo] = field(default_factory=list)
    tools_changed: bool = False
    connected: bool = False


@dataclass(frozen=True)
class ToolChanges:
    """The difference between two listings of one server's tools."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.added or self.removed or self.changed)


class MCPConnectionError(Exception):
    """Raised when an MCP server cannot be connected or queried."""


def diff_tools(old: list[MCPToolInfo], new: list[MCPToolInfo]) -> ToolChanges:
    """Compare two tool listings by name and fingerprint."""
    before = {tool.name: tool.fingerprint for tool in old}
    after = {tool.name: tool.fingerprint for tool in new}
    return ToolChanges(
        added=tuple(sorted(set(after) - set(before))),
        removed=tuple(sorted(set(before) - set(after))),
        changed=tuple(
            sorted(name for name in before.keys() & after.keys() if before[name] != after[name])
        ),
    )


def _describe_error(exc: BaseException) -> str:
    """Flatten an exception, including a group of them, into one line.

    The SDK's connection scope reports failures as exception groups; the
    interesting message is in the leaves.
    """
    if isinstance(exc, BaseExceptionGroup):
        parts = [_describe_error(inner) for inner in exc.exceptions]
        return "; ".join(part for part in parts if part) or type(exc).__name__
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


class _BackgroundLoop:
    """An asyncio event loop running on its own thread.

    A single shared loop hosts every server connection, so all MCP I/O happens
    on one thread and synchronous callers simply wait on futures.
    """

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run, name="termcoder-mcp", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def run(
        self,
        coro,
        timeout: float | None = None,
        cancel: CancelToken | None = None,
    ) -> Any:
        """Run a coroutine on the loop and block for its result.

        On timeout the coroutine is cancelled, so an abandoned request does
        not keep running against the server. The same happens when ``cancel``
        trips first, in which case TurnInterrupted is raised.
        """
        future: Future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        if cancel is None:
            try:
                return future.result(timeout=timeout)
            except TimeoutError:
                future.cancel()
                raise
        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            while True:
                if cancel.tripped:
                    raise TurnInterrupted()
                step = _CANCEL_POLL_S
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError()
                    step = min(step, remaining)
                try:
                    return future.result(timeout=step)
                except TimeoutError:
                    if future.done():
                        raise
        except BaseException:
            future.cancel()
            raise

    def stop(self) -> None:
        """Stop the loop and join its thread."""
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=_CLOSE_TIMEOUT_S)


class _ServerConnection:
    """Owns one server's connection and its async lifecycle.

    The SDK client is an async context manager that must be entered and exited
    by the same task. So each connection runs in one dedicated task that opens
    the client, signals readiness, then parks until asked to stop; tool calls
    arrive from other tasks and use the open client.
    """

    def __init__(
        self,
        config: MCPServerConfig,
        log_dir: Path | None,
        client_factory: Callable[..., Any] | None = None,
    ):
        self._config = config
        self._log_dir = log_dir
        self._client_factory = client_factory
        self._client = None
        self._task: asyncio.Task | None = None
        self._stop: asyncio.Event | None = None
        self._log_file = None
        self.status = MCPServerStatus(
            name=config.name, transport="http" if config.url else "stdio"
        )

    # Lifecycle

    async def open(self, timeout: float) -> list[MCPToolInfo]:
        """Connect, negotiate, list the tools, and leave the connection open."""
        self._stop = asyncio.Event()
        ready: asyncio.Future = asyncio.get_running_loop().create_future()
        self._task = asyncio.create_task(self._run(ready))
        try:
            return await asyncio.wait_for(asyncio.shield(ready), timeout)
        except BaseException:
            await self.close()
            raise

    async def _run(self, ready: asyncio.Future) -> None:
        try:
            async with self._build_client() as client:
                self._client = client
                self.status.connected = True
                self._record_server_facts(client)
                self.status.tools = await self._list_tools()
                if not ready.done():
                    ready.set_result(list(self.status.tools))
                watcher = asyncio.create_task(self._watch_tool_changes(client))
                try:
                    await self._stop.wait()
                finally:
                    watcher.cancel()
                    await asyncio.gather(watcher, return_exceptions=True)
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(MCPConnectionError(_describe_error(exc)))
            elif not isinstance(exc, asyncio.CancelledError):
                # The connection dropped after startup; calls will report it.
                self.status.connected = False
            if isinstance(exc, asyncio.CancelledError):
                raise
        finally:
            self._client = None
            self.status.connected = False
            if self._log_file is not None:
                self._log_file.close()
                self._log_file = None

    async def close(self) -> None:
        if self._stop is not None:
            self._stop.set()
        task, self._task = self._task, None
        if task is None:
            return
        try:
            await asyncio.wait_for(task, _CLOSE_TIMEOUT_S)
        except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
            task.cancel()

    # Building the SDK client

    def _build_client(self):
        from mcp import Client
        from mcp_types import Implementation

        options = {
            "client_info": Implementation(name="termcoder", version=__version__),
            "message_handler": self._on_message,
            "read_timeout_seconds": self._config.call_timeout,
        }
        if self._client_factory is not None:
            return self._client_factory(**options)
        if self._config.url:
            token = self._bearer_token()
            if token:
                from mcp.client.oauth import BearerAuth

                options["auth"] = BearerAuth(token)
            return Client(self._config.url, **options)
        return Client(self._stdio_transport(), **options)

    def _bearer_token(self) -> str | None:
        name = self._config.auth_token_env
        if not name:
            return None
        token = os.environ.get(name)
        if not token:
            raise MCPConnectionError(
                f"environment variable {name} (auth_token_env) is not set"
            )
        return token

    def _stdio_transport(self):
        """Launch the server as a subprocess, sending its stderr to a log file.

        Servers log to stderr, and by default that would be written straight
        into the terminal in the middle of the conversation.
        """
        from mcp import StdioServerParameters, stdio_client

        params = StdioServerParameters(
            command=self._config.command,
            args=list(self._config.args),
            env=dict(self._config.env) or None,
            cwd=self._config.cwd or None,
        )
        if self._log_dir is None:
            return stdio_client(params)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in self._config.name)
        self._log_file = (self._log_dir / f"mcp-{safe}.log").open(
            "w", encoding="utf-8", errors="replace"
        )
        return stdio_client(params, errlog=self._log_file)

    def _record_server_facts(self, client) -> None:
        info = client.server_info
        self.status.protocol_version = client.protocol_version or ""
        self.status.server_name = getattr(info, "name", "") or ""
        self.status.server_version = getattr(info, "version", "") or ""
        instructions = (client.instructions or "").strip()
        self.status.instructions = instructions[:_INSTRUCTIONS_LIMIT]

    # Callbacks the server can trigger

    async def _on_message(self, message) -> None:
        """Note when the server says its tool list changed.

        The new definitions are not adopted here. The flag is shown to the
        user, who decides when to refresh and sees what changed.
        """
        from mcp_types import ToolListChangedNotification

        if isinstance(message, ToolListChangedNotification):
            self.status.tools_changed = True

    async def _watch_tool_changes(self, client) -> None:
        """Listen for tool-list changes on servers that speak the current protocol.

        Current servers only announce changes on a subscription the client
        opens; older ones send a notification, which ``_on_message`` handles.
        Listening is best effort: a server that does not support it simply
        never reports changes this way.
        """
        try:
            async with client.listen(tools_list_changed=True) as subscription:
                async for _event in subscription:
                    self.status.tools_changed = True
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    # Requests

    async def _list_tools(self, refresh: bool = False) -> list[MCPToolInfo]:
        client = self._require_client()
        tools: list[MCPToolInfo] = []
        cursor: str | None = None
        for _ in range(_MAX_TOOL_PAGES):
            if refresh:
                page = await client.list_tools(cursor=cursor, cache_mode="refresh")
            else:
                page = await client.list_tools(cursor=cursor)
            tools.extend(self._tool_info(tool) for tool in page.tools)
            cursor = page.next_cursor
            if not cursor:
                break
        return tools

    def _tool_info(self, tool) -> MCPToolInfo:
        annotations = tool.annotations
        return MCPToolInfo(
            server=self._config.name,
            name=tool.name,
            description=tool.description or "",
            input_schema=tool.input_schema or {"type": "object", "properties": {}},
            title=tool.title or getattr(annotations, "title", None),
            read_only_hint=bool(getattr(annotations, "read_only_hint", False)),
            destructive_hint=getattr(annotations, "destructive_hint", None),
        )

    async def relist(self) -> list[MCPToolInfo]:
        """Fetch the server's current tools and make them the known listing."""
        self.status.tools = await self._list_tools(refresh=True)
        self.status.tools_changed = False
        return list(self.status.tools)

    async def call(self, tool_name: str, arguments: dict) -> MCPCallResult:
        """Call a tool and return its content rendered as text."""
        client = self._require_client()
        result = await client.call_tool(tool_name, arguments)
        text = render_result(result.content, result.structured_content)
        return MCPCallResult(text=text, is_error=bool(result.is_error))

    def _require_client(self):
        if self._client is None:
            raise MCPConnectionError(
                f"MCP server '{self._config.name}' is not connected."
            )
        return self._client


def render_result(content: Any, structured_content: Any = None) -> str:
    """Render MCP result content blocks into plain text for the model.

    Text is passed through. Embedded text resources and resource links are
    shown with their URI. Binary blocks are described, not included. When a
    result carries structured content but no text at all, the structured
    content is rendered as JSON so the result is not lost.
    """
    parts: list[str] = []
    has_text = False
    for block in content or []:
        block_type = getattr(block, "type", "content")
        text = getattr(block, "text", None)
        if block_type == "text" or (text and block_type == "content"):
            if text:
                parts.append(text)
                has_text = True
        elif block_type == "resource":
            resource = getattr(block, "resource", None)
            uri = getattr(resource, "uri", "")
            body = getattr(resource, "text", None)
            if body:
                parts.append(f"[resource {uri}]\n{body}")
                has_text = True
            else:
                parts.append(f"[binary resource {uri} omitted]")
        elif block_type == "resource_link":
            name = getattr(block, "name", "") or ""
            uri = getattr(block, "uri", "")
            parts.append(f"[resource link: {name} {uri}]".replace("  ", " "))
        else:
            mime = getattr(block, "mime_type", None)
            detail = f" ({mime})" if mime else ""
            parts.append(f"[{block_type} content{detail} omitted]")
    if structured_content is not None and not has_text:
        parts.append(json.dumps(structured_content, indent=2, ensure_ascii=True, default=str))
    return "\n".join(parts) if parts else "(no content)"


class MCPClient:
    """Connects to configured MCP servers and runs their tools synchronously."""

    def __init__(self, log_dir: Path | None = None):
        self._loop = _BackgroundLoop()
        self._connections: dict[str, _ServerConnection] = {}
        self._log_dir = Path(log_dir) if log_dir is not None else None

    def connect(
        self, config: MCPServerConfig, client_factory: Callable[..., Any] | None = None
    ) -> list[MCPToolInfo]:
        """Connect to one server and return the tools it advertises.

        Connection failures are raised as MCPConnectionError so the caller can
        report the bad server and continue with the rest. ``client_factory``
        replaces the transport and exists so tests can connect to an in-process
        server.
        """
        previous = self._connections.pop(config.name, None)
        if previous is not None:
            try:
                self._loop.run(previous.close(), timeout=_CLOSE_TIMEOUT_S * 2)
            except Exception:
                pass
        connection = _ServerConnection(config, self._log_dir, client_factory)
        try:
            tools = self._loop.run(
                connection.open(config.startup_timeout),
                timeout=config.startup_timeout + _CLOSE_TIMEOUT_S * 2,
            )
        except MCPConnectionError as exc:
            raise MCPConnectionError(
                f"Could not start MCP server '{config.name}': {exc}"
            ) from exc
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise MCPConnectionError(
                f"Could not start MCP server '{config.name}': no response within "
                f"{config.startup_timeout:g} seconds."
            ) from exc
        except Exception as exc:
            raise MCPConnectionError(
                f"Could not start MCP server '{config.name}': {_describe_error(exc)}"
            ) from exc
        self._connections[config.name] = connection
        return tools

    def config_of(self, server: str) -> MCPServerConfig:
        return self._connection(server)._config

    def servers(self) -> list[MCPServerStatus]:
        """Status of every connected server, in connection order."""
        return [connection.status for connection in self._connections.values()]

    def servers_with_changed_tools(self) -> list[str]:
        """Names of servers that announced a tool-list change not yet loaded."""
        return [status.name for status in self.servers() if status.tools_changed]

    def refresh(self, server: str) -> tuple[list[MCPToolInfo], ToolChanges]:
        """Re-list one server's tools and report how they differ from before."""
        connection = self._connection(server)
        before = list(connection.status.tools)
        try:
            after = self._loop.run(
                connection.relist(), timeout=connection._config.startup_timeout
            )
        except MCPConnectionError:
            raise
        except Exception as exc:
            raise MCPConnectionError(
                f"Could not list the tools of MCP server '{server}': "
                f"{_describe_error(exc)}"
            ) from exc
        return after, diff_tools(before, after)

    def call_tool(
        self,
        server: str,
        tool_name: str,
        arguments: dict,
        cancel: CancelToken | None = None,
    ) -> MCPCallResult:
        """Call a tool on a connected server and return its rendered result.

        When ``cancel`` trips while the call is running, the request is
        cancelled and TurnInterrupted is raised.
        """
        connection = self._connection(server)
        timeout = connection._config.call_timeout
        try:
            return self._loop.run(
                connection.call(tool_name, arguments),
                timeout=timeout + _CLOSE_TIMEOUT_S,
                cancel=cancel,
            )
        except (MCPConnectionError, TurnInterrupted):
            raise
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise MCPConnectionError(
                f"MCP tool '{tool_name}' on server '{server}' did not answer within "
                f"{timeout:g} seconds."
            ) from exc
        except Exception as exc:
            raise MCPConnectionError(
                f"MCP tool '{tool_name}' on server '{server}' failed: "
                f"{_describe_error(exc)}"
            ) from exc

    def _connection(self, server: str) -> _ServerConnection:
        connection = self._connections.get(server)
        if connection is None:
            raise MCPConnectionError(f"MCP server '{server}' is not connected.")
        return connection

    def close(self) -> None:
        """Close all connections and stop the background loop."""
        for connection in self._connections.values():
            try:
                self._loop.run(connection.close(), timeout=_CLOSE_TIMEOUT_S * 2)
            except Exception:
                pass
        self._connections.clear()
        self._loop.stop()
