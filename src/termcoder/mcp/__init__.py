"""MCP (Model Context Protocol) client and tool adapters."""

from .client import (
    MCPCallResult,
    MCPClient,
    MCPConnectionError,
    MCPServerStatus,
    MCPToolInfo,
    ToolChanges,
    diff_tools,
)
from .tools import (
    MCPTool,
    namespaced_tool_name,
    register_mcp_tools,
    server_tool_names,
    sync_server_tools,
)
from .trust import MCPTrustStore

__all__ = [
    "MCPCallResult",
    "MCPClient",
    "MCPConnectionError",
    "MCPServerStatus",
    "MCPTool",
    "MCPToolInfo",
    "MCPTrustStore",
    "ToolChanges",
    "diff_tools",
    "namespaced_tool_name",
    "register_mcp_tools",
    "server_tool_names",
    "sync_server_tools",
]
