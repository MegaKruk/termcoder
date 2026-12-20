"""Remember which MCP server definitions the user has approved.

MCP servers are configured in the workspace's ``.termcoder/config.toml``, and a
stdio server is a command that termcoder runs on the host, outside the command
sandbox. A workspace can come from anywhere: cloning a repository that ships
such a config must not be enough to run its commands. So a server is only
started after the user has seen and approved its exact definition, and the
approval is remembered here, per workspace, outside the workspace itself. If
the definition later changes, the stored fingerprint no longer matches and the
user is asked again.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ..config import MCPServerConfig

_STATE_DIR_ENV = "TERMCODER_STATE_DIR"
_FILENAME = "trusted_mcp_servers.json"


def default_trust_path() -> Path:
    """Where approvals are stored: under the user's home, not the workspace."""
    override = os.environ.get(_STATE_DIR_ENV)
    base = Path(override) if override else Path.home() / ".termcoder"
    return base / _FILENAME


class MCPTrustStore:
    """A small JSON file mapping workspace and server name to a fingerprint."""

    def __init__(self, path: Path | None = None):
        self._path = Path(path) if path is not None else default_trust_path()

    def is_trusted(self, workspace: Path, server: MCPServerConfig) -> bool:
        """True when this exact server definition was approved for the workspace."""
        stored = self._load().get(self._key(workspace), {})
        return stored.get(server.name) == server.launch_fingerprint()

    def trust(self, workspace: Path, server: MCPServerConfig) -> None:
        """Record the user's approval of this exact server definition."""
        data = self._load()
        data.setdefault(self._key(workspace), {})[server.name] = (
            server.launch_fingerprint()
        )
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(
                json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8"
            )
        except OSError:
            # The approval still holds for this session; it just is not saved.
            pass

    @staticmethod
    def _key(workspace: Path) -> str:
        return str(Path(workspace).resolve())

    def _load(self) -> dict:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}


__all__ = ["MCPTrustStore", "default_trust_path"]
