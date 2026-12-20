"""Files holding tool output that was too long to keep in the conversation.

When a command or an external tool produces more output than the context can
afford, the model is given the start and the end, and the complete text is
written here. The files live inside the workspace, under the session's own
directory, so the model can read any part back with its ordinary file tools.

They are plain text and safe to delete once a session is no longer needed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass(frozen=True)
class SavedOutput:
    """Where one output was written, and how big it is."""

    path: str
    chars: int
    lines: int


class OutputStore:
    """Writes long tool outputs to numbered files for one session."""

    def __init__(self, directory: Path, workspace_root: Path):
        self._directory = Path(directory)
        self._root = Path(workspace_root)

    @property
    def directory(self) -> Path:
        return self._directory

    def save(self, tool_name: str, text: str) -> SavedOutput:
        """Write ``text`` to a new file and describe it.

        The returned path is relative to the workspace root, with forward
        slashes, which is the form the file tools expect on every platform.
        Raises OSError when the file cannot be written.
        """
        self._directory.mkdir(parents=True, exist_ok=True)
        label = _UNSAFE.sub("_", tool_name).strip("_")[:40] or "tool"
        number = self._next_number()
        path = self._directory / f"{number:04d}-{label}.txt"
        body = text if text.endswith("\n") else text + "\n"
        path.write_text(body, encoding="utf-8", errors="replace")
        return SavedOutput(
            path=self._relative(path),
            chars=len(text),
            lines=text.count("\n") + 1,
        )

    def _next_number(self) -> int:
        highest = 0
        for existing in self._directory.glob("*.txt"):
            prefix = existing.name.split("-", 1)[0]
            if prefix.isdigit():
                highest = max(highest, int(prefix))
        return highest + 1

    def _relative(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self._root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()


__all__ = ["OutputStore", "SavedOutput"]
