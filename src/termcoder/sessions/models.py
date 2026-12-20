"""Session metadata.

Metadata is stored in a small JSON sidecar next to each chat transcript so the
session list can be shown without reading every message line.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class SessionMeta:
    """Lightweight metadata describing one chat session."""

    id: str
    title: str
    created_at: str
    updated_at: str
    model: str
    summary: str | None = None
    summary_through: int = 0
    # Tool results in messages before this index are shown to the model as
    # short placeholders (see context.compaction).
    cleared_through: int = 0
    # Long tool outputs saved to files: dicts with path, tool, about, chars,
    # lines and message_index.
    saved_outputs: list[dict] = field(default_factory=list)
    # The agent's task list when the todo tool is in use: dicts with content
    # and status.
    todos: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "SessionMeta":
        return cls(
            id=data["id"],
            title=data.get("title", "untitled"),
            created_at=data["created_at"],
            updated_at=data.get("updated_at", data["created_at"]),
            model=data.get("model", "unknown"),
            summary=data.get("summary"),
            summary_through=int(data.get("summary_through", 0)),
            cleared_through=int(data.get("cleared_through", 0)),
            saved_outputs=list(data.get("saved_outputs") or []),
            todos=list(data.get("todos") or []),
        )
