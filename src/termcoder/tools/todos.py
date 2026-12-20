"""An optional task list the agent keeps while it works.

Writing the steps of a larger task down, and ticking them off, helps a model
stay on course over many tool calls. The list is the agent's own working
state: updating it changes nothing in the workspace, so it needs no approval.

The tool is not part of the default tool set. The user switches it on for a
session with the /todo command.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

from .base import ReadOnlyTool, ToolContext, ToolResult

TODO_TOOL_NAME = "update_todos"

_MARKS = {"pending": "[ ]", "in_progress": "[>]", "done": "[x]"}
_MAX_ITEMS = 50


class TodoItem(BaseModel):
    """One step of the task."""

    content: str = Field(min_length=1, max_length=300, description="What to do.")
    status: Literal["pending", "in_progress", "done"] = Field(
        default="pending", description="pending, in_progress or done."
    )


class UpdateTodosArgs(BaseModel):
    """Arguments for the update_todos tool."""

    items: list[TodoItem] = Field(
        max_length=_MAX_ITEMS,
        description="The complete task list, in order. It replaces the old one.",
    )


class TodoList:
    """The current task list, with a hook that persists every change."""

    def __init__(self, on_change: Callable[[list[dict]], None] | None = None):
        self._items: list[dict] = []
        self._on_change = on_change

    @property
    def items(self) -> list[dict]:
        return [dict(item) for item in self._items]

    def __len__(self) -> int:
        return len(self._items)

    def load(self, items: list[dict]) -> None:
        """Replace the list without notifying, for restoring a session."""
        self._items = [
            {"content": str(item.get("content", "")), "status": item.get("status", "pending")}
            for item in items
            if str(item.get("content", "")).strip()
        ]

    def replace(self, items: list[dict]) -> None:
        """Replace the list and persist it."""
        self.load(items)
        if self._on_change is not None:
            self._on_change(self.items)

    def lines(self) -> list[str]:
        """The list as checklist lines."""
        return [
            f"{_MARKS.get(item['status'], '[ ]')} {item['content']}"
            for item in self._items
        ]

    def render(self) -> str:
        return "\n".join(self.lines()) if self._items else "(the task list is empty)"

    def summary(self) -> str:
        """Counts by state, for example '2 of 5 done, 1 in progress'."""
        total = len(self._items)
        if not total:
            return "empty"
        done = sum(1 for item in self._items if item["status"] == "done")
        active = sum(1 for item in self._items if item["status"] == "in_progress")
        text = f"{done} of {total} done"
        if active:
            text += f", {active} in progress"
        return text


class UpdateTodosTool(ReadOnlyTool):
    """Record or update the task list for the work in progress."""

    name = TODO_TOOL_NAME
    description = (
        "Record or update your task list for the work in progress. Use it for "
        "tasks with several steps: write the steps down before starting, then "
        "call it again as you go. Send the complete list every time; it "
        "replaces the previous one. Keep exactly one item in_progress while "
        "you work on it, and mark an item done as soon as it is finished."
    )
    args_model = UpdateTodosArgs
    # Two updates in one step must be applied in the order they were written.
    parallel_safe = False

    def __init__(self, todos: TodoList):
        self._todos = todos

    def _run(self, args: UpdateTodosArgs, context: ToolContext) -> ToolResult:
        self._todos.replace([item.model_dump() for item in args.items])
        for line in self._todos.lines():
            context.emit(line)
        return ToolResult(
            content="Task list saved:\n" + self._todos.render(),
            ok=True,
            display=self._todos.summary(),
        )


__all__ = ["TODO_TOOL_NAME", "TodoItem", "TodoList", "UpdateTodosArgs", "UpdateTodosTool"]
