"""Chat message helpers.

Messages use the OpenAI chat format because LiteLLM normalizes every provider
to it. Keeping messages as plain dictionaries means they can be written to disk
and replayed into the model without any custom serialization.
"""

from __future__ import annotations

from typing import Any


def system_message(content: str) -> dict:
    """Build a system message."""
    return {"role": "system", "content": content}


def user_message(content: str) -> dict:
    """Build a user message."""
    return {"role": "user", "content": content}


def tool_message(tool_call_id: str, content: str) -> dict:
    """Build a tool-result message tied to a specific tool call."""
    return {"role": "tool", "tool_call_id": tool_call_id, "content": content}


# Fields that carry a model's reasoning on an assistant message. They are
# kept only while the turn that produced them is still running.
REASONING_KEYS = ("reasoning_content", "thinking_blocks")


def _plain(value: Any) -> Any:
    """Convert provider objects (pydantic models) into plain JSON data."""
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def assistant_message_to_dict(
    message: Any, reasoning_fields: tuple[str, ...] = ()
) -> dict:
    """Convert a LiteLLM assistant message object into a storable dict.

    Preserves any tool calls in OpenAI format so the message can be replayed in
    a later request, which is required for multi-step tool use. Any
    ``reasoning_fields`` named are kept on the message too, for providers that
    need their reasoning sent back while a tool loop is in progress.
    """
    data: dict = {"role": "assistant", "content": message.content or ""}
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        data["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
            for call in tool_calls
        ]
    for key in reasoning_fields:
        value = getattr(message, key, None)
        if value:
            data[key] = _plain(value)
    return data


def without_stale_reasoning(messages: list[dict]) -> list[dict]:
    """Drop reasoning from every turn except the one still in progress.

    Reasoning has to travel with the assistant messages of the current turn's
    tool loop, but once the user has sent the next message it is only dead
    weight in the context. The current turn is everything after the last user
    message. The input list is returned unchanged when there is nothing to
    drop.
    """
    last_user = max(
        (index for index, message in enumerate(messages) if message.get("role") == "user"),
        default=-1,
    )
    cleaned: list[dict] = []
    changed = False
    for index, message in enumerate(messages):
        if index < last_user and any(key in message for key in REASONING_KEYS):
            message = {k: v for k, v in message.items() if k not in REASONING_KEYS}
            changed = True
        cleaned.append(message)
    return cleaned if changed else messages


_INTERRUPTED_RESULT = (
    "This tool call did not finish: the turn was interrupted before a result "
    "was recorded. Do not assume it ran."
)


def close_open_tool_calls(messages: list[dict]) -> list[dict]:
    """Return messages where every assistant tool call has a tool result.

    Providers reject a conversation in which an assistant message requests a
    tool call that no later tool message answers. That state arises when a
    turn is interrupted (Ctrl-C, a crash) between the request and the result,
    and it would otherwise make the session unusable from then on. Missing
    results are filled in with a note saying the call did not finish. The
    input list is returned unchanged when nothing is missing.
    """
    repaired: list[dict] = []
    changed = False
    index = 0
    while index < len(messages):
        message = messages[index]
        repaired.append(message)
        index += 1
        calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not calls:
            continue
        answered: set[str] = set()
        while index < len(messages) and messages[index].get("role") == "tool":
            answered.add(messages[index].get("tool_call_id", ""))
            repaired.append(messages[index])
            index += 1
        for call in calls:
            if call.get("id") not in answered:
                repaired.append(tool_message(call.get("id", ""), _INTERRUPTED_RESULT))
                changed = True
    return repaired if changed else messages
