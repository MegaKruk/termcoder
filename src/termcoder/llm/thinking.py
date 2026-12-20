"""Separate a model's inline reasoning from its visible answer.

Some models do not use a dedicated reasoning field; instead they wrap their
private thinking in tags inside the normal content stream. This module splits
such a stream into two channels: the visible answer and the hidden reasoning.

Several tag styles are in use. ``<think>`` is by far the most common (Qwen,
DeepSeek and many fine-tunes) and is recognized anywhere in the output.
``<thinking>``, ``<reasoning>`` and Mistral's ``[THINK]`` are recognized only
at the very start of a message, before any visible text. That restriction
matters for a coding assistant: those strings are ordinary enough to appear in
an answer about XML or prompts, and an answer must not lose text because it
mentioned a tag.

The filter is stateful because tags can be split across streaming chunk
boundaries. Feed it text as it arrives; it returns the visible and thinking
fragments recognized so far and buffers only the shortest tail that might be
the start of a tag, so visible text is released as promptly as possible.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class _TagPair:
    open: str
    close: str
    # False: only recognized before any visible text has been produced.
    anywhere: bool = False


_TAGS = (
    _TagPair("<think>", "</think>", anywhere=True),
    _TagPair("<thinking>", "</thinking>"),
    _TagPair("<reasoning>", "</reasoning>"),
    _TagPair("[THINK]", "[/THINK]"),
)


class ThinkingFilter:
    """Route inline reasoning sections to a reasoning channel, the rest to output.

    Usage: call :meth:`feed` for each streamed fragment, then :meth:`flush`
    once the stream ends to release any trailing buffered text.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._current: _TagPair | None = None
        self._seen_visible = False

    def feed(self, text: str) -> tuple[str, str]:
        """Consume a fragment and return its (visible, thinking) parts.

        Any suffix that might be the start of a tag is held back until enough
        characters arrive to decide, so a tag split across chunks is handled
        correctly.
        """
        self._buffer += text
        return self._drain(final=False)

    def flush(self) -> tuple[str, str]:
        """Release any buffered text once the stream is complete."""
        return self._drain(final=True)

    def _candidate_tags(self) -> tuple[_TagPair, ...]:
        """The opening tags that may start a reasoning section right now."""
        if self._seen_visible:
            return tuple(tag for tag in _TAGS if tag.anywhere)
        return _TAGS

    def _drain(self, final: bool) -> tuple[str, str]:
        """Emit every unambiguous fragment from the buffer.

        When ``final`` is true no tail is withheld, since no more text will
        arrive to complete a partial tag.
        """
        visible_parts: list[str] = []
        thinking_parts: list[str] = []
        while self._buffer:
            if self._current is not None:
                markers = (self._current.close,)
                index = self._buffer.find(self._current.close)
                found = self._current if index != -1 else None
            else:
                found, index, markers = self._find_opening()
            if found is not None:
                self._emit(self._buffer[:index], visible_parts, thinking_parts)
                marker = found.close if self._current is not None else found.open
                self._buffer = self._buffer[index + len(marker) :]
                self._current = None if self._current is not None else found
                continue
            keep = 0 if final else self._partial_tail_len(markers)
            cut = len(self._buffer) - keep
            if cut > 0:
                self._emit(self._buffer[:cut], visible_parts, thinking_parts)
                self._buffer = self._buffer[cut:]
            break
        return "".join(visible_parts), "".join(thinking_parts)

    def _find_opening(self) -> tuple[_TagPair | None, int, tuple[str, ...]]:
        """Locate the earliest opening tag that is valid at its position.

        Returns the tag (or None), its index, and the markers whose partial
        prefixes must be withheld at the end of the buffer.
        """
        candidates = self._candidate_tags()
        best: _TagPair | None = None
        best_index = -1
        for tag in candidates:
            index = self._buffer.find(tag.open)
            if index == -1:
                continue
            if not tag.anywhere and self._buffer[:index].strip():
                # Visible text precedes it, so this is not a leading tag.
                continue
            if best is None or index < best_index:
                best, best_index = tag, index
        return best, best_index, tuple(tag.open for tag in candidates)

    def _partial_tail_len(self, markers: tuple[str, ...]) -> int:
        """Length of the buffer suffix that could still grow into a marker."""
        longest = max(len(marker) for marker in markers)
        limit = min(len(self._buffer), longest - 1)
        for size in range(limit, 0, -1):
            tail = self._buffer[-size:]
            if any(marker.startswith(tail) for marker in markers):
                return size
        return 0

    def _emit(
        self, text: str, visible_parts: list[str], thinking_parts: list[str]
    ) -> None:
        """Append ``text`` to the channel selected by the current state."""
        if not text:
            return
        if self._current is not None:
            thinking_parts.append(text)
        else:
            visible_parts.append(text)
            if text.strip():
                self._seen_visible = True


def split_thinking(text: str) -> tuple[str, str]:
    """Split complete text into its (visible, thinking) parts."""
    thinking_filter = ThinkingFilter()
    visible, thinking = thinking_filter.feed(text)
    more_visible, more_thinking = thinking_filter.flush()
    return visible + more_visible, thinking + more_thinking


def strip_thinking(text: str) -> str:
    """Return ``text`` with its inline reasoning sections removed.

    Used when persisting an assistant message so stored history never contains
    the model's private reasoning. An unterminated section drops the remainder.
    """
    return split_thinking(text)[0]


def has_thinking_markup(text: str) -> bool:
    """Cheap check for whether ``text`` may contain an inline reasoning tag."""
    return any(tag.open in text for tag in _TAGS)


__all__ = ["ThinkingFilter", "has_thinking_markup", "split_thinking", "strip_thinking"]
