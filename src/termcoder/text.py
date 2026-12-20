"""Small text helpers shared by the tools and the terminal UI."""

from __future__ import annotations


def trim_output(text: str, head_chars: int, tail_chars: int) -> str:
    """Keep the first and last parts of long output, eliding the middle.

    A limit of 0 on one side keeps only the other side; 0 on both keeps
    everything. The elision marker says how much was left out, so it is clear
    the output was cut and by how much. Keeping the end matters as much as the
    start: build and test failures are usually reported in the last lines.
    """
    text = text.rstrip()
    budget = head_chars + tail_chars
    if budget <= 0 or len(text) <= budget:
        return text
    hidden = len(text) - budget
    parts = []
    if head_chars:
        parts.append(text[:head_chars].rstrip("\n"))
    parts.append(f"... [{hidden:,} characters hidden] ...")
    if tail_chars:
        parts.append(text[-tail_chars:].lstrip("\n"))
    return "\n".join(parts)


def shorten(text: str, limit: int) -> str:
    """Flatten text to one line and cut it to ``limit`` characters."""
    flattened = " ".join(text.split())
    if len(flattened) <= limit:
        return flattened
    return flattened[: max(0, limit - 3)] + "..."


__all__ = ["shorten", "trim_output"]
