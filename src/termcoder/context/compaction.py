"""Conversation context management and compaction.

A long session eventually fills the model's context window. This module keeps
the working context within budget by summarizing older turns into a compact
summary and keeping only the most recent turns verbatim. The full transcript is
never altered on disk; the summary lives in the session metadata, so nothing is
lost and resuming a session still has the complete record.

Compaction always cuts on turn boundaries (a turn starts with a user message),
which guarantees that an assistant message carrying tool calls is never
separated from its tool-result messages.

A cheaper step runs before compaction: clearing old tool results. Tool output
(file contents, command output, search hits) is most of what fills a context,
and it is rarely needed again once the model has acted on it. When the context
passes a lower threshold, the results of tool calls in all but the most recent
turns are replaced, in what the model is sent, by a short placeholder. The
calls themselves and everything the model and the user said stay in place.
Clearing moves forward only when the threshold is passed again, so the
conversation prefix stays stable in between and provider prompt caches keep
working. Like compaction, it never alters the transcript on disk.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import ProviderError
from ..sessions.store import Session
from .tokens import TokenCounter

# Rough allowance for the system prompt, which is not stored in the transcript.
_SYSTEM_PROMPT_TOKEN_ESTIMATE = 500

_SUMMARY_SYSTEM_PROMPT = (
    "You write concise, factual summaries of an in-progress software "
    "engineering session between a user and a coding assistant. Capture the "
    "user's goals, decisions made, files created or changed and how, important "
    "facts discovered, and any open tasks. Prefer specifics over generalities. "
    "Do not invent details. Write plain prose with no preamble."
)


# Tool results shorter than this are left alone: clearing them saves nothing.
_MIN_CLEARABLE_CHARS = 400

# Results of these tools are never cleared. The task list is small and the
# model needs its latest state.
_NEVER_CLEARED_TOOLS = frozenset({"update_todos"})

# How many saved outputs from summarized turns are listed for the model.
_MAX_LISTED_OUTPUTS = 20


@dataclass
class ClearingResult:
    """A record of one round of clearing old tool results."""

    cleared_results: int
    before_tokens: int
    after_tokens: int


@dataclass
class CompactionResult:
    """A record of one compaction, for reporting to the user."""

    summarized_turns: int
    before_tokens: int
    after_tokens: int


def _is_turn_start(message: dict) -> bool:
    return message.get("role") == "user"


def _tool_names_by_call_id(messages: list[dict]) -> dict[str, str]:
    """Map each tool call id to the name of the tool that was called."""
    names: dict[str, str] = {}
    for message in messages:
        for call in message.get("tool_calls") or []:
            names[call.get("id", "")] = call.get("function", {}).get("name", "")
    return names


def _is_clearable(message: dict, names: dict[str, str]) -> bool:
    """Whether a message is a tool result worth replacing with a placeholder."""
    if message.get("role") != "tool":
        return False
    content = message.get("content")
    if not isinstance(content, str) or len(content) < _MIN_CLEARABLE_CHARS:
        return False
    return names.get(message.get("tool_call_id", ""), "") not in _NEVER_CLEARED_TOOLS


def _cleared_placeholder(message: dict, saved_path: str | None) -> str:
    """The text shown to the model in place of a cleared tool result."""
    size = len(message.get("content") or "")
    text = (
        f"[This tool result ({size:,} characters) was cleared to save context "
        "space."
    )
    if saved_path:
        text += (
            f" The complete output is saved in the file {saved_path}; read the "
            "part you need with read_file and a line range.]"
        )
    else:
        text += " Call the tool again if you need it.]"
    return text


def _render_transcript(messages: list[dict]) -> str:
    """Render messages as readable text for the summarization request."""
    lines: list[str] = []
    for message in messages:
        role = message.get("role", "unknown")
        content = (message.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            name = function.get("name", "")
            arguments = function.get("arguments", "")
            lines.append(f"assistant called tool {name} with {arguments}")
    return "\n".join(lines)


class ContextManager:
    """Builds the working context and compacts it when it grows too large.

    The manager owns its summarizer client. That keeps the call sites simple
    and lets the summarizer be a different, cheaper model than the active one:
    the summarization request carries the whole region being folded away, so it
    is the largest single prompt termcoder ever sends. With no summarizer the
    manager still tracks sizes but cannot compact.
    """

    def __init__(
        self,
        auto_compact: bool,
        compact_threshold: float,
        keep_recent_turns: int,
        context_window: int | None,
        summarizer=None,
        token_counter: TokenCounter | None = None,
        system_prompt_tokens: int | None = None,
        clear_tool_results: bool = False,
        clear_threshold: float = 0.6,
        clear_after_turns: int = 3,
    ):
        self._clear_tool_results = clear_tool_results
        self._clear_threshold = clear_threshold
        self._clear_after_turns = max(1, clear_after_turns)
        self._auto_compact = auto_compact
        self._threshold = compact_threshold
        self._keep_recent_turns = max(1, keep_recent_turns)
        self._context_window = context_window
        self._summarizer = summarizer
        self._tokens = token_counter or TokenCounter()
        self._system_prompt_tokens = system_prompt_tokens
        self._compaction_error: str | None = None
        self._error_reported = False

    def summary_text(self, session: Session) -> str | None:
        """Return the stored summary for the session, if any."""
        return session.meta.summary

    def tail_messages(self, session: Session) -> list[dict]:
        """Return the messages not covered by the summary, as the model sees them.

        They are verbatim except for old tool results that have been cleared.
        """
        start = session.meta.summary_through
        return self._with_cleared_results(session, session.messages[start:], start)

    # Clearing old tool results

    @property
    def clears_tool_results(self) -> bool:
        return self._clear_tool_results

    def set_clear_tool_results(self, enabled: bool) -> None:
        """Switch clearing on or off for the rest of the session.

        Switching it off leaves results that were already cleared as they
        are, so what the model sees does not change behind its back.
        """
        self._clear_tool_results = bool(enabled)

    @property
    def clear_after_turns(self) -> int:
        return self._clear_after_turns

    def maybe_clear(self, session: Session) -> ClearingResult | None:
        """Clear tool results of older turns when the context is filling up.

        Does nothing while the context is under the clearing threshold, when
        there are not more turns than are always kept, or when the older turns
        hold nothing worth clearing.
        """
        if not self._clear_tool_results or not self._context_window:
            return None
        before = self.estimate_tokens(session)
        if before <= int(self._context_window * self._clear_threshold):
            return None
        start = session.meta.summary_through
        pending = session.messages[start:]
        turn_starts = [i for i, message in enumerate(pending) if _is_turn_start(message)]
        if len(turn_starts) <= self._clear_after_turns:
            return None
        through = start + turn_starts[-self._clear_after_turns]
        previous = max(session.meta.cleared_through, start)
        if through <= previous:
            return None
        names = _tool_names_by_call_id(pending)
        newly_cleared = sum(
            1
            for message in pending[previous - start : through - start]
            if _is_clearable(message, names)
        )
        if not newly_cleared:
            return None
        session.set_cleared_through(through)
        return ClearingResult(
            cleared_results=newly_cleared,
            before_tokens=before,
            after_tokens=self.estimate_tokens(session),
        )

    def _with_cleared_results(
        self, session: Session, messages: list[dict], offset: int
    ) -> list[dict]:
        """Replace cleared tool results with placeholders, leaving the rest."""
        through = session.meta.cleared_through
        if through <= offset:
            return messages
        names = _tool_names_by_call_id(messages)
        saved = {
            entry.get("message_index"): entry.get("path")
            for entry in session.meta.saved_outputs
        }
        shown: list[dict] = []
        for position, message in enumerate(messages):
            index = offset + position
            if index < through and _is_clearable(message, names):
                message = {
                    **message,
                    "content": _cleared_placeholder(message, saved.get(index)),
                }
            shown.append(message)
        return shown

    def saved_outputs_text(self, session: Session) -> str | None:
        """List saved output files whose tool results are no longer in context.

        Once the turn that produced a saved file has been summarized, nothing
        in the conversation mentions the file any more. This list is added to
        the system message so the model can still find it.
        """
        through = session.meta.summary_through
        gone = [
            entry
            for entry in session.meta.saved_outputs
            if int(entry.get("message_index", 0)) < through
        ]
        if not gone:
            return None
        lines = [
            "Long tool outputs from earlier in this session were saved to these "
            "files. Read the part you need with read_file and a line range:"
        ]
        for entry in gone[-_MAX_LISTED_OUTPUTS:]:
            about = entry.get("about") or entry.get("tool", "")
            lines.append(
                f"- {entry.get('path')} ({entry.get('lines', '?')} lines): "
                f"{entry.get('tool', 'tool')} {about}".rstrip()
            )
        return "\n".join(lines)

    def estimate_tokens(self, session: Session) -> int:
        """Estimate the token size of the current working context."""
        if self._system_prompt_tokens is not None:
            total = self._system_prompt_tokens
        else:
            total = _SYSTEM_PROMPT_TOKEN_ESTIMATE
        summary = session.meta.summary
        if summary:
            total += self._tokens.count_text(summary)
        total += self._tokens.count_messages(self.tail_messages(session))
        return total

    def maybe_compact(self, session: Session) -> CompactionResult | None:
        """Compact automatically if enabled and the budget is exceeded."""
        if not self._auto_compact or not self._context_window:
            return None
        budget = int(self._context_window * self._threshold)
        if self.estimate_tokens(session) <= budget:
            return None
        try:
            result = self._compact(session, instructions=None)
        except ProviderError as exc:
            # The turn goes on without compaction, but the failure is kept so
            # the user can be told once instead of it passing unnoticed.
            if not self._error_reported:
                self._compaction_error = str(exc)
            return None
        self._error_reported = False
        return result

    def take_compaction_error(self) -> str | None:
        """Return a failed automatic compaction's error, once per failure streak."""
        problem, self._compaction_error = self._compaction_error, None
        if problem:
            self._error_reported = True
        return problem

    def force_compact(
        self, session: Session, instructions: str | None = None
    ) -> CompactionResult | None:
        """Compact on demand, regardless of the current size.

        Unlike the automatic path, provider errors are allowed to propagate so
        the caller can report that a manual compaction failed.
        """
        return self._compact(session, instructions=instructions)

    def _compact(
        self, session: Session, instructions: str | None
    ) -> CompactionResult | None:
        if self._summarizer is None:
            return None
        messages = session.messages
        start = session.meta.summary_through
        pending = messages[start:]
        cut = self._cut_index(pending)
        if cut <= 0:
            return None

        # Summarize what the model was seeing: results already cleared stay
        # cleared, which keeps the summary request small.
        to_summarize = self._with_cleared_results(session, pending[:cut], start)
        before_tokens = self.estimate_tokens(session)
        summary = self._summarize(session.meta.summary, to_summarize, instructions)
        if not summary:
            return None

        session.set_summary(summary, start + cut)
        after_tokens = self.estimate_tokens(session)
        summarized_turns = sum(1 for message in to_summarize if _is_turn_start(message))
        return CompactionResult(
            summarized_turns=summarized_turns,
            before_tokens=before_tokens,
            after_tokens=after_tokens,
        )

    def _cut_index(self, pending: list[dict]) -> int:
        """Index in ``pending`` up to which messages should be summarized.

        Keeps the last ``keep_recent_turns`` turns verbatim. Returns 0 when
        there are not enough older turns to compact.
        """
        turn_starts = [i for i, message in enumerate(pending) if _is_turn_start(message)]
        if len(turn_starts) <= self._keep_recent_turns:
            return 0
        return turn_starts[-self._keep_recent_turns]

    def _summarize(
        self,
        previous_summary: str | None,
        messages: list[dict],
        instructions: str | None,
    ) -> str:
        parts: list[str] = []
        if previous_summary:
            parts.append("Summary so far:\n" + previous_summary)
        parts.append("New conversation to fold into the summary:\n" + _render_transcript(messages))
        if instructions:
            parts.append("Pay particular attention to: " + instructions)
        parts.append("Write the updated summary.")
        request = [
            {"role": "system", "content": _SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(parts)},
        ]
        result = self._summarizer.complete(request, tools=None, on_text=None)
        return (result.message.content or "").strip()
