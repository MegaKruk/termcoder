"""Keyboard handling while a turn is running.

Between turns the terminal belongs to the input prompt. During a turn nothing
reads the keyboard, so a turn could only be stopped with Ctrl-C and anything
typed was lost or echoed into the output. :class:`TurnKeys` reads the keyboard
for the length of a turn instead:

* Esc (or Ctrl-C) asks for the turn to be stopped.
* Text typed and finished with Enter is queued as a message to send once the
  turn ends.
* Text typed but not finished is handed back, so it can be placed in the next
  input prompt for the user to complete.

Keys are read with prompt_toolkit's input layer, the same code the prompt
itself uses, so key decoding is identical on Linux, macOS and Windows. The
reader runs on its own thread with a private event loop. It must not compete
with a prompt for the keyboard, so anything that opens a prompt during a turn
(an approval question) wraps it in :meth:`TurnKeys.suspended`.

Typed text is not echoed while a turn runs, because it would be mixed into the
model's streamed output. The user is told when a line has been queued.

If the keyboard cannot be read this way (input is not a terminal, or the
platform refuses), the watcher stays off and the session works as before.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Callable, Iterator

from prompt_toolkit.keys import Keys

# How long to wait after a lone Esc byte before deciding it was the Esc key
# and not the start of an escape sequence such as an arrow key.
_ESCAPE_FLUSH_S = 0.1
_START_TIMEOUT_S = 2.0
_STOP_TIMEOUT_S = 2.0

_SUBMIT_KEYS = {Keys.ControlM, Keys.ControlJ}
_INTERRUPT_KEYS = {Keys.Escape, Keys.ControlC}
_ERASE_KEYS = {Keys.ControlH, Keys.Backspace}


class TypedText:
    """Turns key presses into queued lines and an unfinished remainder.

    Kept free of any terminal or thread code so the editing rules can be
    tested directly. Safe to call from the reader thread while another thread
    collects the results.
    """

    def __init__(self, initial: str = "") -> None:
        # ``initial`` is text already typed before this turn began, which
        # further typing continues.
        self._lock = threading.Lock()
        self._buffer: list[str] = list(initial)
        self._lines: list[str] = []

    def feed(self, key: object, data: str) -> str | None:
        """Apply one key press.

        Returns "interrupt" for a stop key, "line" when a line was queued,
        and None otherwise.
        """
        if key in _INTERRUPT_KEYS:
            return "interrupt"
        with self._lock:
            if key in _SUBMIT_KEYS:
                line = "".join(self._buffer).strip()
                self._buffer.clear()
                if not line:
                    return None
                self._lines.append(line)
                return "line"
            if key in _ERASE_KEYS:
                if self._buffer:
                    self._buffer.pop()
                return None
            if key == Keys.ControlU:
                self._buffer.clear()
                return None
            if key == Keys.BracketedPaste:
                self._buffer.extend(" ".join(data.split()))
                return None
            if isinstance(key, Keys):
                # Arrow keys, function keys and other controls are ignored.
                return None
            if isinstance(data, str) and data.isprintable():
                self._buffer.extend(data)
            return None

    def last_line(self) -> str:
        with self._lock:
            return self._lines[-1] if self._lines else ""

    def take_lines(self) -> list[str]:
        """Remove and return the lines queued so far."""
        with self._lock:
            lines, self._lines = self._lines, []
            return lines

    def take_unfinished(self) -> str:
        """Remove and return text typed but not finished with Enter."""
        with self._lock:
            text = "".join(self._buffer)
            self._buffer.clear()
            return text


class TurnKeys:
    """Reads the keyboard on a background thread while a turn runs."""

    def __init__(
        self,
        on_interrupt: Callable[[], None],
        on_line: Callable[[str], None] | None = None,
        input_factory: Callable[[], object] | None = None,
        initial_text: str = "",
    ):
        self._on_interrupt = on_interrupt
        self._on_line = on_line
        self._input_factory = input_factory or _default_input
        self.typed = TypedText(initial_text)
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event: asyncio.Event | None = None
        self._ready = threading.Event()
        self._active = False

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def start(self) -> bool:
        """Begin reading keys. Returns False when the keyboard is unavailable."""
        with self._lock:
            self._active = True
            return self._start_reader()

    def stop(self) -> None:
        """Stop reading keys and give the terminal back."""
        with self._lock:
            self._active = False
            self._stop_reader()

    @contextlib.contextmanager
    def suspended(self) -> Iterator[None]:
        """Release the keyboard for the length of the block.

        Used around prompts that open during a turn. Reading resumes
        afterwards only if the watcher has not been stopped meanwhile.
        """
        with self._lock:
            was_running = self.running
            self._stop_reader()
        try:
            yield
        finally:
            with self._lock:
                if was_running and self._active:
                    self._start_reader()

    # The reader thread

    def _start_reader(self) -> bool:
        if self.running:
            return True
        self._ready.clear()
        self._loop = None
        self._stop_event = None
        thread = threading.Thread(
            target=self._run, daemon=True, name="termcoder-turn-keys"
        )
        self._thread = thread
        thread.start()
        self._ready.wait(_START_TIMEOUT_S)
        return self._stop_event is not None and thread.is_alive()

    def _stop_reader(self) -> None:
        thread, self._thread = self._thread, None
        if thread is None:
            return
        loop, stop_event = self._loop, self._stop_event
        if loop is not None and stop_event is not None:
            try:
                loop.call_soon_threadsafe(stop_event.set)
            except RuntimeError:
                # The reader's loop has already closed.
                pass
        thread.join(_STOP_TIMEOUT_S)

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(self._read(loop))
        except Exception:
            # The keyboard cannot be read here. The session carries on
            # without the watcher; Ctrl-C still stops a turn.
            pass
        finally:
            self._ready.set()
            loop.close()

    async def _read(self, loop: asyncio.AbstractEventLoop) -> None:
        source = self._input_factory()
        stop_event = asyncio.Event()
        flush_handle: asyncio.TimerHandle | None = None

        def flush() -> None:
            self._handle(source.flush_keys())

        def keys_ready() -> None:
            nonlocal flush_handle
            self._handle(source.read_keys())
            if flush_handle is not None:
                flush_handle.cancel()
            flush_handle = loop.call_later(_ESCAPE_FLUSH_S, flush)

        try:
            with source.raw_mode(), source.attach(keys_ready):
                self._loop = loop
                self._stop_event = stop_event
                self._ready.set()
                await stop_event.wait()
        finally:
            if flush_handle is not None:
                flush_handle.cancel()

    def _handle(self, key_presses) -> None:
        for press in key_presses:
            outcome = self.typed.feed(press.key, press.data)
            if outcome == "interrupt":
                self._safely(self._on_interrupt)
            elif outcome == "line" and self._on_line is not None:
                line = self.typed.last_line()
                self._safely(lambda: self._on_line(line))

    @staticmethod
    def _safely(callback: Callable[[], None]) -> None:
        try:
            callback()
        except Exception:
            # A failing callback must not end key reading.
            pass


def _default_input():
    from prompt_toolkit.input import create_input

    return create_input()


__all__ = ["TurnKeys", "TypedText"]
