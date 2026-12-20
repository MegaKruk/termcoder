"""Cooperative cancellation shared by the agent, the tools and the UI.

A :class:`CancelToken` is a one-shot signal. The UI trips it when the user
asks to stop (the Esc key, a remote client's stop button); the agent loop and
long-running tools check it at safe points and unwind with
:class:`~termcoder.errors.TurnInterrupted`.

Work that cannot be polled, such as a model request that is still waiting for
its first token, is run through :func:`run_abandonable`. It moves the work to a
helper thread so the caller can stop waiting the moment the token trips. The
abandoned work is told to stop through the same token and winds down on its
own; its result is discarded.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TypeVar

from .errors import TurnInterrupted

T = TypeVar("T")

# How often a waiting thread wakes up. Waking periodically keeps Ctrl-C
# responsive on platforms where a blocked wait cannot be interrupted.
_WAIT_SLICE_S = 0.1


class CancelToken:
    """A one-shot, thread-safe signal with listeners.

    ``trip`` may be called from any thread. Listeners added after the token has
    tripped are invoked immediately. Each listener is invoked at most once.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tripped = False
        self._listeners: list[Callable[[], None]] = []

    @property
    def tripped(self) -> bool:
        with self._lock:
            return self._tripped

    def trip(self) -> None:
        """Fire the token, notifying all current listeners once."""
        with self._lock:
            if self._tripped:
                return
            self._tripped = True
            listeners = list(self._listeners)
            self._listeners.clear()
        for listener in listeners:
            listener()

    def add_listener(self, listener: Callable[[], None]) -> Callable[[], None]:
        """Register a listener; returns a function that removes it again.

        If the token already tripped, the listener runs immediately on the
        calling thread and the returned remover is a no-op.
        """
        with self._lock:
            if not self._tripped:
                self._listeners.append(listener)

                def remove() -> None:
                    with self._lock:
                        if listener in self._listeners:
                            self._listeners.remove(listener)

                return remove
        listener()
        return lambda: None


def run_abandonable(work: Callable[[], T], cancel: CancelToken | None) -> T:
    """Run ``work`` and return its result, unless ``cancel`` trips first.

    Without a token the work simply runs on the calling thread. With one, it
    runs on a helper thread while the caller waits for either the result or
    the token. When the token trips first, :class:`TurnInterrupted` is raised
    at once and the work is left to notice the token and finish in the
    background. An exception raised by the work is re-raised here. Ctrl-C
    while waiting trips the token, so the abandoned work stops as well.
    """
    if cancel is None:
        return work()
    if cancel.tripped:
        raise TurnInterrupted()

    outcome: dict[str, object] = {}
    finished = threading.Event()
    wake = threading.Event()

    def target() -> None:
        try:
            outcome["value"] = work()
        except BaseException as exc:  # delivered to the waiting thread
            outcome["error"] = exc
        finally:
            finished.set()
            wake.set()

    thread = threading.Thread(target=target, daemon=True, name="termcoder-work")
    remove = cancel.add_listener(wake.set)
    thread.start()
    try:
        while not wake.wait(_WAIT_SLICE_S):
            pass
    except KeyboardInterrupt:
        cancel.trip()
        raise
    finally:
        remove()

    if not finished.is_set():
        raise TurnInterrupted()
    if "error" in outcome:
        raise outcome["error"]  # type: ignore[misc]
    return outcome["value"]  # type: ignore[return-value]


__all__ = ["CancelToken", "run_abandonable"]
