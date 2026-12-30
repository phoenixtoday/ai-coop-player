from __future__ import annotations

import threading
import time
from typing import Protocol

from ..controls import IDLE, Action


class Output(Protocol):
    def apply(self, action: Action) -> None: ...

    def close(self) -> None: ...


class RecordingOutput:
    """Presses nothing. Used for dry runs and tests."""

    def __init__(self) -> None:
        self.current = IDLE

    def apply(self, action: Action) -> None:
        self.current = action

    def close(self) -> None:
        pass


class SafeOutput:
    """Lets go of everything if the agent stalls, stops or crashes."""

    def __init__(self, inner: Output, timeout: float = 0.6) -> None:
        self.inner, self.timeout = inner, timeout
        self._last = time.monotonic()
        self._idle = True
        self._stop = threading.Event()
        # Held for the whole of a press or a release, so a stale release can't undo a new press.
        self._lock = threading.Lock()
        self.watchdog_releases = 0
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        while not self._stop.wait(self.timeout / 4):
            with self._lock:
                if not self._idle and time.monotonic() - self._last > self.timeout:
                    self.inner.apply(IDLE)
                    self._idle = True
                    self.watchdog_releases += 1

    def apply(self, action: Action) -> None:
        with self._lock:
            if self._stop.is_set():
                return
            self._last = time.monotonic()
            self._idle = action == IDLE
            self.inner.apply(action)

    def release_all(self) -> None:
        self.apply(IDLE)

    def close(self) -> None:
        if self._stop.is_set():
            return
        self.release_all()
        self._stop.set()
        self.inner.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class HeldKeys:
    """Works out which keys changed, so each one is pressed and released once."""

    def __init__(self) -> None:
        self.held: set[str] = set()

    def change(self, want: set[str]) -> tuple[list[str], list[str]]:
        released, pressed = sorted(self.held - want), sorted(want - self.held)
        self.held = set(want)
        return released, pressed
