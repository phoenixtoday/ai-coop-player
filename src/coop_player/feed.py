"""A live video feed from the game. Everyone always gets the newest picture.

One thread keeps reading pictures and remembers the last few seconds. The reflexes take the
newest one 20 times a second. The model takes a short clip whenever it's ready for the next one,
so pictures never queue up behind a slow model.
"""

from __future__ import annotations

import threading
import time
from collections import deque

from .capture import Frame


class FeedStalled(RuntimeError):
    """No new picture has come for a while, so what we have can't be trusted."""


class Feed:
    def __init__(self, capture, fps: float = 20.0, keep: float = 4.0, max_age: float = 0.5,
                 threaded: bool = True, clock=time.monotonic) -> None:  # fmt: skip
        self.capture, self.period = capture, 1.0 / fps
        self.keep, self.max_age, self.clock = keep, max_age, clock
        self.threaded = threaded
        self.error = ""
        self._frames: deque[Frame] = deque()
        self._new = threading.Condition()
        self._stop = threading.Event()
        if threaded:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while not self._stop.is_set():
            start = time.monotonic()
            try:
                self._pull()
                self.error = ""
            except Exception as exc:  # keep trying: a game restart shouldn't end the session
                self.error = str(exc)
                self._stop.wait(0.5)
            self._stop.wait(max(0.0, self.period - (time.monotonic() - start)))

    def _pull(self) -> None:
        frame = self.capture.grab()
        with self._new:
            if self._frames and frame.t <= self._frames[-1].t:
                return  # the same picture again
            self._frames.append(frame)
            while frame.t - self._frames[0].t > self.keep:
                self._frames.popleft()
            self._new.notify_all()

    def grab(self, wait: float | None = None) -> Frame:
        """The newest picture. Raises FeedStalled rather than hand out an old one."""
        if not self.threaded:
            self._pull()
            return self._frames[-1]
        with self._new:
            self._new.wait_for(lambda: self.age() <= self.max_age, wait or self.max_age)
            if self.age() > self.max_age:
                raise FeedStalled(self.error or "the picture has stopped")
            return self._frames[-1]

    def age(self) -> float:
        """How old the newest picture is, in seconds."""
        return self.clock() - self._frames[-1].t if self._frames else float("inf")

    def clip(self, count: int, gap: float) -> list[Frame]:
        """The newest picture and earlier ones about `gap` seconds apart, oldest first."""
        with self._new:
            frames = list(self._frames)
        out = frames[-1:]
        for frame in reversed(frames[:-1]):
            if len(out) == count:
                break
            if out[-1].t - frame.t >= gap * 0.9:
                out.append(frame)
        return out[::-1]

    def since(self, t: float) -> list[Frame]:
        with self._new:
            return [f for f in self._frames if f.t > t]

    def rate(self) -> float:
        """Pictures a second, over what we remember."""
        with self._new:
            if len(self._frames) < 2:
                return 0.0
            return (len(self._frames) - 1) / (self._frames[-1].t - self._frames[0].t)

    def close(self) -> None:
        self._stop.set()
        if hasattr(self.capture, "close"):
            self.capture.close()
