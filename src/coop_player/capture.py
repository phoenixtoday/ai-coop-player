"""Screen capture. Every position in this project is a fraction of the frame (0 to 1),
so window size and Retina scaling don't matter."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Frame:
    rgb: np.ndarray  # height x width x 3, uint8
    t: float

    def small(self, width: int = 640) -> np.ndarray:
        step = max(1, self.rgb.shape[1] // width)
        return self.rgb[::step, ::step]


class ScreenCapture:
    def __init__(self, region: tuple[int, int, int, int] | None = None, monitor: int = 1) -> None:
        self._region, self._monitor, self._sct = region, monitor, None

    def grab(self) -> Frame:
        if self._sct is None:  # opened by the thread that uses it, which some systems insist on
            import mss

            self._sct = mss.mss()
            self._box = self._sct.monitors[self._monitor]
            if self._region:
                keys = ("left", "top", "width", "height")
                self._box = dict(zip(keys, self._region, strict=True))
        shot = self._sct.grab(self._box)
        bgra = np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4)
        return Frame(bgra[:, :, 2::-1].copy(), time.monotonic())


class FileCapture:
    """Serves a saved screenshot, for working on perception without the game."""

    def __init__(self, path: str | Path) -> None:
        from PIL import Image

        self._rgb = np.asarray(Image.open(path).convert("RGB"))

    def grab(self) -> Frame:
        return Frame(self._rgb, time.monotonic())
