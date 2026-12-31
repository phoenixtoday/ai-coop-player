"""Keyboard and mouse sent straight to a game inside gamescope.

Gamescope gives its game a display of its own. Keys sent there reach only the game, whichever
desktop window has focus, so nothing is typed anywhere else by accident.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

from ..controls import IDLE, Action, Bindings
from .base import HeldKeys
from .uinput import KEYS

BUTTONS = {"mouse_left": 1, "mouse_middle": 2, "mouse_right": 3}


def game_display(proc: Path = Path("/proc")) -> str:
    """The display of the Steam game that runs inside gamescope."""
    for path in proc.glob("[0-9]*/environ"):
        try:
            pairs = path.read_bytes().split(b"\0")
        except OSError:
            continue
        env = dict(p.split(b"=", 1) for p in pairs if b"=" in p)
        inside = b"GAMESCOPE_WAYLAND_DISPLAY" in env and env.get(b"DISPLAY")
        if inside and env.get(b"SteamAppId", b"0") != b"0":
            return env[b"DISPLAY"].decode()
    raise RuntimeError("no Steam game is running inside gamescope; see docs/STEAMOS.md")


class XTest:
    """The few calls we need from the X libraries that SteamOS comes with."""

    def __init__(self, name: str) -> None:
        pointer, number = ctypes.c_void_p, ctypes.c_int
        self._x, self._t = ctypes.CDLL("libX11.so.6"), ctypes.CDLL("libXtst.so.6")
        self._x.XOpenDisplay.restype = pointer
        self._x.XOpenDisplay.argtypes = [ctypes.c_char_p]
        for call in (self._x.XDisplayWidth, self._x.XDisplayHeight, self._x.XSync):
            call.argtypes = [pointer, number]
        self._x.XCloseDisplay.argtypes = [pointer]
        for call in (self._t.XTestFakeKeyEvent, self._t.XTestFakeButtonEvent):
            call.argtypes = [pointer, ctypes.c_uint, number, ctypes.c_ulong]
        self._t.XTestFakeMotionEvent.argtypes = [pointer, number, number, number, ctypes.c_ulong]
        self._display = self._x.XOpenDisplay(name.encode())
        if not self._display:
            raise RuntimeError(f"can't reach the game's display {name}")
        self.size = (
            self._x.XDisplayWidth(self._display, 0),
            self._x.XDisplayHeight(self._display, 0),
        )

    def key(self, code: int, down: bool) -> None:
        self._t.XTestFakeKeyEvent(self._display, code, down, 0)

    def button(self, number: int, down: bool) -> None:
        self._t.XTestFakeButtonEvent(self._display, number, down, 0)

    def move(self, x: int, y: int) -> None:
        self._t.XTestFakeMotionEvent(self._display, 0, x, y, 0)

    def flush(self) -> None:
        self._x.XSync(self._display, 0)

    def close(self) -> None:
        if self._display:
            self._x.XCloseDisplay(self._display)
            self._display = None


class GamescopeKeyboardMouse:
    def __init__(self, bindings: Bindings, x=None) -> None:
        self.bindings, self._keys = bindings, HeldKeys()
        self._x = x or XTest(game_display())

    def _send(self, name: str, down: bool) -> None:
        if name in BUTTONS:
            self._x.button(BUTTONS[name], down)
        else:
            self._x.key(KEYS[name] + 8, down)  # X numbers keys 8 higher than the kernel

    def apply(self, action: Action) -> None:
        released, pressed = self._keys.change(self.bindings.keys_for(action))
        for name in released:
            self._send(name, False)
        if action.point is not None:
            x, y = (
                round(max(0.0, min(1.0, v)) * (n - 1))
                for v, n in zip(action.point, self._x.size, strict=True)
            )
            self._x.move(x, y)
        for name in pressed:
            self._send(name, True)
        self._x.flush()

    def close(self) -> None:
        self.apply(IDLE)
        self._x.close()
