"""Real key and mouse events on a Mac, or on a Linux desktop running X11.

macOS asks for Accessibility permission for the app that runs Python.
"""

from __future__ import annotations

from ..controls import IDLE, Action, Bindings
from .base import HeldKeys

MOUSE = {"mouse_left": "left", "mouse_right": "right", "mouse_middle": "middle"}


class DesktopKeyboardMouse:
    def __init__(self, bindings: Bindings, region=None, keyboard=None, mouse=None) -> None:
        self.bindings, self._region, self._keys = bindings, region, HeldKeys()
        if keyboard is None:
            from pynput.keyboard import Controller as Keyboard
            from pynput.mouse import Controller as Mouse

            keyboard, mouse = Keyboard(), Mouse()
        self._keyboard, self._mouse = keyboard, mouse
        if self._region is None:
            import mss

            with mss.mss() as sct:
                m = sct.monitors[1]
            self._region = (m["left"], m["top"], m["width"], m["height"])

    def _send(self, name: str, down: bool) -> None:
        if name in MOUSE:
            from pynput.mouse import Button

            device, key = self._mouse, getattr(Button, MOUSE[name])
        elif len(name) == 1:
            device, key = self._keyboard, name
        else:
            from pynput.keyboard import Key

            device, key = self._keyboard, getattr(Key, name)
        (device.press if down else device.release)(key)

    def apply(self, action: Action) -> None:
        released, pressed = self._keys.change(self.bindings.keys_for(action))
        for name in released:
            self._send(name, False)
        if action.point is not None:
            left, top, width, height = self._region
            self._mouse.position = (
                int(left + action.point[0] * (width - 1)),
                int(top + action.point[1] * (height - 1)),
            )
        for name in pressed:
            self._send(name, True)

    def close(self) -> None:
        self.apply(IDLE)
