"""Virtual controller, keyboard and mouse for SteamOS and Linux.

Talks to the kernel's /dev/uinput directly, in plain Python, because SteamOS has no compiler
to build the usual packages. Steam's own device rules give the logged-in user access to it.
"""

from __future__ import annotations

import fcntl
import os
import struct

from ..controls import IDLE, Action, Bindings
from .base import HeldKeys

# From linux/uinput.h and linux/input-event-codes.h; tests check them against a C compiler.
UI_DEV_CREATE, UI_DEV_DESTROY = 0x5501, 0x5502
UI_DEV_SETUP, UI_ABS_SETUP = 0x405C5503, 0x401C5504
UI_SET_EVBIT, UI_SET_KEYBIT, UI_SET_ABSBIT = 0x40045564, 0x40045565, 0x40045567
UI_SET_PROPBIT = 0x4004556E
EV_SYN, EV_KEY, EV_ABS = 0, 1, 3
ABS_X, ABS_Y, ABS_Z, ABS_RX, ABS_RY, ABS_RZ = 0, 1, 2, 3, 4, 5
BUS_USB = 3
INPUT_PROP_POINTER = 0

PAD_BUTTONS = {
    "A": 0x130, "B": 0x131, "X": 0x133, "Y": 0x134, "LB": 0x136, "RB": 0x137,
    "BACK": 0x13A, "START": 0x13B, "GUIDE": 0x13C, "LS": 0x13D, "RS": 0x13E,
}  # fmt: skip
PAD_TRIGGERS = {"LT": ABS_Z, "RT": ABS_RZ}

KEYS = {
    "esc": 1, "backspace": 14, "tab": 15, "enter": 28, "ctrl": 29, "ctrl_l": 29, "shift": 42,
    "shift_l": 42, "shift_r": 54, "alt": 56, "alt_l": 56, "space": 57, "ctrl_r": 97,
    "alt_r": 100, "up": 103, "left": 105, "right": 106, "down": 108,
    **dict(zip("1234567890", range(2, 12), strict=True)),
    **dict(zip("qwertyuiop", range(16, 26), strict=True)),
    **dict(zip("asdfghjkl", range(30, 39), strict=True)),
    **dict(zip("zxcvbnm", range(44, 51), strict=True)),
}  # fmt: skip
MOUSE_BUTTONS = {"mouse_left": 0x110, "mouse_right": 0x111, "mouse_middle": 0x112}


class Device:
    """One virtual device. `axes` maps an axis code to its (lowest, highest) value."""

    def __init__(self, name, vendor, product, keys, axes=None, pointer=False, path="/dev/uinput"):
        try:
            self._fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as exc:
            raise RuntimeError(
                f"can't open {path} ({exc.strerror}). On SteamOS, run this as the logged-in "
                "user, with Steam running. See docs/STEAMOS.md."
            ) from exc
        self._ioctl(UI_SET_EVBIT, EV_KEY)
        for code in keys:
            self._ioctl(UI_SET_KEYBIT, code)
        if axes:
            self._ioctl(UI_SET_EVBIT, EV_ABS)
            for code, (low, high) in axes.items():
                self._ioctl(UI_SET_ABSBIT, code)
                self._ioctl(UI_ABS_SETUP, struct.pack("Hxx6i", code, 0, low, high, 0, 0, 0))
        if pointer:
            self._ioctl(UI_SET_PROPBIT, INPUT_PROP_POINTER)
        setup = struct.pack("HHHH80sI", BUS_USB, vendor, product, 0x110, name.encode()[:79], 0)
        self._ioctl(UI_DEV_SETUP, setup)
        self._ioctl(UI_DEV_CREATE)

    def _ioctl(self, request: int, arg=0) -> None:
        fcntl.ioctl(self._fd, request, arg)

    def send(self, events: list[tuple[int, int, int]]) -> None:
        if events:
            events = [*events, (EV_SYN, 0, 0)]
            os.write(self._fd, b"".join(struct.pack("llHHi", 0, 0, *e) for e in events))

    def close(self) -> None:
        if self._fd is not None:
            self._ioctl(UI_DEV_DESTROY)
            os.close(self._fd)
            self._fd = None


class UInputGamepad:
    """Looks like a wired Xbox 360 controller, the one every game knows.

    Proton hides those and has Steam pass them on, which fails in Desktop Mode. With `own_name`
    it's a controller Proton doesn't know, and the game reads it directly.
    """

    def __init__(self, bindings: Bindings, device=None, own_name: bool = False) -> None:
        stick, trigger = (-32768, 32767), (0, 255)
        self.bindings, self._last = bindings, {}
        name = ("Co-op player pad", 0x1209, 3) if own_name else (
            "Microsoft X-Box 360 pad", 0x045E, 0x028E
        )  # fmt: skip
        self._device = device or Device(
            *name, PAD_BUTTONS.values(),
            {ABS_X: stick, ABS_Y: stick, ABS_RX: stick, ABS_RY: stick,
             ABS_Z: trigger, ABS_RZ: trigger, 0x10: (-1, 1), 0x11: (-1, 1)},
        )  # fmt: skip

    def apply(self, action: Action) -> None:
        down = self.bindings.pad_buttons(action)
        (lx, ly), (rx, ry) = self.bindings.sticks(action)
        now = {(EV_KEY, code): int(n in down) for n, code in PAD_BUTTONS.items()}
        now |= {(EV_ABS, code): 255 * (n in down) for n, code in PAD_TRIGGERS.items()}
        for code, value in ((ABS_X, lx), (ABS_Y, ly), (ABS_RX, rx), (ABS_RY, ry)):
            now[EV_ABS, code] = int(max(-1.0, min(1.0, value)) * 32767)
        self._device.send([(*k, v) for k, v in now.items() if self._last.get(k, 0) != v])
        self._last = now

    def close(self) -> None:
        self.apply(IDLE)
        self._device.close()


class UInputKeyboardMouse:
    """A keyboard, plus a mouse that jumps straight to a point on the screen."""

    SPAN = 65535

    def __init__(self, bindings: Bindings, keyboard=None, mouse=None) -> None:
        self.bindings, self._keys = bindings, HeldKeys()
        self._keyboard = keyboard or Device("Co-op player keyboard", 0x1209, 1, KEYS.values())
        span = {ABS_X: (0, self.SPAN), ABS_Y: (0, self.SPAN)}
        self._mouse = mouse or Device(
            "Co-op player mouse", 0x1209, 2, MOUSE_BUTTONS.values(), span, pointer=True
        )

    def apply(self, action: Action) -> None:
        released, pressed = self._keys.change(self.bindings.keys_for(action))
        moved = []
        if action.point is not None:
            moved = [
                (EV_ABS, code, int(max(0.0, min(1.0, v)) * self.SPAN))
                for code, v in zip((ABS_X, ABS_Y), action.point, strict=True)
            ]
        for device, table, first in (
            (self._keyboard, KEYS, []),
            (self._mouse, MOUSE_BUTTONS, moved),
        ):
            ups = [(EV_KEY, table[n], 0) for n in released if n in table]
            downs = [(EV_KEY, table[n], 1) for n in pressed if n in table]
            device.send([*ups, *first, *downs])

    def close(self) -> None:
        self.apply(IDLE)
        self._keyboard.close()
        self._mouse.close()
