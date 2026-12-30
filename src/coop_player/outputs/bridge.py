"""A virtual controller for a Windows game running on a Mac.

Apple doesn't let ordinary programs create a controller. But a Windows game on a Mac runs
inside CrossOver or another Wine, and asks Wine's XInput library for controllers. The small
library in wine_bridge/ takes that question and passes it to this program, over a connection
that never leaves the computer.
"""

from __future__ import annotations

import os
import socket
import struct
import threading

from ..controls import IDLE, Action, Bindings

PORT = int(os.environ.get("COOP_PLAYER_PORT", 26791))  # the library always asks on 26791
MAGIC = b"CPAD"
BUTTONS = {
    "START": 0x0010, "BACK": 0x0020, "LS": 0x0040, "RS": 0x0080, "LB": 0x0100, "RB": 0x0200,
    "A": 0x1000, "B": 0x2000, "X": 0x4000, "Y": 0x8000,
}  # fmt: skip


def pack_state(number: int, bindings: Bindings, action: Action) -> bytes:
    """The reply the library expects: a marker, a counter and Windows' XINPUT_GAMEPAD."""
    down = bindings.pad_buttons(action)
    (lx, ly), (rx, ry) = bindings.sticks(action)

    def axis(value: float) -> int:
        return int(max(-1.0, min(1.0, value)) * 32767)

    bits = sum(bit for name, bit in BUTTONS.items() if name in down)
    # Our y points down; an Xbox stick's y points up.
    return MAGIC + struct.pack(
        "<IHBBhhhh", number & 0xFFFFFFFF, bits, 255 * ("LT" in down), 255 * ("RT" in down),
        axis(lx), axis(-ly), axis(rx), axis(-ry),
    )  # fmt: skip


class BridgeGamepad:
    def __init__(self, bindings: Bindings, port: int = PORT) -> None:
        self.bindings, self._number = bindings, 0
        self._state = pack_state(0, bindings, IDLE)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", port))
        self.port = self._sock.getsockname()[1]
        self.asked = 0  # how often the game has read the controller
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                data, who = self._sock.recvfrom(64)
                if data[:4] == MAGIC:
                    self.asked += 1
                    self._sock.sendto(self._state, who)
            except OSError:
                if self._sock.fileno() < 0:  # closed
                    return

    def apply(self, action: Action) -> None:
        self._number += 1
        self._state = pack_state(self._number, self.bindings, action)

    def close(self) -> None:
        self.apply(IDLE)
        self._sock.close()
