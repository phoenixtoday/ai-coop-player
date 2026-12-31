"""Ways to send player 2's input to a game."""

from __future__ import annotations

import os
import sys

from ..controls import Bindings
from .base import Output, RecordingOutput, SafeOutput

__all__ = ["KINDS", "Output", "RecordingOutput", "SafeOutput", "make_output"]

KINDS = ["auto", "keyboard", "gamepad", "bridge", "gamescope", "none"]


def make_output(kind: str, bindings: Bindings, region=None) -> Output:
    """Pick the right output for this computer.

    keyboard  a keyboard and mouse: Mac events, or a virtual device on SteamOS and Linux
    gamepad   a virtual Xbox controller on SteamOS and Linux; on a Mac, the Wine bridge
    bridge    the Wine bridge on any computer
    gamescope a keyboard and mouse that only the game inside gamescope receives
    auto      keyboard on a Mac, gamepad on SteamOS and Linux
    """
    mac = sys.platform == "darwin"
    if kind == "auto":
        kind = "keyboard" if mac else "gamepad"
    if kind == "none":
        return RecordingOutput()
    if kind == "keyboard":
        if not mac and os.access("/dev/uinput", os.W_OK):
            from .uinput import UInputKeyboardMouse

            return UInputKeyboardMouse(bindings)
        from .desktop import DesktopKeyboardMouse

        return DesktopKeyboardMouse(bindings, region)
    if kind == "gamescope":
        from .gamescope import GamescopeKeyboardMouse

        return GamescopeKeyboardMouse(bindings)
    if kind == "bridge" or (kind == "gamepad" and mac):
        from .bridge import BridgeGamepad

        return BridgeGamepad(bindings)
    if kind == "gamepad":
        from .uinput import UInputGamepad

        return UInputGamepad(bindings)
    raise ValueError(f"unknown output: {kind}")
