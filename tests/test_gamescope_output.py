"""Keys for a game inside gamescope, without a real display."""

import pytest

from coop_player.controls import IDLE, Bindings, press
from coop_player.games.ship_of_fools import CONTROLS
from coop_player.outputs.gamescope import GamescopeKeyboardMouse, game_display


class FakeX:
    size = (1280, 720)

    def __init__(self):
        self.sent = []

    def key(self, code, down):
        self.sent.append(("key", code, down))

    def button(self, number, down):
        self.sent.append(("button", number, down))

    def move(self, x, y):
        self.sent.append(("move", x, y))

    def flush(self):
        pass

    def close(self):
        self.sent.append("closed")


def test_presses_once_aims_first_and_lets_go():
    x = FakeX()
    out = GamescopeKeyboardMouse(Bindings.load(CONTROLS), x)
    out.apply(press("interact"))
    out.apply(press("interact"))
    out.apply(press("fire", point=(1.0, 0.0)))
    out.close()
    assert x.sent == [
        ("key", 65, True), ("key", 65, False), ("move", 1279, 0), ("button", 1, True),
        ("button", 1, False), "closed",
    ]  # fmt: skip


def test_every_ship_of_fools_key_can_be_sent():
    bindings = Bindings.load(CONTROLS)
    assert not bindings.missing("keyboard")
    out = GamescopeKeyboardMouse(bindings, FakeX())
    for name in bindings.keys:
        out.apply(press(name))
    out.apply(IDLE)


def test_finds_only_a_game_inside_gamescope(tmp_path):
    def process(pid, text):
        (tmp_path / pid).mkdir()
        (tmp_path / pid / "environ").write_bytes(text.replace(" ", "\0").encode())

    process("1", "DISPLAY=:0 SteamAppId=5")
    process("2", "DISPLAY=:0 GAMESCOPE_WAYLAND_DISPLAY=gamescope-0")
    with pytest.raises(RuntimeError, match="no Steam game"):
        game_display(tmp_path)
    process("3", "DISPLAY=:1 GAMESCOPE_WAYLAND_DISPLAY=gamescope-0 SteamAppId=5")
    assert game_display(tmp_path) == ":1"
