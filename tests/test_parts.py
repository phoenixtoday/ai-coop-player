import json
import shutil
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from coop_player.cli import main
from coop_player.controls import IDLE, Action, Bindings, press
from coop_player.games.base import Thing
from coop_player.games.practice import BINDINGS
from coop_player.games.ship_of_fools import CONTROLS, DATA, ShipOfFoolsAdapter
from coop_player.layout import Layout
from coop_player.outputs import SafeOutput, uinput
from coop_player.outputs.bridge import BridgeGamepad, pack_state
from coop_player.outputs.uinput import UInputGamepad, UInputKeyboardMouse
from coop_player.vision import blobs

EXAMPLE = DATA / "ship_of_fools_deck_example.json"
K, A = uinput.EV_KEY, uinput.EV_ABS


class FakeDevice:
    def __init__(self):
        self.log, self.closed = [], False

    def send(self, events):
        self.log += events

    def close(self):
        self.closed = True


def test_controller_sends_only_changes_and_points_the_right_way():
    dev = FakeDevice()
    pad = UInputGamepad(BINDINGS, dev)
    pad.apply(press("fire", move=(0.0, 1.0)))
    assert dev.log == [(K, 0x133, 1), (A, uinput.ABS_Y, 32767)]  # Linux sticks: down is positive
    dev.log.clear()
    pad.apply(press("fire", move=(0.0, 1.0)))
    assert dev.log == []
    pad.apply(press("fire", aim=(-1.0, 0.0)))  # aiming takes over the walking stick
    assert dev.log == [(A, uinput.ABS_X, -32767), (A, uinput.ABS_Y, 0)]
    dev.log.clear()
    pad.close()
    assert set(dev.log) == {(K, 0x133, 0), (A, uinput.ABS_X, 0)} and dev.closed


def test_keyboard_and_mouse_aim_before_firing():
    keys, mouse = FakeDevice(), FakeDevice()
    out = UInputKeyboardMouse(BINDINGS, keys, mouse)
    out.apply(press("fire", point=(0.0, 1.0)))
    assert mouse.log == [(A, 0, 0), (A, 1, 65535), (K, 0x110, 1)] and keys.log == []
    out.apply(press("interact"))
    out.close()
    assert mouse.log[-1] == (K, 0x110, 0) and keys.log == [(K, 18, 1), (K, 18, 0)]


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("gcc"), reason="needs Linux and a C compiler"
)
def test_uinput_numbers_match_the_kernel_headers(tmp_path):
    names = [
        "UI_DEV_CREATE", "UI_DEV_DESTROY", "UI_DEV_SETUP", "UI_ABS_SETUP", "UI_SET_EVBIT",
        "UI_SET_KEYBIT", "UI_SET_ABSBIT", "UI_SET_PROPBIT", "EV_SYN", "EV_KEY", "EV_ABS",
        "ABS_X", "ABS_Y", "ABS_Z", "ABS_RX", "ABS_RY", "ABS_RZ", "BUS_USB", "INPUT_PROP_POINTER",
    ]  # fmt: skip
    ours = {n: getattr(uinput, n) for n in names}
    pad = {"BACK": "SELECT", "GUIDE": "MODE", "LB": "TL", "RB": "TR", "LS": "THUMBL",
           "RS": "THUMBR"}  # fmt: skip
    ours |= {f"BTN_{pad.get(n, n)}": v for n, v in uinput.PAD_BUTTONS.items()}
    ours |= {f"BTN_{n[6:].upper()}": v for n, v in uinput.MOUSE_BUTTONS.items()}
    long = {"ctrl": "LEFTCTRL", "ctrl_l": "LEFTCTRL", "ctrl_r": "RIGHTCTRL", "shift": "LEFTSHIFT",
            "shift_l": "LEFTSHIFT", "shift_r": "RIGHTSHIFT", "alt": "LEFTALT",
            "alt_l": "LEFTALT", "alt_r": "RIGHTALT"}  # fmt: skip
    ours |= {f"KEY_{long.get(n, n).upper()}": v for n, v in uinput.KEYS.items()}
    sizes = {"struct uinput_setup": 92, "struct uinput_abs_setup": 28, "struct input_event": 24}
    lines = [f'printf("{n} %lu\\n", (unsigned long){n});' for n in ours]
    lines += [f'printf("{n} %lu\\n", (unsigned long)sizeof({n}));' for n in sizes]
    src = tmp_path / "t.c"
    src.write_text(
        "#include <stdio.h>\n#include <linux/uinput.h>\nint main(){" + "".join(lines) + "}"
    )
    try:
        subprocess.run(["gcc", src, "-o", tmp_path / "t"], check=True, capture_output=True)
    except subprocess.CalledProcessError:
        pytest.skip("no Linux kernel headers")
    text = subprocess.run([tmp_path / "t"], check=True, capture_output=True, text=True).stdout
    real = {k: int(v) for k, v in (line.rsplit(" ", 1) for line in text.splitlines())}
    assert real == ours | sizes


def test_bridge_answers_a_game_and_goes_quiet_when_closed():
    pad = BridgeGamepad(BINDINGS, port=0)
    game = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    game.settimeout(2)
    pad.apply(press("interact", move=(0.0, -1.0)))
    game.sendto(b"CPAD", ("127.0.0.1", pad.port))
    data = game.recv(64)
    assert data == pack_state(1, BINDINGS, press("interact", move=(0.0, -1.0)))
    assert len(data) == 20 and data[8:10] == b"\x00\x10"  # the A button
    assert int.from_bytes(data[14:16], "little", signed=True) == 32767  # up is positive here
    assert pad.asked == 1
    pad.close()


def test_the_practice_window_reads_the_bridge_like_a_game():
    from coop_player.practice_window import BridgePad

    pad = BridgeGamepad(BINDINGS, port=0)
    game = BridgePad(pad.port)
    pad.apply(press("interact", move=(1.0, 0.0)))

    def settled(want):
        end = time.monotonic() + 2
        while time.monotonic() < end and game.read() != want:
            time.sleep(0.01)
        return game.read() == want

    assert settled(press("interact", move=(1.0, 0.0)))
    pad.close()
    assert settled(Action())  # nothing stays held when the AI goes away
    game.close()


def test_says_so_when_macos_hides_the_windows(monkeypatch):
    from coop_player import capture

    monkeypatch.setattr(capture, "may_record_screen", lambda: False)
    with pytest.raises(RuntimeError, match="Screen Recording"):
        capture.ScreenCapture().grab()


def controls_with_a_blank(folder):
    """The shipped controls, with one key not filled in."""
    controls = json.loads(CONTROLS.read_text())
    controls["keyboard"]["interact"] = None
    path = folder / "controls.json"
    path.write_text(json.dumps(controls))
    return path


def test_refuses_controls_the_game_does_not_have(tmp_path):
    with pytest.raises(KeyError):
        BINDINGS.keys_for(press("quit"))
    unknown = Bindings.load(controls_with_a_blank(tmp_path))
    assert unknown.missing("keyboard") == ["interact"] and unknown.missing("gamepad") == []
    with pytest.raises(ValueError, match="filled in"):
        unknown.keys_for(press("interact"))


def test_watchdog_lets_go_when_the_agent_stalls():
    dev = FakeDevice()
    with SafeOutput(UInputGamepad(BINDINGS, dev), timeout=0.1) as out:
        out.apply(Action((1, 0)))
        time.sleep(0.3)
        assert dev.log == [(A, 0, 32767), (A, 0, 0)] and out.watchdog_releases == 1


def test_layout_converts_a_tilted_view_both_ways(tmp_path):
    lay = Layout.load(EXAMPLE)
    for x, y in [(0, 0), (7, 6), (3.5, 2.5)]:
        assert np.allclose(lay.to_grid(*lay.to_screen(x, y)), (x, y))

    def width(row):
        return lay.to_screen(7, row)[0] - lay.to_screen(0, row)[0]

    assert width(0) < width(6)  # the far side of a tilted deck looks smaller
    lay.save(tmp_path / "x.json")
    again = Layout.load(tmp_path / "x.json")
    assert (again.rows, again.legend, again.checked) == (lay.rows, lay.legend, False)


@pytest.mark.parametrize("rows", [["..", "."], ["?."]])
def test_bad_layouts_are_refused(rows):
    with pytest.raises(ValueError):
        Layout("bad", rows, {}, [(0, 0), (1, 0), (1, 1), (0, 1)])


def test_path_goes_around_walls_or_says_no():
    lay = Layout("m", ["...", ".#.", "..."], {}, [(0, 0), (1, 0), (1, 1), (0, 1)])
    assert len(lay.path((0, 1), (2, 1))) == 4
    assert lay.path((0, 1), (2, 1), avoid={(1, 0), (1, 2)}) is None


def test_blobs_finds_separate_patches():
    mask = np.zeros((40, 80), bool)
    mask[4:12, 8:16] = mask[20:32, 60:72] = True
    assert np.allclose(blobs(mask), [(0.15, 0.2), (0.825, 0.65)], atol=0.03)


class FixedEyes:
    def __init__(self, *things):
        self.things = list(things)

    def look(self, frame):
        return self.things


def fools(*things):
    lay = Layout.load(EXAMPLE)
    lay.checked = True
    return ShipOfFoolsAdapter(lay, FixedEyes(*things))


def test_ship_of_fools_needs_a_checked_layout():
    with pytest.raises(ValueError, match="checked"):
        ShipOfFoolsAdapter(Layout.load(EXAMPLE), FixedEyes())


def test_ship_of_fools_remembers_what_it_did():
    game = fools(Thing("enemy", 0.05, 0.4))
    frame = SimpleNamespace(small=lambda: None)
    done = []
    for _ in range(4):
        view = game.look(frame)
        goal = game.reflex_goal(view)
        skills = game.skills(goal, view)
        assert skills
        if goal == "shoot_left":
            skills[-1].fired = 3
        game.finished(goal, True)
        done.append(goal)
    assert done == ["fetch_ammo", "load_left", "shoot_left", "fetch_ammo"]


def test_a_failed_goal_changes_nothing_and_the_model_can_correct_our_hands():
    game = fools()
    view = game.look(SimpleNamespace(small=lambda: None))
    game.skills("fetch_ammo", view)
    game.finished("fetch_ammo", False)
    assert game.held is None
    for said, held in [("plank", "plank"), ("maybe a fish", "plank"), ("nothing", None)]:
        game.correct(said)
        assert game.held == held


def test_enemies_are_at_sea_and_boarders_on_deck():
    sea, deck = Thing("enemy", 0.95, 0.5), Thing("boarder", 0.5, 0.35)
    facts = fools(sea, deck).look(SimpleNamespace(small=lambda: None)).facts
    assert len(facts["enemies"]) == len(facts["boarders"]) == 1


def test_run_refuses_a_keyboard_with_unknown_keys(tmp_path, monkeypatch):
    import coop_player.cli as cli

    lay = json.loads(EXAMPLE.read_text()) | {"checked": True}
    (tmp_path / "deck.json").write_text(json.dumps(lay))
    monkeypatch.setattr(cli, "_capture", lambda args: None)
    monkeypatch.setattr(
        cli, "make_output", lambda *a: UInputKeyboardMouse(BINDINGS, FakeDevice(), FakeDevice())
    )
    with pytest.raises(SystemExit, match="controls menu"):
        main(
            ["run", "--game", "ship_of_fools", "--layout", str(tmp_path / "deck.json")]
            + ["--controls", str(controls_with_a_blank(tmp_path))]
        )


def test_idle_is_idle():
    assert BINDINGS.keys_for(IDLE) == set()
