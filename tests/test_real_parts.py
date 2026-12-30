"""End to end with real parts, wherever the needed tools are installed.

The practice ship runs in its own process on a virtual Linux display, and the agent only gets
the screen, the keyboard and the mouse, just as it would with a game. The controller bridge is
read by a Windows program under Wine.
"""

import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from importlib.util import find_spec
from pathlib import Path

import pytest
from stand_in import StandIn, sensible

from coop_player.controls import press
from coop_player.games.practice import BINDINGS
from coop_player.outputs import bridge

CLI = [sys.executable, "-m", "coop_player.cli"]
ROOT = Path(__file__).parent.parent


@pytest.fixture
def display():
    # The number comes from our process id. When Xvfb picked it, tests that started together
    # looked like they shared a display and typed into each other's windows.
    for number in range(100 + os.getpid() % 30000, 40000):
        x = subprocess.Popen(
            ["Xvfb", f":{number}", "-screen", "0", "600x360x24"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )  # fmt: skip
        socket, end = Path(f"/tmp/.X11-unix/X{number}"), time.monotonic() + 5
        while x.poll() is None and not socket.exists() and time.monotonic() < end:
            time.sleep(0.05)
        time.sleep(0.2)
        if x.poll() is None:
            break
    yield {**os.environ, "DISPLAY": f":{number}", "SDL_AUDIODRIVER": "dummy"}
    x.terminate()
    x.wait()


@pytest.mark.slow
@pytest.mark.skipif(
    not shutil.which("Xvfb") or os.access("/dev/uinput", os.W_OK), reason="needs Xvfb, no uinput"
)
def test_plays_through_a_real_screen_keyboard_and_mouse(display, tmp_path):
    if not (find_spec("pygame") and find_spec("pynput")):
        pytest.skip("needs pygame-ce and pynput")
    log = tmp_path / "ship.json"
    ship = subprocess.Popen([*CLI, "practice", "--seconds", "15", "--log", str(log)], env=display)
    run = subprocess.run(
        [*CLI, "run", "--output", "keyboard", "--capture", "screen", "--brain", "scripted",
         "--delay", "2", "--seconds", "10"],
        env=display, capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    if run.returncode:
        ship.kill()
    assert run.returncode == 0, run.stdout + run.stderr
    ship.wait(timeout=30)
    summary, result = json.loads(run.stdout[run.stdout.index("{\n") :]), json.loads(log.read_text())
    assert result["ai"]["loaded"] >= 1 and result["ai"]["sunk"] >= 1, run.stdout
    assert set(result["you"].values()) == {0}  # our keys never reach the partner
    assert result["keys_still_held"] == []
    assert summary["reflex_ms_p95"] < 50


@pytest.fixture
def pipewire():
    """A private copy of the video system that SteamOS uses."""
    tools = ["pipewire", "wireplumber", "pw-dump", "gst-launch-1.0", "dbus-daemon"]
    if not all(shutil.which(t) for t in tools):
        pytest.skip("needs PipeWire, WirePlumber and GStreamer")
    run = Path(tempfile.mkdtemp())  # a socket's path has to be short
    bus = f"unix:path={run}/bus"
    env = {
        **os.environ,
        "XDG_RUNTIME_DIR": str(run),
        "DBUS_SESSION_BUS_ADDRESS": bus,
        "PYTHONPATH": f"{ROOT}/src:{ROOT}/tests",
        "COOP_PLAYER_PORT": str(27000 + os.getpid() % 9000),
    }
    quiet = {"env": env, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    started = []
    for command in (
        ["dbus-daemon", "--session", "--nofork", f"--address={bus}"],
        ["pipewire"],
        ["wireplumber", "-c", "policy.conf"],
    ):
        started.append(subprocess.Popen(command, **quiet))
        time.sleep(0.5)
    if all(p.poll() is None for p in started):
        yield env
        left_behind = not gone(run / "coop-player-camera")
    else:
        pytest.skip("this PipeWire doesn't start without a desktop")
    for p in reversed(started):
        p.kill()
        p.wait()
    shutil.rmtree(run, ignore_errors=True)
    assert not left_behind


def gone(path: Path, seconds: float = 8) -> bool:
    end = time.monotonic() + seconds
    while path.exists() and time.monotonic() < end:
        time.sleep(0.1)
    return not path.exists()


def stubborn(prompt, seen):
    """Loads the other cannon than the rules would, so we can tell who's in charge."""
    goal = sensible(prompt, seen)
    return {"load_left": "load_right", "load_right": "load_left"}.get(goal, goal)


@pytest.mark.slow
def test_live_video_goes_to_the_model_and_its_commands_come_back(pipewire, tmp_path):
    """The whole Steam Machine path: a video stream named gamescope, the camera, the model over
    HTTP, and the virtual controller as a Windows game reads it. Only the model is a stand-in,
    and it takes 0.3 seconds to give a command and 0.6 to finish."""
    log = tmp_path / "ship.json"
    port = pipewire["COOP_PLAYER_PORT"]
    with StandIn(first=0.3, full=0.6, choose=stubborn) as server:
        # Our imitation of gamescope's stream sometimes stops after one picture, about one start
        # in twelve, however it's read. The player notices and says so. Then we start over.
        for _ in range(4):
            ship = subprocess.Popen(
                [sys.executable, ROOT / "tests/practice_stream.py", "14", port, log],
                env=pipewire, start_new_session=True,
            )  # fmt: skip
            time.sleep(1.2)
            run = subprocess.run(
                [*CLI, "run", "--output", "bridge", "--capture", "gamescope", "--url", server.url,
                 "--delay", "0", "--seconds", "9.5"],
                env=pipewire, capture_output=True, text=True, timeout=30, cwd=tmp_path,
            )  # fmt: skip
            if "no picture" not in run.stdout + run.stderr:
                break
            os.killpg(ship.pid, signal.SIGKILL)
            ship.wait()
            assert gone(Path(pipewire["XDG_RUNTIME_DIR"]) / "coop-player-camera")
    assert run.returncode == 0, run.stdout + run.stderr
    again = subprocess.run(  # a second command reads the same camera
        [*CLI, "feed", "--capture", "gamescope", "--seconds", "0.5"],
        env=pipewire, capture_output=True, text=True, timeout=20, cwd=tmp_path,
    )  # fmt: skip
    assert again.returncode == 0 and "Video: 640x384" in again.stdout, again.stderr
    ship.wait(timeout=30)
    summary, result = json.loads(run.stdout[run.stdout.index("{\n") :]), json.loads(log.read_text())
    assert result["loaded"] >= 1, run.stdout
    assert summary["chosen_by"].get("model", 0) >= 1 and not summary["model_errors"]
    assert summary["pictures_per_second"] > 12 and summary["times_the_picture_stopped"] == 0
    assert 0.3 <= summary["picture_to_command_s"] < 0.7
    assert "live: " in run.stdout


PAD_PROGRAM = r"""
#include <windows.h>
#include <stdio.h>
typedef struct { WORD b; BYTE lt, rt; SHORT lx, ly, rx, ry; } PAD;
typedef struct { DWORD n; PAD p; } STATE;
typedef DWORD (WINAPI *GET)(DWORD, STATE *);
int main(int argc, char **argv) {
    HMODULE lib = LoadLibraryA(argv[1]);
    GET get = lib ? (GET)(void *)GetProcAddress(lib, "XInputGetState") : 0;
    GET ex = lib ? (GET)(void *)GetProcAddress(lib, (LPCSTR)100) : 0;
    STATE s, t;
    if (argc < 2 || !get || !ex) return 9;
    DWORD first = get(0, &s), second = get(1, &t);
    Sleep(20);
    ex(0, &t);
    printf("%lu %lu %x %d %d %d %x\n", first, second, s.p.b, s.p.lt, s.p.lx, s.p.ly, t.p.b);
    return 0;
}
"""


def _wine() -> str | None:
    """A Wine that really starts here, if there is one."""
    for name in ("wine", "wine64", "/usr/lib/wine/wine64"):
        if shutil.which(name):
            env = {**os.environ, "WINEDEBUG": "-all", "WINEPREFIX": tempfile.mkdtemp()}
            ran = subprocess.run([name, "cmd", "/c", "ver"], env=env, capture_output=True)
            shutil.rmtree(env["WINEPREFIX"], ignore_errors=True)
            if ran.returncode == 0:
                return name
    return None


@pytest.mark.slow
@pytest.mark.skipif(not shutil.which("x86_64-w64-mingw32-gcc"), reason="needs mingw-w64")
def test_a_windows_program_sees_the_virtual_controller(tmp_path):
    wine = _wine()
    if not wine:
        pytest.skip("needs a Wine that starts")
    (tmp_path / "pad.c").write_text(PAD_PROGRAM)
    exe = tmp_path / "pad.exe"
    subprocess.run(["x86_64-w64-mingw32-gcc", tmp_path / "pad.c", "-o", exe], check=True)
    shutil.copy(ROOT / "wine_bridge/prebuilt/xinput1_3.dll", tmp_path / "bridge.dll")
    env = {**os.environ, "WINEPREFIX": str(tmp_path / "prefix"), "WINEDEBUG": "-all"}

    def read():
        out = subprocess.run(
            [wine, exe, "bridge.dll"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=90,
        )  # fmt: skip
        assert out.returncode == 0, out.stderr
        return out.stdout.split()

    missing = "1167"
    assert read()[:2] == [missing, missing]  # no player running: the game sees no controller
    pad = bridge.BridgeGamepad(BINDINGS)
    pad.apply(press("interact", "fire", move=(1.0, -1.0)))
    assert read() == ["0", missing, "5000", "0", "32767", "32767", "5000"]  # A and X, up right
    assert pad.asked >= 2
    pad.close()


class PadState(ctypes.Structure):
    _fields_ = [
        ("number", ctypes.c_uint32), ("buttons", ctypes.c_uint16), ("lt", ctypes.c_uint8),
        ("rt", ctypes.c_uint8), ("lx", ctypes.c_int16), ("ly", ctypes.c_int16),
        ("rx", ctypes.c_int16), ("ry", ctypes.c_int16),
    ]  # fmt: skip


def _has_compiler() -> bool:
    if sys.platform == "darwin":  # a Mac's `cc` opens an installer window until it's set up
        return subprocess.run(["xcode-select", "-p"], capture_output=True).returncode == 0
    return bool(shutil.which("cc"))


@pytest.mark.skipif(not _has_compiler(), reason="needs a C compiler")
def test_the_bridge_code_follows_the_player(tmp_path):
    """The same C file as the Windows library, built for this computer with stand-in headers."""
    lib = tmp_path / "bridge.so"
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-I", ROOT / "tests/fake_windows", "-o", lib,
         ROOT / "wine_bridge/xinput_bridge.c", "-lpthread"],
        check=True,
    )  # fmt: skip
    game = ctypes.CDLL(str(lib))
    game.DllMain(None, 1, None)
    state = PadState()

    def read(index=0):
        time.sleep(0.005)
        return game.XInputGetState(index, ctypes.byref(state))

    def settles(*wanted):
        """A busy computer can miss a reply or two. Then the last answer stands for a moment."""
        end = time.monotonic() + 2
        while time.monotonic() < end:
            if (read(), state.buttons, state.lx, state.ly) == wanted:
                return True
        return False

    assert read() == 1167  # no player running: no controller
    pad = bridge.BridgeGamepad(BINDINGS)
    pad.apply(press("interact", "fire", move=(1.0, -1.0)))
    assert settles(0, 0x5000, 32767, 32767)  # A and X, up right
    number = state.number
    assert read(1) == 1167  # only the first controller is ours
    pad.apply(press("drop"))
    assert settles(0, 0x2000, 0, 0) and state.number > number
    pad.close()
    time.sleep(0.4)
    assert read() == 1167  # the player quit: the controller is unplugged, nothing stays held
