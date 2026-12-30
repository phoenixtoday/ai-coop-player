"""The live picture on SteamOS.

Gamescope draws every game in Gaming Mode and offers its picture as a PipeWire video stream
named "gamescope". No permission prompt is involved, and SteamOS comes with GStreamer to read it.

There's one catch, reported on SteamOS 3.9.8: each time a reader leaves that stream, gamescope
can crash and take the game with it. So a single camera process connects once and stays connected.
It shares the newest pictures through a small file in memory, and every other command reads those.
Starting and stopping the player never touches gamescope.

    python -m coop_player.camera        run by GamescopeCapture, not by hand
"""

from __future__ import annotations

import fcntl
import json
import mmap
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from .capture import Frame

HEADER = struct.Struct("<4sIIIQ")  # marker, width, height, camera's process id, pictures so far
MARKER = b"CAM1"
STAMP = struct.Struct("<d")
SLOTS = 3
WIDTH = 640


def _folder() -> Path:
    return Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir())


def memory_file() -> Path:
    return _folder() / "coop-player-camera"


def log_file() -> Path:
    return _folder() / "coop-player-camera.log"


def _slot_size(width: int, height: int) -> int:
    return STAMP.size + width * height * 3


def find_gamescope() -> dict | None:
    """Make sure the stream is there, and say what it is. None if we have no way to look.

    Asking for a stream that doesn't exist can end up on a webcam instead.
    """
    if not shutil.which("pw-dump"):
        return None
    dump = subprocess.run(["pw-dump"], capture_output=True, text=True, timeout=10)
    try:
        things = json.loads(dump.stdout)
    except ValueError:
        raise RuntimeError(f"PipeWire didn't answer: {dump.stderr.strip()[:200]}") from None
    for thing in things:
        info = thing.get("info") or {}
        if (info.get("props") or {}).get("node.name") == "gamescope":
            return {"id": info["props"].get("object.serial"), "size": _size_in(info)}
    raise RuntimeError(
        "there's no gamescope picture. Start a game in Gaming Mode, or start it inside gamescope "
        "in Desktop Mode. If a game is running, restart the machine once"
    )


def _size_in(info: dict) -> tuple[int, int] | None:
    params = info.get("params") or {}
    for form in (params.get("Format") or []) + (params.get("EnumFormat") or []):
        size = form.get("size") or {}
        size = size.get("default", size)
        if size.get("width") and size.get("height"):
            return size["width"], size["height"]
    return None


def pipeline(width: int, height: int, source: list[str] | None = None) -> list[str]:
    # The video format isn't narrowed right after the source: a request that gamescope can't meet
    # makes it stop offering its picture until it restarts.
    source = source or [
        "pipewiresrc", "target-object=gamescope", "do-timestamp=true", "client-name=coop-player",
        "stream-properties=props,node.dont-fallback=(string)true",
    ]  # fmt: skip
    # Gamescope has only a few picture buffers to lend. So at most one waits here, and shrinking
    # comes first, because that hands the buffer back.
    newest = ["queue", "leaky=downstream", "max-size-buffers=1"]
    return [
        "gst-launch-1.0", "-q", *source, "!", *newest, "!",
        "videoscale", "add-borders=false", "!", "videoconvert", "!",
        f"video/x-raw,format=RGB,width={width},height={height}", "!",
        *newest, "!", "fdsink", "fd=1", "sync=false",
    ]  # fmt: skip


def run_camera(source: list[str] | None = None) -> int:
    """Read the stream until it ends, sharing each picture. One camera at a time."""
    lock = open(_folder() / "coop-player-camera.lock", "w")  # noqa: SIM115 - held until we exit
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return 0  # another camera is already on
    stream = None if source else find_gamescope()
    wide, high = (stream and stream["size"]) or (16, 9)
    width, height = WIDTH, round(WIDTH * high / wide)
    row = (width * 3 + 3) // 4 * 4  # GStreamer pads each row to a multiple of four bytes
    path, slot = memory_file(), _slot_size(width, height)
    fresh = path.with_suffix(f".{os.getpid()}")
    fresh.write_bytes(bytes(HEADER.size + SLOTS * slot))
    fresh.chmod(0o600)
    with open(fresh, "r+b") as f:
        shared = mmap.mmap(f.fileno(), 0)
    HEADER.pack_into(shared, 0, MARKER, width, height, os.getpid(), 0)
    fresh.replace(path)

    gst = subprocess.Popen(pipeline(width, height, source), stdout=subprocess.PIPE)
    for name in (signal.SIGINT, signal.SIGTERM):  # leave gently
        signal.signal(name, lambda *_: gst.send_signal(signal.SIGINT))
    seen = [time.monotonic()]
    if stream:
        threading.Thread(target=_leave_with, args=(stream, gst, seen), daemon=True).start()
    count = 0
    while len(data := gst.stdout.read(row * height)) == row * height:
        rgb = np.frombuffer(data, np.uint8).reshape(height, row)[:, : width * 3]
        at = HEADER.size + (count % SLOTS) * slot
        STAMP.pack_into(shared, at, time.monotonic())
        shared[at + STAMP.size : at + slot] = rgb.tobytes()
        count, seen[0] = count + 1, time.monotonic()
        HEADER.pack_into(shared, 0, MARKER, width, height, os.getpid(), count)
    path.unlink(missing_ok=True)
    return gst.wait()


def _leave_with(stream: dict, gst: subprocess.Popen, seen: list[float]) -> None:
    """End the camera once its stream is gone. The reader doesn't notice that by itself.

    A stream that's only quiet, such as a still menu, is left alone.
    """
    while gst.poll() is None:
        time.sleep(1.0)
        if time.monotonic() - seen[0] < 3.0:
            continue
        try:
            gone = find_gamescope()["id"] != stream["id"]
        except RuntimeError:
            gone = True
        if gone:
            gst.kill()


def camera_pid() -> int | None:
    """The running camera's process id."""
    try:
        with open(memory_file(), "rb") as f:
            marker, _, _, pid, _ = HEADER.unpack(f.read(HEADER.size))
        os.kill(pid, 0)
        return pid if marker == MARKER else None
    except (OSError, struct.error):
        return None


class GamescopeCapture:
    """Reads the camera's pictures, and turns the camera on if it's off."""

    def __init__(self, source: list[str] | None = None, wait: float = 10.0) -> None:
        self._shared: mmap.mmap | None = None
        self.source, self.wait = source, wait
        if source is None and not shutil.which("gst-launch-1.0"):
            raise RuntimeError("gst-launch-1.0 is missing; see docs/STEAMOS.md")
        self._attach()

    def _attach(self) -> None:
        self._shared = None
        starting = None
        if camera_pid() is None:
            with open(log_file(), "w") as log:
                starting = subprocess.Popen(
                    [sys.executable, "-m", "coop_player.camera", *(self.source or [])],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                )  # fmt: skip
        end = time.monotonic() + self.wait
        while time.monotonic() < end:
            if camera_pid() is not None:
                with open(memory_file(), "rb") as f:
                    self._shared = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                if self._count():
                    return
            if starting and starting.poll():
                break
            time.sleep(0.05)
        said = log_file().read_text(errors="replace").strip() if log_file().exists() else ""
        raise RuntimeError(said.splitlines()[-1] if said else "no picture from gamescope yet")

    def _count(self) -> int:
        return HEADER.unpack_from(self._shared, 0)[4]

    def grab(self) -> Frame:
        frame = self._read()
        if time.monotonic() - frame.t > 2.0 and camera_pid() is None:
            self._attach()  # gamescope restarted, so the camera ended with it
            frame = self._read()
        return frame

    def _read(self) -> Frame:
        while True:
            _, width, height, _, count = HEADER.unpack_from(self._shared, 0)
            slot = _slot_size(width, height)
            at = HEADER.size + ((count - 1) % SLOTS) * slot
            t = STAMP.unpack_from(self._shared, at)[0]
            data = self._shared[at + STAMP.size : at + slot]
            if self._count() - count < SLOTS - 1:  # nobody wrote over it while we read
                return Frame(np.frombuffer(data, np.uint8).reshape(height, width, 3), t)


def stop_camera() -> bool:
    """Only safe once the game is closed; see the top of this file."""
    pid = camera_pid()
    if pid is not None:
        os.kill(pid, signal.SIGTERM)
    return pid is not None


if __name__ == "__main__":
    try:
        sys.exit(run_camera(sys.argv[1:] or None))
    except RuntimeError as exc:
        sys.exit(str(exc))
