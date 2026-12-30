"""Plays the part of SteamOS: draws the practice ship as a video stream named "gamescope" and
reads player 2's virtual controller, asking for it the way a Windows game does.

    python practice_stream.py SECONDS PORT RESULT.json
"""

import json
import socket
import struct
import subprocess
import sys
import time

from coop_player.controls import IDLE, Action
from coop_player.games.practice import HEIGHT, TILE, WIDTH, PracticeShip
from coop_player.outputs.bridge import BUTTONS, MAGIC

NAMES = {"interact": "A", "drop": "B", "leave": "B", "fire": "X"}


def read_pad(sock, port) -> Action:
    sock.sendto(MAGIC, ("127.0.0.1", port))
    try:
        data = sock.recv(64)
    except OSError:
        return IDLE  # nobody is playing yet
    _, bits, _, _, lx, ly, _, _ = struct.unpack("<IHBBhhhh", data[4:])
    down = {n for n, b in NAMES.items() if bits & BUTTONS[b]}
    return Action((lx / 32767, -ly / 32767), frozenset(down))


def main(seconds: float, port: int, result: str) -> None:
    width, height = WIDTH * TILE, HEIGHT * TILE
    gst = subprocess.Popen(
        ["gst-launch-1.0", "-q", "fdsrc", "fd=0", "do-timestamp=true", "!", "rawvideoparse",
         "format=rgb", f"width={width}", f"height={height}", "framerate=30/1", "!",
         "videoconvert", "!", "video/x-raw,format=BGRx", "!", "pipewiresink", "mode=provide",
         "stream-properties=props,node.name=gamescope,media.class=Video/Source", "sync=false"],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.01)
    ship, start, frames = PracticeShip(), time.monotonic(), 0
    while (now := time.monotonic() - start) < seconds:
        for _ in range(2):
            ship.step([IDLE, read_pad(sock, port)], 1 / 60)
        gst.stdin.write(ship.render().tobytes())
        gst.stdin.flush()
        frames += 1
        time.sleep(max(0.0, frames / 30 - now))
    with open(result, "w", encoding="utf-8") as f:
        json.dump({**vars(ship.score[1]), "ship_lost": ship.lost, "frames": frames}, f)
    gst.kill()
    gst.wait()


if __name__ == "__main__":
    main(float(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
