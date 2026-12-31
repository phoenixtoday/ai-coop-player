"""Stands in for a vision model server, since the tests can't ship a real one.

It really looks: it unpacks the pictures it's sent and finds things by their practice colors.
Then it writes its answer slowly, a piece at a time, the way a model does.
"""

import base64
import io
import json
import re
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from coop_player.games.practice import COLORS
from coop_player.vision import blobs

KINDS = {"enemies": ("enemy", 4), "boarders": ("boarder", 3), "holes": ("hole", 6)}


def pictures(request: dict) -> list[np.ndarray]:
    urls = [c["image_url"]["url"] for c in request["messages"][0]["content"] if "image_url" in c]
    raw = [base64.b64decode(u.split(",")[1]) for u in urls]
    return [np.asarray(Image.open(io.BytesIO(r)).convert("RGB")) for r in raw]


def see(rgb: np.ndarray) -> dict:
    out = {}
    for name, (kind, most) in KINDS.items():
        near = np.abs(rgb.astype(int) - COLORS[kind]).max(-1) < 45  # JPEG shifts colors a little
        spots = blobs(near, step=1, least=20)
        out[name] = [[round(x * 1000), round(y * 1000)] for x, y in spots][:most]
    return out


def sensible(prompt: str, seen: dict) -> str:
    held = re.search(r"you hold (\w+)", prompt)[1]
    guns = re.search(r"cannons are: ([^.]*)", prompt)[1]
    left = sum(x < 500 for x, _ in seen["enemies"])
    side = "left" if left * 2 >= len(seen["enemies"]) else "right"
    if held == "plank":
        return "repair" if seen["holes"] else "wait"
    if held == "ammo":
        return (
            f"load_{side}"
            if f"{side} empty" in guns
            else f"load_{'right' * (side == 'left') or 'left'}"
        )
    if seen["boarders"]:
        return "swat"
    if seen["enemies"] and f"{side} loaded" in guns:
        return f"shoot_{side}"
    return "fetch_plank" if len(seen["holes"]) > 1 else "fetch_ammo"


class StandIn:
    """`with StandIn(first=0.5, full=0.9) as model:` serves at model.url."""

    def __init__(self, first: float = 0.0, full: float = 0.0, reply=None, choose=sensible):
        self.first, self.full, self.reply, self.choose = first, full, reply, choose
        self.requests: list[dict] = []

    def answer(self, request: dict) -> str:
        if self.reply is not None:
            return self.reply
        seen = see(pictures(request)[-1])
        goal = self.choose(request["messages"][0]["content"][-1]["text"], seen)
        return json.dumps({"command": goal, "holding": "unsure", **seen})

    def __enter__(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                start = time.monotonic()
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(request)
                text = outer.answer(request)
                self.send_response(200)
                self.end_headers()
                cut = max(text.find('"enemies"'), 0)  # the command is written first
                for part, due in ((text[:cut], outer.first), (text[cut:], outer.full)):
                    time.sleep(max(0.0, start + due - time.monotonic()))
                    event = {"choices": [{"delta": {"content": part}}]}
                    self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")

            def log_message(self, *a):
                pass

        class Server(ThreadingHTTPServer):
            def server_bind(self):  # without looking up this computer's name, which can take
                socketserver.TCPServer.server_bind(self)  # seconds on a Mac with odd DNS
                self.server_name, self.server_port = self.server_address[:2]

            def handle_error(self, *_):
                pass  # the player quit in the middle of an answer

        self._server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_):
        self._server.shutdown()
