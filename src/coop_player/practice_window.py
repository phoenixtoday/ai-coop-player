"""The practice ship as a real window that reads real keys, a real mouse or a controller."""

from __future__ import annotations

import json
import os
import socket
import struct
from pathlib import Path

from .controls import DIRECTIONS, Action
from .games.practice import BINDINGS, HEIGHT, TILE, WIDTH, PracticeShip
from .outputs.bridge import BUTTONS, MAGIC, PORT

# The person's keys, kept away from the AI's. They aim with the arrows.
HUMAN_KEYS = {
    "left": "left", "right": "right", "up": "up", "down": "down",
    "interact": "right shift", "drop": "right ctrl", "leave": "right ctrl", "fire": "return",
}  # fmt: skip
PAD_BUTTONS = {"interact": 0, "drop": 1, "leave": 1, "fire": 2}  # A, B, X


def read_keys(held, names: dict[str, int], mouse=None) -> Action:
    """`held` answers whether a key code is down; `mouse` is (left button down, x, y)."""
    on = {n: bool(held[code]) for n, code in names.items()}
    move = (float(on["right"] - on["left"]), float(on["down"] - on["up"]))
    buttons = {n for n, down in on.items() if down and n not in DIRECTIONS}
    point = None
    if mouse is not None:
        down, x, y = mouse
        buttons |= {"fire"} if down else set()
        point = (x / (WIDTH * TILE), y / (HEIGHT * TILE))
    return Action(move, frozenset(buttons), point=point)


def read_pad(pad) -> Action:
    x, y = pad.get_axis(0), pad.get_axis(1)
    move = (x if abs(x) > 0.2 else 0.0, y if abs(y) > 0.2 else 0.0)
    return Action(move, frozenset(n for n, b in PAD_BUTTONS.items() if pad.get_button(b)))


class BridgePad:
    """Reads the AI's virtual controller the way a Windows game does through wine_bridge."""

    def __init__(self, port: int = PORT) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.connect(("127.0.0.1", port))
        self._sock.setblocking(False)
        self._now, self._silent = Action(), 0

    def read(self) -> Action:
        """Asks for the next state and returns the newest answer. Never waits."""
        self._silent += 1
        try:
            self._sock.send(MAGIC)
            while True:
                self._now, self._silent = self._decode(self._sock.recv(64)), 0
        except OSError:  # no answer yet, or nobody is there
            pass
        if self._silent > 15:  # unplugged
            self._now = Action()
        return self._now

    @staticmethod
    def _decode(data: bytes) -> Action:
        _, bits, _, _, x, y, _, _ = struct.unpack("<IHBBhhhh", data[len(MAGIC) :])
        down = {name for name, bit in BUTTONS.items() if bits & bit}
        return Action(
            (x / 32767, -y / 32767), frozenset(n for n, b in BINDINGS.pad.items() if b in down)
        )

    def close(self) -> None:
        self._sock.close()


def play(ai: str = "keyboard", seconds: float | None = None, log: str | None = None) -> dict:
    """Run the window. The AI has the keyboard and mouse, a controller, or on a Mac the bridge
    controller, which leaves your mouse alone. You get the rest."""
    os.environ.setdefault("SDL_VIDEO_WINDOW_POS", "0,0")
    os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
    import pygame

    pygame.init()
    screen = pygame.display.set_mode((WIDTH * TILE, HEIGHT * TILE), pygame.NOFRAME)
    left, top = pygame.display.get_window_position()
    region = f"{left},{top},{WIDTH * TILE},{HEIGHT * TILE}"
    print("To let the AI play, in another terminal:")
    output = " --output gamepad" if ai == "bridge" else ""
    print(f"  .venv/bin/coop-player run --brain scripted{output} --region {region}", flush=True)
    bridge = BridgePad() if ai == "bridge" else None
    wasd = {n: pygame.key.key_code(k) for n, k in BINDINGS.keys.items() if k != "mouse_left"}
    arrows = {n: pygame.key.key_code(k) for n, k in HUMAN_KEYS.items()}
    game, clock, elapsed, pad, running = PracticeShip(), pygame.time.Clock(), 0.0, None, True
    while running and (seconds is None or elapsed < seconds):
        for e in pygame.event.get():
            if e.type == pygame.JOYDEVICEADDED and pad is None:
                pad = pygame.joystick.Joystick(e.device_index)
            elif e.type == pygame.JOYDEVICEREMOVED:
                pad = None
            elif e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
        dt = min(clock.tick(60) / 1000, 0.05)
        elapsed += dt
        held = pygame.key.get_pressed()
        desk = read_keys(held, wasd, (pygame.mouse.get_pressed()[0], *pygame.mouse.get_pos()))
        hands = read_pad(pad) if pad else Action()
        if bridge:
            game.step([hands if pad else read_keys(held, arrows), bridge.read()], dt)
        elif ai == "keyboard":
            game.step([hands if pad else read_keys(held, arrows), desk], dt)
        else:
            game.step([desk, hands], dt)
        screen.blit(pygame.surfarray.make_surface(game.render().swapaxes(0, 1)), (0, 0))
        pygame.display.flip()
    held = pygame.key.get_pressed()
    result = {
        "you": vars(game.score[0]),
        "ai": vars(game.score[1]),
        "holes": len(game.holes),
        "ship_lost": game.lost,
        "seconds": round(elapsed, 1),
        "keys_still_held": [n for n, k in wasd.items() if held[k]],
    }
    pygame.quit()
    if bridge:
        bridge.close()
    if log:
        Path(log).write_text(json.dumps(result), encoding="utf-8")
    return result
