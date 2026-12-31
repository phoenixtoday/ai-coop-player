"""A small ship battle, so the whole agent can be tested without buying a game.

`PracticeShip` is the game. `PracticeAdapter` plays it from pixels and never reads its insides.
The rules follow Ship of Fools loosely: carry ammo to cannons, take a cannon to aim and fire,
fix holes with planks, and hit creatures that climb aboard.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

from ..capture import Frame
from ..controls import IDLE, Action, Bindings
from ..layout import Layout
from ..vision import blobs
from .base import Eyes, Thing
from .ship import SHOTS, ShipAdapter

TILE = 40
ROWS = [
    "    #######    ",
    "    #.....#    ",
    "    L.....R    ",
    "    #..A..#    ",
    "    #.....#    ",
    "    #..W..#    ",
    "    L.....R    ",
    "    #.....#    ",
    "    #######    ",
]
LEGEND = {"A": "ammo", "W": "plank", "L": "cannon", "R": "cannon"}
WIDTH, HEIGHT = len(ROWS[0]), len(ROWS)

TILES = {
    " ": (40, 95, 135), "#": (95, 65, 45), ".": (190, 150, 105),
    "A": (70, 70, 80), "W": (70, 70, 80), "L": (32, 32, 32), "R": (32, 32, 32),
}  # fmt: skip
CREW = [(40, 90, 250), (30, 210, 190)]
COLORS = {
    "enemy": (220, 40, 60), "boarder": (150, 230, 40), "hole": (10, 10, 60),
    "ammo": (255, 215, 0), "plank": (250, 245, 235), "loaded": (255, 130, 0),
    "ball": (0, 0, 0),
}  # fmt: skip

BINDINGS = Bindings(
    keys={
        "left": "a", "right": "d", "up": "w", "down": "s", "interact": "e", "drop": "q",
        "leave": "q", "fire": "mouse_left",
    },
    pad={"interact": "A", "drop": "B", "leave": "B", "fire": "X"},
    checked=True,
)  # fmt: skip


@dataclass
class Sailor:
    x: float
    y: float
    face: tuple[int, int] = (0, 1)
    held: str | None = None
    cannon: tuple[int, int] | None = None
    last: Action = IDLE


@dataclass
class Foe:
    x: float
    y: float
    hp: int = 2
    clock: float = 0.0


@dataclass
class Score:
    sunk: int = 0  # enemies sunk
    swatted: int = 0
    loaded: int = 0
    repaired: int = 0


@dataclass
class Ball:
    x: float
    y: float
    vx: float
    vy: float
    by: int
    life: float = 1.2


@dataclass
class PracticeShip:
    seed: int = 1
    crew: list[Sailor] = field(default_factory=lambda: [Sailor(5.5, 4.5), Sailor(9.5, 4.5)])

    SPEED, RADIUS = 4.2, 0.33
    HOLES_TO_SINK = 10

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        self.time = 0.0
        self.shots = {c: 0 for c in self._cells("LR")}
        self.foes: list[Foe] = []
        self.boarders: list[Foe] = []
        self.holes: set[tuple[int, int]] = set()
        self.balls: list[Ball] = []
        self.score = [Score(), Score()]
        self.lost = False
        self._next_foe, self._next_boarder = 1.0, 9.0

    @staticmethod
    def _cells(letters: str) -> list[tuple[int, int]]:
        return [(x, y) for y, r in enumerate(ROWS) for x, c in enumerate(r) if c in letters]

    @staticmethod
    def _tile(cell) -> str:
        x, y = cell
        return ROWS[y][x] if 0 <= y < HEIGHT and 0 <= x < WIDTH else " "

    def step(self, actions: list[Action], dt: float) -> None:
        self.time += dt
        self._sea(dt)
        for i, (who, action) in enumerate(zip(self.crew, actions, strict=True)):
            fresh = action.buttons - who.last.buttons
            if who.cannon is None:
                self._walk(i, who, action, dt)
            if fresh & {"drop", "leave"}:
                who.held = who.cannon = None
            if "interact" in fresh and who.cannon is None:
                self._interact(i, who)
            elif "fire" in fresh:
                self._fire(i, who, action)
            who.last = action
        self._fly(dt)

    def _sea(self, dt: float) -> None:
        if self.time > self._next_foe:
            self._next_foe = self.time + 3.5
            if len(self.foes) < 4:
                x = self.rng.choice([1.5, 2.5, WIDTH - 2.5, WIDTH - 1.5])
                self.foes.append(Foe(x, self.rng.uniform(1.2, HEIGHT - 1.2)))
        if self.time > self._next_boarder:
            self._next_boarder = self.time + 11
            x, y = self.rng.choice(self._free_deck())
            self.boarders.append(Foe(x + 0.5, y + 0.5, hp=1))
        for foe in self.foes:
            foe.clock += dt
            foe.y += 0.35 * math.sin(foe.clock * 1.3) * dt
            if foe.clock % 9 < dt and foe.clock > 1:
                self._hole(self.rng.choice(self._free_deck()))
        for b in self.boarders:
            b.clock += dt
            if b.clock % 7 < dt and b.clock > 1:
                self._hole((math.floor(b.x), math.floor(b.y)))

    def _free_deck(self):
        busy = {(math.floor(s.x), math.floor(s.y)) for s in self.crew} | self.holes
        busy |= {(math.floor(b.x), math.floor(b.y)) for b in self.boarders}
        return [c for c in self._cells(".") if c not in busy] or self._cells(".")

    def _hole(self, cell) -> None:
        self.holes.add(cell)
        self.lost = self.lost or len(self.holes) >= self.HOLES_TO_SINK

    def _walk(self, i: int, who: Sailor, action: Action, dt: float) -> None:
        mx, my = action.move
        size = math.hypot(mx, my)
        if size < 0.2:
            return
        sideways = abs(mx) > abs(my)
        who.face = (int(math.copysign(1, mx)), 0) if sideways else (0, int(math.copysign(1, my)))
        dx, dy = mx / size * self.SPEED * dt, my / size * self.SPEED * dt
        if self._free(i, who.x + dx, who.y):
            who.x += dx
        if self._free(i, who.x, who.y + dy):
            who.y += dy

    def _free(self, i: int, x: float, y: float) -> bool:
        r = self.RADIUS
        for cx in (x - r, x + r):
            for cy in (y - r, y + r):
                if self._tile((math.floor(cx), math.floor(cy))) != ".":
                    return False
        me, other = self.crew[i], self.crew[1 - i]
        now, then = (
            math.dist((me.x, me.y), (other.x, other.y)),
            math.dist((x, y), (other.x, other.y)),
        )
        return then >= 2 * r or then >= now

    def _interact(self, i: int, who: Sailor) -> None:
        cell = (math.floor(who.x + 0.75 * who.face[0]), math.floor(who.y + 0.75 * who.face[1]))
        tile, score = self._tile(cell), self.score[i]
        if tile in "AW" and who.held is None:
            who.held = LEGEND[tile]
        elif tile in "LR":
            if who.held == "ammo" and self.shots[cell] == 0:
                who.held, self.shots[cell] = None, SHOTS
                score.loaded += 1
            elif who.held is None and all(s.cannon != cell for s in self.crew):
                who.cannon = cell
        elif who.held == "plank" and cell in self.holes:
            who.held = None
            self.holes.remove(cell)
            score.repaired += 1

    def _fire(self, i: int, who: Sailor, action: Action) -> None:
        if who.cannon is None:
            if who.held is None:
                hx, hy = who.x + 0.8 * who.face[0], who.y + 0.8 * who.face[1]
                left = [b for b in self.boarders if math.dist((b.x, b.y), (hx, hy)) > 0.75]
                self.score[i].swatted += len(self.boarders) - len(left)
                self.boarders = left
            return
        x, y = who.cannon[0] + 0.5, who.cannon[1] + 0.5
        dx, dy = action.aim or action.move
        if action.point is not None:
            dx, dy = action.point[0] * WIDTH - x, action.point[1] * HEIGHT - y
        size, outward = math.hypot(dx, dy), -1 if self._tile(who.cannon) == "L" else 1
        if self.shots[who.cannon] and size > 0.2 and dx * outward > 0:
            self.shots[who.cannon] -= 1
            self.balls.append(Ball(x, y, 12 * dx / size, 12 * dy / size, i))

    def _fly(self, dt: float) -> None:
        for ball in self.balls:
            ball.x, ball.y, ball.life = ball.x + ball.vx * dt, ball.y + ball.vy * dt, ball.life - dt
            for foe in self.foes:
                if math.dist((ball.x, ball.y), (foe.x, foe.y)) < 0.55:
                    foe.hp -= 1
                    ball.life = 0
                    self.score[ball.by].sunk += foe.hp == 0
                    break
        self.balls = [b for b in self.balls if b.life > 0]
        self.foes = [f for f in self.foes if f.hp > 0]

    def render(self) -> np.ndarray:
        img = _background().copy()
        for x, y in self.holes:
            _dot(img, x + 0.5, y + 0.5, 0.42, COLORS["hole"])
        for (x, y), shots in self.shots.items():
            if shots:
                _dot(img, x + 0.5, y + 0.5, 0.3, COLORS["loaded"])
        for kind, group, size in (("enemy", self.foes, 0.5), ("boarder", self.boarders, 0.25),
                                  ("ball", self.balls, 0.14)):  # fmt: skip
            for thing in group:
                _dot(img, thing.x, thing.y, size, COLORS[kind])
        for who, color in zip(self.crew, CREW, strict=True):
            _dot(img, who.x, who.y, 0.36, color)
            if who.held:
                _dot(img, who.x, who.y, 0.17, COLORS[who.held])
        return img


_cached: list[np.ndarray] = []


def _background() -> np.ndarray:
    if not _cached:
        img = np.zeros((HEIGHT * TILE, WIDTH * TILE, 3), np.uint8)
        for y, row in enumerate(ROWS):
            for x, c in enumerate(row):
                img[y * TILE : (y + 1) * TILE, x * TILE : (x + 1) * TILE] = TILES[c]
        _cached.append(img)
    return _cached[0]


def _dot(img, x: float, y: float, r: float, color) -> None:
    h, w = img.shape[:2]
    cx, cy, rad = x * TILE, y * TILE, r * TILE
    x0, x1 = max(0, int(cx - rad)), min(w, int(cx + rad) + 2)
    y0, y1 = max(0, int(cy - rad)), min(h, int(cy + rad) + 2)
    if x0 < x1 and y0 < y1:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        img[y0:y1, x0:x1][(xx - cx) ** 2 + (yy - cy) ** 2 <= rad * rad] = color


class ColorEyes:
    """Finds things by their exact colors. Only good enough for the practice ship."""

    KINDS = ("enemy", "boarder", "hole", "loaded", "ammo", "plank")

    def look(self, frame: Frame) -> list[Thing]:
        step = max(1, frame.rgb.shape[1] // (WIDTH * 10))  # ten samples across a tile
        rgb = frame.rgb[::step, ::step].astype(np.int16)
        out = []
        for kind in self.KINDS:
            mask = np.abs(rgb - np.array(COLORS[kind], np.int16)).max(-1) < 24
            if mask.any():
                out += [Thing(kind, x, y) for x, y in blobs(mask, step=1)]
        return out


class PracticeAdapter(ShipAdapter):
    """With its own color eyes it sees everything. With a model's eyes it plays like the real
    game: the model sees enemies, boarders and holes, and we remember the rest."""

    briefing = (
        ShipAdapter.briefing
        + " How things look: enemies are red circles on the blue sea. Boarders "
        "are small lime green circles on the light brown deck. Holes are black circles on the "
        "light brown deck. You are the turquoise circle and your partner is the blue one. Black "
        "rectangles at the edge are cannons and gray squares are boxes."
    )
    name = "practice"

    def __init__(self, eyes: Eyes | None = None) -> None:
        corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
        layout = Layout("practice", ROWS, LEGEND, corners, True, WIDTH / HEIGHT)
        super().__init__(layout, BINDINGS, eyes or ColorEyes())
        self.sees_state = eyes is None
