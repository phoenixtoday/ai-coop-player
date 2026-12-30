"""The ship's deck as a grid, and where that grid sits on the screen.

The camera may look down at an angle, which makes the deck a trapezoid on screen. Four corner
points are enough to convert between the two.
"""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .vision import homography, project

Cell = tuple[int, int]  # (column, row)

FLOOR = "."
WALL = "#"
VOID = " "  # sea


@dataclass
class Layout:
    name: str
    rows: list[str]
    legend: dict[str, str]  # letter -> station kind, such as {"A": "ammo"}
    # Screen position of the grid's corners: top left, top right, bottom right, bottom left.
    corners: list[tuple[float, float]]
    checked: bool = False  # a person has confirmed this layout against the real game
    aspect: float = 16 / 9  # the picture's width divided by its height
    _to_screen: np.ndarray = field(init=False, repr=False)
    _to_grid: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.rows or len({len(r) for r in self.rows}) != 1:
            raise ValueError("every row of a layout needs the same length")
        if len(self.corners) != 4:
            raise ValueError("a layout needs four corners")
        unknown = {c for r in self.rows for c in r} - set(self.legend) - {FLOOR, VOID, WALL}
        if unknown:
            raise ValueError(f"letters missing from the legend: {sorted(unknown)}")
        w, h = self.size
        grid = np.array([(0, 0), (w, 0), (w, h), (0, h)], float)
        screen = np.array(self.corners, float)
        self._to_screen = homography(grid, screen)
        self._to_grid = homography(screen, grid)

    @property
    def size(self) -> tuple[int, int]:
        return len(self.rows[0]), len(self.rows)

    @classmethod
    def load(cls, path: str | Path) -> Layout:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            d["name"],
            d["rows"],
            d["legend"],
            [tuple(c) for c in d["corners"]],
            bool(d.get("checked", False)),
            float(d.get("aspect", 16 / 9)),
        )

    def save(self, path: str | Path) -> None:
        d = {
            "name": self.name,
            "checked": self.checked,
            "aspect": self.aspect,
            "rows": self.rows,
            "legend": self.legend,
            "corners": self.corners,
        }
        Path(path).write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")

    def to_screen(self, x: float, y: float) -> tuple[float, float]:
        return project(self._to_screen, x, y)

    def to_grid(self, x: float, y: float) -> tuple[float, float]:
        return project(self._to_grid, x, y)

    def is_floor(self, cell: Cell) -> bool:
        (x, y), (w, h) = cell, self.size
        return 0 <= x < w and 0 <= y < h and self.rows[y][x] == FLOOR

    def stations(self, kind: str) -> list[Cell]:
        return [
            (x, y)
            for y, row in enumerate(self.rows)
            for x, c in enumerate(row)
            if self.legend.get(c) == kind
        ]

    def spots(self, station: Cell) -> list[Cell]:
        """Floor cells from which a sailor can reach a station."""
        x, y = station
        around = [(x, y + 1), (x, y - 1), (x + 1, y), (x - 1, y)]
        return [c for c in around if self.is_floor(c)]

    def path(self, start: Cell, goal: Cell, avoid: set[Cell] = frozenset()) -> list[Cell] | None:
        """Shortest walk from start to goal (A*), without start. None if there is no way."""
        frontier = [(0, 0, start)]
        came: dict[Cell, Cell | None] = {start: None}
        cost = {start: 0}
        while frontier:
            _, spent, cell = heapq.heappop(frontier)
            if cell == goal:
                out = []
                while cell != start:
                    out.append(cell)
                    cell = came[cell]
                return out[::-1]
            if spent > cost[cell]:
                continue
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nxt = (cell[0] + dx, cell[1] + dy)
                if not self.is_floor(nxt) or nxt in avoid:
                    continue
                if spent + 1 < cost.get(nxt, 1 << 30):
                    cost[nxt] = spent + 1
                    came[nxt] = cell
                    guess = abs(nxt[0] - goal[0]) + abs(nxt[1] - goal[1])
                    heapq.heappush(frontier, (spent + 1 + guess, spent + 1, nxt))
        return None
