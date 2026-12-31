"""Quick eyes for Ship of Fools: a few things that plain code can see in every picture.

The model takes seconds to look, which is too slow for a fight. These know the colors of the real
game, in the camera's 640x360 picture with the ship at its place in the middle.
"""

from __future__ import annotations

import numpy as np

SIZE = (360, 640)


def crab(rgb: np.ndarray) -> tuple[float, float] | None:
    """Where the big red crab is, if it has climbed onto the ship."""
    if rgb.shape[:2] != SIZE:
        return None
    p = rgb[88:258, 232:440].astype(np.int16)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    ys, xs = np.nonzero((r > 60) & (r < 185) & (r - g > 24) & (r - b > 4) & (g < 95))
    if len(ys) < 25:
        return None
    return float((np.median(xs) + 232) / 640), float((np.median(ys) + 88) / 360)


def health(rgb: np.ndarray) -> int:
    """How much white is in the ship's health marks. Full is about 68, sunk is nothing."""
    return int((rgb[22:34, 39:62].min(-1) > 200).sum())


STANDS = ((281, 143), (351, 143), (281, 211), (351, 211))
DECK = ((262, 160), (215, 175), (425, 165), (350, 185), (280, 190))
SLACK = (56, 40)  # how far from its place in a battle the ship may be, such as at the dock


def ship_shift(rgb: np.ndarray) -> tuple[int, int] | None:
    """How far the ship we're on is from its usual place, in pixels. None if we aren't on it.

    Goes by the blue stands and the pale deck. Sailors or a crab may hide one or two.
    """
    if rgb.shape[:2] != SIZE:
        return None
    small = rgb.reshape(90, 4, 160, 4, 3).mean((1, 3))
    small = (
        small + np.roll(small, 1, 0) + np.roll(small, 1, 1) + np.roll(small, (1, 1), (0, 1))
    ) / 4
    r, b = small[..., 0], small[..., 2]
    blue = (b > r + 15) & (b > 90) & (b < 215)
    pale = (r > 150) & (r - b >= 0) & (r - b < 45)
    best = None
    for dy in range(-SLACK[1], SLACK[1] + 1, 4):
        for dx in range(-SLACK[0], SLACK[0] + 1, 4):
            stands = sum(blue[(y + dy + 2) // 4, (x + dx + 2) // 4] for x, y in STANDS)
            deck = sum(pale[(y + dy + 2) // 4, (x + dx + 2) // 4] for x, y in DECK)
            if stands >= 3 and deck >= 4:
                rank = (-(stands + deck), abs(dx) + abs(dy))
                if best is None or rank < best[0]:
                    best = rank, (dx, dy)
    return best[1] if best else None


def on_ship(rgb: np.ndarray) -> bool:
    return ship_shift(rgb) is not None
