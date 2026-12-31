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
WIDE = (120, 100)  # the same, if we know we're aboard but someone is still on the pier


def ship_shift(rgb: np.ndarray, slack: tuple[int, int] = SLACK) -> tuple[int, int] | None:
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
    wide, high = slack[0] // 4, slack[1] // 4

    def count(mask: np.ndarray, spots) -> np.ndarray:
        """For each shift, how many of the spots have the right color."""
        room = np.pad(mask, ((high, high), (wide, wide))).astype(np.int8)
        total = np.zeros((2 * high + 1, 2 * wide + 1), np.int8)
        for x, y in spots:
            top, left = (y + 2) // 4, (x + 2) // 4
            total += room[top : top + 2 * high + 1, left : left + 2 * wide + 1]
        return total

    stands, deck = count(blue, STANDS), count(pale, DECK)
    ys, xs = np.nonzero((stands >= 3) & (deck >= 4))
    if not len(ys):
        return None
    dx, dy = (xs - wide) * 4, (ys - high) * 4
    n = np.lexsort((abs(dx) + abs(dy), -(stands + deck)[ys, xs]))[0]
    return int(dx[n]), int(dy[n])


def on_ship(rgb: np.ndarray) -> bool:
    return ship_shift(rgb) is not None
