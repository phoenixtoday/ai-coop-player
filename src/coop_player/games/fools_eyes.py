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


def on_ship(rgb: np.ndarray) -> bool:
    """The ship at its place in the middle: its blue stands and its pale deck, where they belong."""
    if rgb.shape[:2] != SIZE:
        return False

    def color(x: int, y: int) -> np.ndarray:
        return rgb[y - 5 : y + 6, x - 5 : x + 6].reshape(-1, 3).mean(0)

    stands = [color(x, y) for x in (281, 351) for y in (143, 211)]
    deck = [color(*at) for at in ((262, 160), (215, 175), (425, 165), (350, 185), (280, 190))]
    blue = sum(c[2] > c[0] + 15 and 90 < c[2] < 215 for c in stands)
    pale = sum(c[0] > 150 and 0 <= c[0] - c[2] < 45 for c in deck)
    return blue >= 3 and pale >= 4  # sailors or a crab may hide one or two
