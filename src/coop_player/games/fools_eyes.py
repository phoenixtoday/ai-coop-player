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
