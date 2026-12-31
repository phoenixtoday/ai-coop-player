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
WATER = ((250, 262), (390, 262), (150, 85), (560, 160), (420, 100))  # around the ship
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
    water = (b > r + 30) & (b > 90)
    ys, xs = np.nonzero((stands >= 3) & (deck >= 4) & (count(water, WATER) >= 3))
    if not len(ys):
        return None
    dx, dy = (xs - wide) * 4, (ys - high) * 4
    n = np.lexsort((abs(dx) + abs(dy), -(stands + deck)[ys, xs]))[0]
    return int(dx[n]), int(dy[n])


def on_ship(rgb: np.ndarray) -> bool:
    return ship_shift(rgb) is not None


def _share(mask: np.ndarray, high: int, wide: int) -> np.ndarray:
    """How much of the window around each pixel is set."""
    sums = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), np.int32)
    sums[1:, 1:] = mask.cumsum(0).cumsum(1)
    total = sums[high:, wide:] - sums[:-high, wide:] - sums[high:, :-wide] + sums[:-high, :-wide]
    out = np.zeros(mask.shape, np.float32)
    top, left = high // 2, wide // 2
    out[top : top + total.shape[0], left : left + total.shape[1]] = total / (high * wide)
    return out


def _spots(share: np.ndarray, least: float, apart: int, most: int = 4) -> list[tuple[int, int]]:
    share, found = share.copy(), []
    while len(found) < most and share.max() >= least:
        best = share >= share.max() - 0.02
        ys, xs = np.nonzero(best)
        near = np.hypot(ys - ys[0], xs - xs[0]) < apart
        y, x = int(ys[near].mean()), int(xs[near].mean())
        found.append((x, y))
        share[max(0, y - apart) : y + apart + 1, max(0, x - apart) : x + apart + 1] = 0
    return found


def on_deck(rgb: np.ndarray, shift: tuple[int, int] = (0, 0)) -> dict[str, list]:
    """Holes and planks on the deck, as shares of the picture. Quicker than the model, and it
    doesn't make things up."""
    left, top, right, bottom = 160 + shift[0], 128 + shift[1], 470 + shift[0], 206 + shift[1]
    left, top = max(0, left), max(0, top)
    p = rgb[top:bottom, left:right].astype(np.int16)
    if p.shape[0] < 30 or p.shape[1] < 60:
        return {"hole": [], "plank": []}
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    dark = (r < 100) & (g < 95) & (b < 105) & (abs(r - b) < 25)
    wood = (r > 95) & (r < 188) & (r - g >= 13) & (r - g < 50) & (r - b >= 14) & (g - b < 30)
    pier = _share(wood, 25, 25) > 0.55  # boards all over, rather than one plank
    out = {}
    for kind, spots in (
        ("hole", _spots(_share(dark, 11, 13), 0.86, 14)),
        ("plank", _spots(np.where(pier, 0, _share(wood, 7, 9)), 0.68, 14)),
    ):
        out[kind] = [((x + left) / 640, (y + top) / 360) for x, y in spots]
    return out


def docked(rgb: np.ndarray, shift: tuple[int, int]) -> bool:
    """Is the red pier behind the ship?"""
    left, top = 296 + shift[0], max(0, 100 + shift[1])
    p = rgb[top : max(0, 128 + shift[1]), left : left + 44].reshape(-1, 3).astype(np.int16)
    if len(p) < 300:
        return False
    r, g, b = p[:, 0], p[:, 1], p[:, 2]
    return float(((r > 70) & (r - g > 18) & (r - b > 5)).mean()) > 0.5


def shot(rgb: np.ndarray, to: tuple[float, float]) -> tuple[float, float] | None:
    """The glowing thing that's flying at us: the part of it that's nearest to where it lands."""
    p = rgb[::2, ::2].astype(np.int16)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    ys, xs = np.nonzero((r > 235) & (r - g > 35) & (r - b > 25) & (g > 90))
    if len(ys) < 6:
        return None
    n = np.hypot(xs * 2 - to[0] * 640, ys * 2 - to[1] * 360).argmin()
    return float(xs[n] * 2 / 640), float(ys[n] * 2 / 360)


_TURN = np.linspace(0, 2 * np.pi, 28, endpoint=False)


def _ring_points(size: float) -> list[tuple[int, int]]:
    return [
        (round(8.0 * size * float(np.sin(a))), round(11.3 * size * float(np.cos(a)))) for a in _TURN
    ]


def landing(rgb: np.ndarray, shift: tuple[int, int] = (0, 0)) -> tuple[float, float] | None:
    """The bright ring on the deck where something thrown at us is about to land."""
    left, top, right, bottom = 160 + shift[0], 126 + shift[1], 470 + shift[0], 212 + shift[1]
    edge = 18
    if left < edge or top < edge or right > 640 - edge or bottom > 360 - edge:
        return None
    p = rgb[top - edge : bottom + edge, left - edge : right + edge, 1].astype(np.float32)
    high, wide = bottom - top, right - left

    def around(size: float) -> np.ndarray:
        """The green at each point of an ellipse of this size, for each place it could be."""
        spots = _ring_points(size)
        return np.stack(
            [p[edge + y : edge + y + high, edge + x : edge + x + wide] for y, x in spots]
        )

    # A thin bright line all the way round, with bare deck inside.
    line = np.maximum(around(0.95), around(1.06))
    beside = np.maximum(around(0.74), around(1.28))
    middle = around(0.5)
    lit = (line > beside + 5).mean(0)
    bare = ((middle > 150) & (middle < 222)).mean(0)
    score = np.where(bare > 0.7, lit, 0)
    if score.max() < 0.72:
        return None
    ys, xs = np.nonzero(score > score.max() - 0.04)
    near = np.hypot(ys - ys[0], xs - xs[0]) < 8
    return float((xs[near].mean() + left) / 640), float((ys[near].mean() + top) / 360)
