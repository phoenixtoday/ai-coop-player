"""Fast, game-independent vision that needs no trained model.

Finding "which one is me" is the first thing a player 2 has to solve. The trick here is
the one people use: wiggle the stick and see who moves with it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _blur(img: np.ndarray, r: int) -> np.ndarray:
    """Box blur with radius r, by cumulative sums."""
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(img, pad), axis=axis)
        n = c.shape[axis]
        hi, lo = np.arange(2 * r + 1, n), np.arange(0, n - 2 * r - 1)
        img = np.take(c, hi, axis=axis) - np.take(c, lo, axis=axis)
    return img / (2 * r + 1) ** 2


@dataclass(frozen=True)
class Me:
    x: float
    y: float
    color: tuple[int, int, int]


def find_me(lefts: list[np.ndarray], rights: list[np.ndarray], min_score: float = 6.0) -> Me | None:
    """Locate our character from frames taken after pushing left and after pushing right.

    Things that differ between the two groups but stay the same inside each group moved
    with our input. A partner or an animation varies inside the groups too, and cancels out.
    Returns None when nothing clearly followed the input.
    """
    if len(lefts) < 2 or len(rights) < 2:
        raise ValueError("need at least two frames of each push")
    ls = np.stack(lefts).astype(np.float32)
    rs = np.stack(rights).astype(np.float32)
    between = np.abs(ls.mean(0) - rs.mean(0)).max(-1)
    within = (np.ptp(ls, axis=0) + np.ptp(rs, axis=0)).max(-1)
    score = np.clip(between - within, 0, None)
    h, w = score.shape
    r = max(3, w // 40)
    smooth = _blur(score, r)
    if smooth.max() < min_score:
        return None
    py, px = np.unravel_index(int(smooth.argmax()), smooth.shape)
    y0, y1 = max(0, py - 2 * r), min(h, py + 2 * r + 1)
    # Wide enough to hold both places we stood: the left one and the right one.
    x0, x1 = max(0, px - w // 6), min(w, px + w // 6 + 1)
    local = score[y0:y1, x0:x1]
    ys, xs = np.nonzero(local > 0.4 * local.max())
    ys, xs = ys + y0, xs + x0
    cx, cy = (xs.min() + xs.max()) / 2, ys.mean()
    # In the "left" frames we stand on the left side of the changed area, and vice versa.
    west, east = xs < cx, xs > cx
    pixels = np.concatenate([ls[-1][ys[west], xs[west]], rs[-1][ys[east], xs[east]]])
    if len(pixels) == 0:
        return None
    bins = (pixels // 24).astype(int)
    keys = bins[:, 0] * 10000 + bins[:, 1] * 100 + bins[:, 2]
    values, counts = np.unique(keys, return_counts=True)
    color = np.median(pixels[keys == values[counts.argmax()]], axis=0)
    # The last push was to the left, so that's where we are now.
    here_x = xs[west].mean() if west.any() else cx
    return Me(float(here_x / w), float(cy / h), tuple(int(c) for c in color))


class ColorTracker:
    """Follows a character by its color, near where it was last seen."""

    def __init__(self, me: Me, tolerance: int = 40, reach: float = 0.12) -> None:
        self.color = np.array(me.color, np.int16)
        self.pos = (me.x, me.y)
        self.tolerance, self.reach = tolerance, reach
        self.lost = 0

    def update(self, rgb: np.ndarray) -> tuple[float, float] | None:
        h, w = rgb.shape[:2]
        x, y = self.pos
        x0, x1 = int(max(0, (x - self.reach) * w)), int(min(w, (x + self.reach) * w) + 1)
        y0, y1 = int(max(0, (y - self.reach) * h)), int(min(h, (y + self.reach) * h) + 1)
        ys, xs = self._matches(rgb[y0:y1, x0:x1])
        if len(ys) >= 12:
            self.pos = (float((xs.mean() + x0) / w), float((ys.mean() + y0) / h))
        elif self.lost > 10 and len((found := self._matches(rgb))[0]) >= 12:
            ys, xs = found  # lost for a while: search everywhere
            self.pos = (float(xs.mean() / w), float(ys.mean() / h))
        else:
            self.lost += 1
            return None
        self.lost = 0
        return self.pos

    def _matches(self, rgb: np.ndarray):
        return np.nonzero(np.abs(rgb.astype(np.int16) - self.color).max(-1) < self.tolerance)


class Follower:
    """Follows one thing from picture to picture by matching the patch around it.

    A model names things but takes a second to answer. This keeps up in under a millisecond.
    """

    WIDTH, HALF, REACH = 320, 6, 9  # picture width used, half a patch, how far to look

    def __init__(self, frame, thing, limit: float = 38.0) -> None:
        self.thing, self.limit, self.t, self.lost = thing, limit, frame.t, False
        self._misses = 0
        small = self._shrink(frame.rgb)
        x, y = self._pixel(small)
        self._patch = self._around(small, x, y, 0)[0][::2, ::2]

    def _shrink(self, rgb: np.ndarray) -> np.ndarray:
        step = max(1, round(rgb.shape[1] / self.WIDTH))
        return rgb[::step, ::step]

    def _pixel(self, small: np.ndarray) -> tuple[int, int]:
        h, w = small.shape[:2]
        x = min(max(int(self.thing.x * w), self.HALF), w - self.HALF - 1)
        return x, min(max(int(self.thing.y * h), self.HALF), h - self.HALF - 1)

    def _around(self, small: np.ndarray, x: int, y: int, reach: int):
        """The part of the picture around a pixel, and where that part starts."""
        x0, y0 = max(0, x - self.HALF - reach), max(0, y - self.HALF - reach)
        part = small[y0 : y + self.HALF + reach + 1, x0 : x + self.HALF + reach + 1]
        return part.astype(np.int16), x0, y0

    def update(self, frame) -> None:
        if self.lost or frame.t <= self.t:
            return
        self.t = frame.t
        small, side = self._shrink(frame.rgb), 2 * self.HALF + 1
        x, y = self._pixel(small)
        part, x0, y0 = self._around(small, x, y, self.REACH)
        windows = np.lib.stride_tricks.sliding_window_view(part, (side, side), (0, 1))
        apart = np.abs(windows[..., ::2, ::2] - self._patch.transpose(2, 0, 1)).mean((2, 3, 4))
        # Among equally good matches, prefer the nearest: most things barely move in a tick.
        xs = np.arange(apart.shape[1]) + x0 + self.HALF
        ys = np.arange(apart.shape[0]) + y0 + self.HALF
        far = np.hypot(xs - x, (ys - y)[:, None])
        by, bx = np.unravel_index(int((apart + 0.3 * far).argmin()), apart.shape)
        if apart[by, bx] > self.limit:
            self._misses += 1
            self.lost = self._misses > 6
            return
        self._misses = 0
        h, w = small.shape[:2]
        self.thing = self.thing._replace(x=(xs[bx] + 0.5) / w, y=(ys[by] + 0.5) / h)


def blobs(mask: np.ndarray, step: int = 4, least: int = 2) -> list[tuple[float, float]]:
    """Centers of separate patches in a yes/no picture, as fractions of its size."""
    small = mask[::step, ::step]
    todo = set(zip(*(a.tolist() for a in np.nonzero(small)), strict=True))
    out = []
    while todo:
        patch, edge = [], [todo.pop()]
        while edge:
            y, x = edge.pop()
            patch.append((y, x))
            for near in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if near in todo:
                    todo.remove(near)
                    edge.append(near)
        if len(patch) >= least:
            ys, xs = zip(*patch, strict=True)
            h, w = small.shape
            out.append(((sum(xs) / len(xs) + 0.5) / w, (sum(ys) / len(ys) + 0.5) / h))
    return sorted(out)


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 matrix that maps four src points onto four dst points."""
    rows = []
    for (x, y), (u, v) in zip(src, dst, strict=True):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    return np.linalg.svd(np.array(rows, float))[2][-1].reshape(3, 3)


def project(m: np.ndarray, x: float, y: float) -> tuple[float, float]:
    u, v, s = m @ np.array([x, y, 1.0])
    return float(u / s), float(v / s)
