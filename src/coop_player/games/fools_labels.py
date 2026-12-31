"""Finds the little labels Ship of Fools shows beside a sailor, such as "Repair" or "Pick Up".

They say what a button would do right here. The key's symbol is on the left of the word for the
interact button and on its right for the pick-up button, so the side alone tells which to press.
The word itself is too small for the model to read reliably, and what it means follows from where
we are and what we carry.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from .fools_eyes import SIZE

BAR, HIGH = 16, 7  # the part of the word that's always covered by its bar, in pixels
SHORT = 8  # the same for "Use", the shortest word


class Label(NamedTuple):
    x: float  # the middle of the key's symbol, as a share of the picture
    y: float
    command: str  # what to press: interact or pick_up


def _windows(mask: np.ndarray, high: int, wide: int) -> np.ndarray:
    """For each place, how much of the window with its top left corner there is set."""
    sums = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), np.int32)
    sums[1:, 1:] = mask.cumsum(0).cumsum(1)
    total = sums[high:, wide:] - sums[:-high, wide:] - sums[high:, :-wide] + sums[:-high, :-wide]
    out = np.zeros(mask.shape, np.float32)
    out[: total.shape[0], : total.shape[1]] = total / (high * wide)
    return out


def _bar(side: np.ndarray) -> float:
    """How much like a label's beige bar with a dark word on it. 0 if it isn't one."""
    if side.shape[0] != HIGH or side.shape[1] not in (BAR + 2, SHORT + 2):
        return 0.0
    r, g, b = np.median(side.reshape(-1, 3), 0)
    if r < 170 or r - b < 9 or not 2 <= r - g <= 30 or side[..., 0].std() < 10:
        return 0.0
    return float(r - b)


def labels(rgb: np.ndarray, near: tuple[float, float], reach: int = 60) -> list[Label]:
    """The labels around a place, nearest first."""
    if rgb.shape[:2] != SIZE:
        return []
    cx, cy = int(near[0] * 640), int(near[1] * 360)
    x0, y0 = max(0, cx - reach - 40), max(0, cy - 50)
    p = rgb[y0 : max(0, cy + 50), x0 : max(0, cx + reach + 40)].astype(np.int16)
    if p.shape[0] < 20 or p.shape[1] < 60:
        return []
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    key = _windows((r > 222) & (g > 218) & (b > 165) & (r - b > 8), HIGH, 7)
    found = []
    for _ in range(8):
        y, x = (int(v) for v in np.unravel_index(int(key.argmax()), key.shape))
        if key[y, x] < 0.4:
            break
        key[max(0, y - 9) : y + 10, max(0, x - 12) : x + 13] = 0
        right = _bar(p[y : y + HIGH, x + 9 : x + 11 + BAR])
        right = right or _bar(p[y : y + HIGH, x + 9 : x + 11 + SHORT])
        left = _bar(p[y : y + HIGH, max(0, x - BAR - 4) : max(0, x - 2)])
        if not right and not left:
            continue
        command = "interact" if right >= left else "pick_up"
        at = ((x0 + x + 3) / 640, (y0 + y + 3) / 360)
        away = math.hypot((at[0] - near[0]) * 640, (at[1] - near[1]) * 360)
        if away <= reach:
            found.append((away, Label(*at, command)))
    found.sort(key=lambda f: f[0])
    return [label for _, label in found]
