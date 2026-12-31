"""Quick eyes for Ship of Fools: a few things that plain code can see in every picture.

The model takes seconds to look, which is too slow for a fight. These know the colors of the real
game, in the camera's 640x360 picture with the ship at its place in the middle.
"""

from __future__ import annotations

import numpy as np

SIZE = (360, 640)


def crab(rgb: np.ndarray) -> tuple[float, float] | None:
    """Where the body of the big red crab is, if it has climbed onto the ship, bow and stern too."""
    at = crab_anywhere(rgb)
    if at is None or not (0.25 < at[0] < 0.744 and 0.178 < at[1] < 0.633):
        return None  # it stands in the water, out of reach, and throws things
    return at


def _glow(rgb: np.ndarray) -> np.ndarray:
    """The side of the ship, if it has the glowing marks of damage. They look like a crab, or like
    a sailor's purple hood."""
    out = np.zeros(rgb.shape[:2], bool)
    side = (slice(203, 242), slice(215, 480))
    r, g, b = (rgb[side][..., c].astype(np.int16) for c in range(3))
    out[side] = ((r > 170) & (g < 110) & (r - g > 90) & (r - b > 40)).sum() > 100
    return out


def spiders(rgb: np.ndarray) -> list[tuple[float, float]]:
    """The heads of the big spiders in the green waters. They go by the water lily on their back,
    lilac above its leaves, which shows from all sides."""
    picture, strange = plain(rgb)
    if not strange:
        return []
    left, top = 100, 16
    p = picture[top:330, left:600].astype(np.int16)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    lily = (r - g > 12) & (r - g < 45) & (b - g > 1) & (b - g < 50) & (abs(r - b) < 30)
    lily &= (r > 85) & (r < 200)
    leaves = _share((r - b > 30) & (abs(r - g) < 22) & (r > 60) & (r < 150), 13, 21)
    below = np.zeros_like(leaves)
    below[:-20] = leaves[20:]
    share = np.where(below > 0.25, _share(lily, 13, 15), 0)
    return [((x + left) / 640, (y + top + 38) / 360) for x, y in _spots(share, 0.5, 40, 3)]


def _around_ship(rgb: np.ndarray, shift: tuple[int, int]) -> np.ndarray:
    """The water, without the ship, the icons, our own crosshair and the red edge of danger."""
    out = _share(rgb.min(-1) > 205, 37, 37) < 0.03
    dx, dy = shift
    edge = rgb[2:14, 200:440].reshape(-1, 3).mean(0)
    if edge[0] - edge[1] > 40:
        out[:30] = False
    out[:16] = out[-14:] = False
    out[:, :100] = out[:, -30:] = False  # a lamp by the first stop looks like a fly
    out[:72, 585:] = False
    out[max(0, 92 + dy) : max(0, 246 + dy), max(0, 150 + dx) : 530 + dx] = False
    return out


def flies(rgb: np.ndarray, shift: tuple[int, int] = (0, 0)) -> list[tuple[float, float]]:
    """The big flies over the green waters: pale wings and eyes next to a brown body."""
    if not plain(rgb)[1]:
        return []
    r, g, b = (rgb[..., c].astype(np.int16) for c in range(3))
    pale = (g > 92) & (b * 10 > g * 5.7) & (r * 10 > g * 8) & (b <= g)
    body = (r > g + 9) & (r * 10 < g * 17) & (r > 50) & (r < 160) & (b < g)
    share = _share(pale, 13, 21)
    share[(_share(body, 17, 21) <= 0.05) | ~_around_ship(rgb, shift)] = 0
    return [(x / 640, y / 360) for x, y in _spots(share, 0.085, 26, 5)]


def red_frogs(rgb: np.ndarray, shift: tuple[int, int] = (0, 0)) -> list[tuple[float, float]]:
    """The big red ones that sit on a lily pad and look angry."""
    if not plain(rgb)[1]:
        return []
    r, g, b = (rgb[..., c].astype(np.int16) for c in range(3))
    red = (r * 100 > g * 165) & (r > 55) & (b <= g + 8)
    eyes = (g > 95) & (b * 2 > g) & (r > g - 12)
    share = _share(red, 17, 39)
    share[(_share(eyes, 17, 45) <= 0.02) | ~_around_ship(rgb, shift)] = 0
    return [(x / 640, y / 360) for x, y in _spots(share, 0.22, 40, 3)]


def wheel_waits(rgb: np.ndarray, shift: tuple[int, int] = (0, 0)) -> bool:
    """A small white arrow hangs over the wheel when there's nothing left to do but go on."""
    x, y = WHEEL[0] + shift[0], WHEEL[1] - 30 + shift[1]
    if y < 10 or not 12 < x < 628:
        return False
    return 4 <= int((rgb[y - 9 : y + 10, x - 11 : x + 12].min(-1) > 170).sum()) <= 30


def frogs(rgb: np.ndarray, shift: tuple[int, int] = (0, 0)) -> list[tuple[float, float]]:
    """The brown frogs that hop about on the deck in the green waters."""
    picture, strange = plain(rgb)
    if not strange:
        return []
    dx, dy = shift
    left, top = max(0, 160 + dx), max(0, 130 + dy)
    p = picture[top : 206 + dy, left : 460 + dx].astype(np.int16)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    brown = (r > 105) & (r < 215) & (r - g > 18) & (g - b > 18) & (r - b > 50)
    spots = _spots(_share(brown, 7, 13), 0.5, 14, 6)
    spots = [(x + left - dx, y + top - dy) for x, y in spots]
    # Not the railing above the main deck, nor what grows on the outside of the bow.
    return [
        ((x + dx) / 640, (y + dy) / 360)
        for x, y in spots
        if x > 172 and (y > 147 or not 235 < x < 400) and (x < 400 or y < 192 - (x - 400) / 4)
    ]


def crab_anywhere(rgb: np.ndarray) -> tuple[float, float] | None:
    if rgb.shape[:2] != SIZE:
        return None
    left, top, right, bottom = 135, 50, 545, 264
    p = rgb[top:bottom, left:right].astype(np.int16)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    # Wood has less blue than green in it.
    red = (r > 60) & (r < 170) & (r - g > 14) & (r - b > 1) & (b >= g - 3) & (g < 118)
    red[_glow(rgb)[top:bottom, left:right]] = False
    body = red & (_share(red, 17, 21) > 0.42)
    ys, xs = np.nonzero(body)
    if len(ys) < 45:
        return None
    return float((np.median(xs) + left) / 640), float((np.median(ys) + top) / 360)


def sailors(rgb: np.ndarray, shift: tuple[int, int] = (0, 0)) -> dict[str, tuple[float, float]]:
    """The heads of the two sailors on the ship: the green fish and the pale blue one."""
    rgb, strange = plain(rgb)
    left, top = max(0, 136 + shift[0]), max(0, 78 + shift[1])
    p = rgb[top : 238 + shift[1], left : 510 + shift[0]].astype(np.int16)
    if p.shape[0] < 60 or p.shape[1] < 100:
        return {}
    r, g, b = p[..., 0], p[..., 1], p[..., 2]

    def blank(mask: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
        x0, x1 = (max(0, x + shift[0] - left) for x in (x0, x1))
        y0, y1 = (max(0, y + shift[1] - top) for y in (y0, y1))
        mask[y0:y1, x0:x1] = False

    # From behind, the fish is purple.
    fish = ((g > r + 18) & (g > b + 22) & (g > 125)) | ((r > g + 14) & (b > g + 26) & (r > 85))
    face = (r > 195) & (r < 238) & (g > 236) & (b > 228) & (g > r + 14)
    redder, bluer = g - r, b - g  # the water is much less red than hair
    hair = (redder > 20) & (redder < 48) & (bluer > 10) & (bluer < 34) & (g > 125) & (b < 225)
    if strange:  # undoing the light isn't exact, so be less strict
        fish = ((g > r + 18) & (g > b + 10) & (g > 125) & (r > 95)) | (
            (r > g + 14) & (b > g + 20) & (r > 85) & (r < 215)
        )
        hair = (g > r + 18) & (b > g - 8) & (g > 135) & (r > 75) & (b > r + 20)
        fish |= (r - g > 36) & (b > g - 5) & (r > 115) & (r < 215)  # his hood, from behind
        fish[196 + shift[1] - top :] = False  # what grows on the hull
    for x, y in STANDS:  # their tops have the color of hair
        blank(hair, x - 12, y - 22, x + 13, y + 14)
    fish[_glow(rgb)[top : top + p.shape[0], left : left + p.shape[1]]] = False
    for mask in (fish, face, hair):
        blank(mask, 166, 96, 200, 128)  # Clarity glows
    if strange:  # a totem's beam has the color of hair, but goes from top to bottom
        beam = _share(((b > r + 25) & (g > r + 25) & (g > 90)), 61, 5) > 0.8
        beam = beam.any(0)
        for off in (-6, 6):
            beam = beam | np.roll(beam, off)
        face[:, beam] = hair[:, beam] = False
    out = {}
    for name, mask, high, least in (
        ("green", fish, 9, 0.5),
        ("blue", face | hair, 15, 0.34 if strange else 0.42),
    ):
        share = _share(mask, high, 11)
        y, x = np.unravel_index(int(share.argmax()), share.shape)
        if share[y, x] > least:
            out[name] = (float((x + left) / 640), float((y + top) / 360))
    # In town the first player can change into someone else: white, with red hair.
    mane = (r > 185) & (r - g > 45) & (r - g < 150) & (r - b > 25) & (g > 60)
    white = _share(p.min(-1) > 225, 9, 9)
    below = np.zeros_like(white)
    below[:-12] = white[12:]
    share = np.where(below > 0.3, _share(mane, 9, 13), 0)
    y, x = np.unravel_index(int(share.argmax()), share.shape)
    if share[y, x] > 0.45:
        out["green"] = (float((x + left) / 640), float((y + top) / 360))
    return out


def redhead(rgb: np.ndarray) -> tuple[float, float] | None:
    """The head of the white one with red hair, ashore, where the whole picture counts."""
    p = rgb.astype(np.int16)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    mane = (r > 150) & (r - g > 45) & (r - b > 45) & (g > 50)
    if not mane.any():
        return None
    white = _share(p.min(-1) > 200, 9, 9)
    below = np.zeros_like(white)
    below[:-12] = white[12:]
    share = np.where(below > 0.25, _share(mane, 9, 13), 0)
    y, x = np.unravel_index(int(share.argmax()), share.shape)
    return (float(x / rgb.shape[1]), float(y / rgb.shape[0])) if share[y, x] > 0.45 else None


def health(rgb: np.ndarray) -> int:
    """How much white is in the ship's health marks. Full is about 68, sunk is nothing."""
    return int((rgb[22:34, 39:62].min(-1) > 200).sum())


PEDESTALS = ((248, 177), (315, 177), (384, 177))  # the round ones along the middle
STANDS = ((281, 143), (351, 143), (281, 211), (351, 211))
HARPOONS = (191, 160)  # the foot of their bucket
WHEEL = (466, 160)
DECK = ((262, 160), (215, 175), (425, 165), (350, 185), (280, 190))
WATER = ((250, 262), (390, 262), (150, 85), (560, 160), (420, 100))  # around the ship
SLACK = (56, 40)  # how far from its place in a battle the ship may be, such as at the dock
WIDE = (120, 100)  # the same, if we know we're aboard but someone is still on the pier


DECK_COLOR = np.array((190.0, 181.0, 182.0))  # in plain light
GREEN_WATERS = np.array((145.0, 166.0, 98.0))  # the deck's color in the Forgotten Waters
_last_light: tuple = (None, None)
_known_deck: np.ndarray | None = None  # its color in the strange light we're in


def _strange_light(rgb: np.ndarray) -> np.ndarray | None:
    """What to multiply the colors by to get plain light, on a ship at its usual place in waters
    that tint everything. None in plain light, or if this isn't the ship. Goes by the layout: an
    even deck, with darker round plates on it and something else around the ship."""
    if rgb.shape[:2] != SIZE:
        return None

    def at(spots) -> np.ndarray:
        cuts = [rgb[y - 4 : y + 5, x - 4 : x + 5].reshape(-1, 3) for x, y in spots]
        return np.median(np.stack(cuts), axis=1)

    global _known_deck
    deck = at(DECK)
    # In these waters everything is tinted alike. The cook's shop has a ship's layout, but is blue.
    middle = rgb[100:250].reshape(-1, 3).mean(0)
    green = middle[1] > 1.4 * middle[2]
    # A deck full of holes and beasts is hard to recognize, but its color stays the same.
    alike = _known_deck is not None and green == (_known_deck[1] > 1.4 * _known_deck[2])
    if alike and (
        (np.abs(deck - _known_deck).max(1) < 20).sum() >= 2
        or _tinted_shift(rgb, _known_deck) is not None
    ):
        return DECK_COLOR / _known_deck
    if _known_deck is None and green and _tinted_shift(rgb, GREEN_WATERS) is not None:
        _known_deck = GREEN_WATERS
        return DECK_COLOR / _known_deck
    if green:  # a picture that fades in is darker, and its color would be wrong from then on
        return None
    color = np.median(deck, axis=0)
    if color.max() < 90 or (np.abs(deck - color).max(1) < 24).sum() < 4:
        return None
    if color[2] > color[0]:  # the ground in town, not wood; and it would be remembered
        return None
    darker = (at(PEDESTALS).max(1) < color.max() - 30).sum()
    apart = (np.abs(at(WATER) - color).max(1) > 35).sum()
    gain = DECK_COLOR / np.maximum(color, 1)
    if darker < 2 or apart < 4 or np.ptp(gain) < 0.25:
        return None
    color = np.maximum(color, 1)
    if _tinted_shift(rgb, color) != (0, 0):  # sand is even as well, but has no cannon stands
        return None
    _known_deck = color
    return gain


_last_shift: tuple = (None, None, None)


def _tinted_shift(rgb: np.ndarray, color: np.ndarray) -> tuple[int, int] | None:
    """Where the ship is in waters whose light we know. In some battles the view lies lower than
    usual for the whole fight, and the AI once fought one of those blind."""
    global _last_shift
    known, light, answer = _last_shift
    if known is rgb and light is color:
        return answer
    small = rgb.reshape(90, 4, 160, 4, 3).mean((1, 3)) * (DECK_COLOR / color)
    small = np.clip(small, 0, 255)
    small = (
        small + np.roll(small, 1, 0) + np.roll(small, 1, 1) + np.roll(small, (1, 1), (0, 1))
    ) / 4
    r, g, b = small[..., 0], small[..., 1], small[..., 2]
    blue = (b > r + 12) & (b > 90)
    pale = (r > 140) & (abs(r - b) < 40) & (abs(r - g) < 30)
    wide, high = WIDE[0] // 4, WIDE[1] // 4
    stands, deck = _count(blue, STANDS, wide, high), _count(pale, DECK, wide, high)
    plates, water = _count(~pale, PEDESTALS, wide, high), _count(~pale, WATER, wide, high)
    ys, xs = np.nonzero((stands >= 2) & (deck >= 4) & (water >= 4) & (plates >= 2))
    answer = None
    if len(ys):
        dx, dy = (xs - wide) * 4, (ys - high) * 4
        score = (stands + deck + plates)[ys, xs]
        best = np.flatnonzero(score == score.max())  # several next to each other: the middle one
        off = abs(dx[best] - np.median(dx[best])) + abs(dy[best] - np.median(dy[best]))
        n = best[int(off.argmin())]
        # At its usual place this comes out as (-4, 8), as the blurring moves things a little.
        answer = (int(dx[n]) + 4, int(dy[n]) - 8)
        if max(abs(answer[0]), abs(answer[1])) <= 8:
            answer = (0, 0)
    _last_shift = rgb, color, answer
    return answer


def _count(mask: np.ndarray, spots, wide: int, high: int) -> np.ndarray:
    """For each shift, how many of the spots have the right color."""
    room = np.pad(mask, ((high, high), (wide, wide))).astype(np.int8)
    total = np.zeros((2 * high + 1, 2 * wide + 1), np.int8)
    for x, y in spots:
        top, left = (y + 2) // 4, (x + 2) // 4
        total += room[top : top + 2 * high + 1, left : left + 2 * wide + 1]
    return total


def forget_light() -> None:
    """The voyage is over, so the next place may be lit differently."""
    global _known_deck, _last_light
    _known_deck, _last_light = None, (None, None)


def plain(rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    """The picture as it would be in plain light, and whether that took a change."""
    global _last_light
    known, answer = _last_light
    if known is rgb:
        return answer
    gain = _strange_light(rgb)
    if gain is None:
        answer = rgb, False
    else:
        table = np.clip(np.arange(256)[:, None] * gain, 0, 255).astype(np.uint8)
        answer = np.stack([table[rgb[..., c], c] for c in range(3)], axis=-1), True
    _last_light = rgb, answer
    return answer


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

    stands, deck = _count(blue, STANDS, wide, high), _count(pale, DECK, wide, high)
    water = (b > r + 30) & (b > 90)
    ys, xs = np.nonzero((stands >= 3) & (deck >= 4) & (_count(water, WATER, wide, high) >= 3))
    if not len(ys):
        if not plain(rgb)[1]:
            return None
        return _tinted_shift(rgb, _known_deck) or (0, 0)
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
    """Holes, planks and the seashell generator on the deck, as shares of the picture. Quicker than
    the model, and it doesn't make things up."""
    rgb, strange = plain(rgb)
    left, top, right, bottom = 160 + shift[0], 128 + shift[1], 470 + shift[0], 206 + shift[1]
    left, top = max(0, left), max(0, top)
    p = rgb[top:bottom, left:right].astype(np.int16)
    if p.shape[0] < 30 or p.shape[1] < 60:
        return {"hole": [], "plank": [], "generator": [], "shells": []}
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    dark = (r < 100) & (g < 95) & (b < 105) & (abs(r - b) < 25)
    wood = (r > 95) & (r < 188) & (r - g >= 13) & (r - g < 50) & (r - b >= 14) & (g - b < 30)
    if strange:  # shaded parts of the deck come out brownish
        wood &= (r - b >= 40) & (r - g >= 18)
        wood[:] = False  # none lie about there: it was Todd's hood, or a broken board
    pier = _share(wood, 25, 25) > 0.55  # boards all over, rather than one plank
    out = {}
    for kind, spots in (
        ("hole", _spots(_share(dark, 11, 13), 0.86, 14)),
        ("plank", _spots(np.where(pier, 0, _share(wood, 7, 9)), 0.68, 14)),
    ):
        spots = [(x + left, y + top) for x, y in spots]
        if strange:  # and the plates dark gray
            spots = [
                at for at in spots if all(np.hypot(at[0] - a, at[1] - b) > 15 for a, b in PEDESTALS)
            ]
        out[kind] = [(x / 640, y / 360) for x, y in spots]
    # The seashell generator: something to carry until it stands on a pedestal, then to take from.
    teal = (g - r > 26) & (g - b > (-14 if strange else 1)) & (g > 65) & (g < 195) & (r < 125)
    teal[: max(0, 143 + shift[1] - top), : max(0, 232 + shift[0] - left)] = False  # her dress
    out["generator"], out["shells"] = [], []
    for x, y in _spots(_share(teal, 7, 9), 0.55, 14, most=2):
        x, y = x + left, y + top + 11  # its foot
        placed = any(
            abs(x - shift[0] - a) < 13 and -22 < y - shift[1] - b < 8 for a, b in PEDESTALS
        )
        out["shells" if placed else "generator"].append((x / 640, y / 360))
    return out


def stands(rgb: np.ndarray, shift: tuple[int, int] = (0, 0)) -> dict[str, list]:
    """The four places for a cannon: which have one, and which are empty. A cannon is dark."""
    seen, (rgb, _) = rgb, plain(rgb)
    out = {"cannon": [], "stand": []}
    for x, y in STANDS:
        a, b = x + shift[0], y + shift[1]
        p = rgb[max(0, b - 8) : max(0, b + 14), max(0, a - 9) : max(0, a + 10)]
        if p.shape[0] < 20 or p.shape[1] < 15:
            continue
        if y < 177:  # there it sticks out over the water, and its shield stays in sight
            q = rgb[max(0, b - 29) : max(0, b - 17), max(0, a - 6) : a + 5].astype(np.int16)
            there = q.size and float(((q.max(-1) < 125) & (q[..., 2] >= q[..., 0])).mean()) > 0.3
            there = there or _lit(seen, a, b - 32)  # its lights are the same in any light
        else:
            there = float((p.max(-1) < 112).mean()) > 0.38
        kind = "cannon" if there else "stand"
        foot = b + 9 if y < 177 else b - 11  # where to stand to use it
        out[kind].append((a / 640, foot / 360))
    return out


def _lights(rgb: np.ndarray, x: int, y: int, high: int = 5) -> int:
    """How much light a cannon's row of green lights gives, one for each shot it has. A sailor's
    head is green too, but not in a flat, wide row."""
    p = rgb[max(0, y - high) : max(0, y + high + 1), max(0, x - 18) : max(0, x + 18)]
    r, g, b = (p[..., c].astype(np.int16) for c in range(3))
    return int(((g - r > 60) & (g > 110) & (g > b) & (g - b < 70)).sum())


def _lit(rgb: np.ndarray, x: int, y: int) -> bool:
    return _lights(rgb, x, y) > 16


def charge(rgb: np.ndarray, at: tuple[float, float], shift: tuple[int, int] = (0, 0)) -> int:
    """How much is left in the cannon on this stand, by its lights."""
    x, y = min(
        STANDS,
        key=lambda s: abs(s[0] + shift[0] - at[0] * 640) + abs(s[1] + shift[1] - at[1] * 360),
    )
    x, y = x + shift[0], y + shift[1]
    return _lights(rgb, x, y - 32) if y - shift[1] < 177 else _lights(rgb, x, y, 18)


def loaded(rgb: np.ndarray, at: tuple[float, float], shift: tuple[int, int] = (0, 0)) -> bool:
    return charge(rgb, at, shift) > 16


def docked(rgb: np.ndarray, shift: tuple[int, int]) -> bool:
    """Is the red pier behind the ship?"""
    left, top = 296 + shift[0], max(0, 100 + shift[1])
    p = rgb[top : max(0, 128 + shift[1]), left : left + 44].reshape(-1, 3).astype(np.int16)
    if len(p) < 300:
        return False
    r, g, b = p[:, 0], p[:, 1], p[:, 2]
    return float(((r > 70) & (r - g > 18) & (r - b > 5)).mean()) > 0.5


def ball(rgb: np.ndarray, at: tuple[float, float], new: bool = False) -> bool:
    """Is the glowing ball that was thrown at us lying here? It blinks between pink and white, but
    is pink when it lands. White alone may be a sailor's swing."""
    x, y = round(at[0] * 640), round(at[1] * 360)
    p = rgb[max(0, y - 11) : y + 12, max(0, x - 11) : x + 12].astype(np.int16)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    pink = (r > 170) & (r - g > 45) & (r - b > -10)
    return int((pink if new else pink | (p.min(-1) > 235)).sum()) > 60


def coming(rgb: np.ndarray, ring: tuple[float, float]) -> float | None:
    """How many pixels away the glowing thing is that's about to land there."""
    p = rgb[::2, ::2].astype(np.int16)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    ys, xs = np.nonzero((r > 225) & (r - g > 45) & (b > 70))
    if len(ys) < 4:
        return None
    return float(np.hypot(xs * 2 - ring[0] * 640, ys * 2 - ring[1] * 360).min())


def glitter(rgb: np.ndarray, at: tuple[float, float]) -> int:
    """How many pixels sparkle there, as around a thing in the water that can be harpooned."""
    x, y = round(at[0] * 640), round(at[1] * 360)
    p = rgb[max(0, y - 14) : y + 14, max(0, x - 14) : x + 14].astype(np.int16)
    return int(((p[..., 1] > 200) & (p[..., 1] > p[..., 0] + 8)).sum())


def struck(rgb: np.ndarray, before: np.ndarray) -> bool:
    """Has the crab just been hit? Its whole body goes pale for a moment, right where it was."""
    old, new = before[:264:2, ::2].astype(np.int16), rgb[:264:2, ::2].astype(np.int16)
    r, g, b = old[..., 0], old[..., 1], old[..., 2]
    body = (r > 60) & (r < 170) & (r - g > 14) & (r - b > 1) & (b >= g - 3) & (g < 118)
    body &= _share(body, 9, 11) > 0.42
    if body.sum() < 40:
        return False
    # Pinkish, unlike the splash when it dives.
    light = [
        (p[..., 0] > 195) & (p[..., 1] > 150) & (p[..., 2] > 165) & (p[..., 0] - p[..., 1] > 5)
        for p in (old, new)
    ]
    pale = light[1] & ~light[0]
    ys, xs = np.nonzero(body)
    # It may rear up as it's hit.
    return any(float(pale[np.maximum(ys - up, 0), xs].mean()) > 0.45 for up in range(0, 17, 4))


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
