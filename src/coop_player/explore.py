"""Finding the way on foot: how far the view scrolled, where we are, and a map that's kept.

Places are measured from where a chapter of the story starts. A chapter ends when the game moves
on, and the spot where that happened is saved. Next time the walk goes straight there.
"""

from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

Cell = tuple[int, int]
CELL = 0.08  # of the picture's height


def _edges(rgb: np.ndarray) -> np.ndarray:
    """Half size, without the icons in the corners, and only what stands out."""
    height, width = rgb.shape[:2]
    part = rgb[::2, width // 8 : -width // 8 : 2].astype(np.float32).mean(-1)
    down = np.abs(np.diff(part, axis=0))[:, :-1]
    across = np.abs(np.diff(part, axis=1))[:-1]
    return np.minimum(down + across, 60.0)


def scrolled(old: np.ndarray, new: np.ndarray) -> tuple[int, int] | None:
    """How many pixels the scene moved on screen (right, down). None if the pictures don't match."""
    shift, alike = compare(old, new)
    return shift if alike > 0.35 else None


def compare(old: np.ndarray, new: np.ndarray) -> tuple[tuple[int, int], float]:
    """The best guess of how far the scene moved, and how alike the pictures are then."""
    a, b = _edges(old), _edges(new)
    height, width = a.shape
    window = np.hanning(height)[:, None] * np.hanning(width)[None]
    fa, fb = np.fft.rfft2((a - a.mean()) * window), np.fft.rfft2((b - b.mean()) * window)
    cross = fb * np.conj(fa)
    peaks = np.fft.irfft2(cross / (np.abs(cross) + 1e-3), s=a.shape)
    options = {(0, 0)}
    for flat in np.argsort(peaks, axis=None)[-3:]:
        y, x = np.unravel_index(int(flat), peaks.shape)
        options.add((int(x - width if x > width // 2 else x),
                     int(y - height if y > height // 2 else y)))  # fmt: skip

    def match(shift: tuple[int, int]) -> float:
        """How alike they are where they overlap, from -1 to 1."""
        x, y = shift
        if abs(x) > width * 0.7 or abs(y) > height * 0.7:
            return -1.0
        p = a[max(0, -y) : height - max(0, y), max(0, -x) : width - max(0, x)]
        q = b[max(0, y) : height - max(0, -y), max(0, x) : width - max(0, -x)]
        p, q = p - p.mean(), q - q.mean()
        return float((p * q).sum() / (math.sqrt((p * p).sum() * (q * q).sum()) + 1e-6))

    best = max(options, key=match)
    return (best[0] * 2, best[1] * 2), match(best)


class Views:
    """Pictures of places we've been, to recognize where we are. Kept in the person's home."""

    APART = 0.3  # a new view for each third of a picture walked

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.views: list[tuple[tuple[float, float], np.ndarray]] = []  # scrolling, picture
        for path in sorted(folder.glob("*.npz")):
            try:
                with np.load(path) as f:
                    self.views.append((tuple(float(v) for v in f["scroll"]), f["rgb"]))
            except (OSError, ValueError, KeyError):
                continue  # a damaged view is no loss

    def add(self, rgb: np.ndarray, scroll) -> tuple[float, float] | None:
        """Keep this view if there's none close by. If we know it from elsewhere, we've lost
        count: then where we really are is returned, as one wrong view misleads every later walk."""
        if any(math.dist(scroll, at) < self.APART for at, _ in self.views):
            return None
        known = self.locate(rgb)
        if known and math.dist(known, scroll) > 0.2:
            return known
        self.views.append((tuple(scroll), rgb.copy()))
        self.folder.mkdir(parents=True, exist_ok=True)
        used = [int(f.stem) for f in self.folder.glob("*.npz") if f.stem.isdigit()]
        name = self.folder / f"{max(used, default=0) + 1:04d}.npz"
        np.savez_compressed(name, scroll=np.array(scroll), rgb=rgb)
        return None

    def news(self, x: float, y: float) -> float:
        """How far a place is from the middle of any view we have, in picture heights."""
        return min(
            (math.hypot(x + (s[0] - 0.5) * 16 / 9, y + s[1] - 0.5) for s, _ in self.views),
            default=0.0,
        )

    def locate(self, rgb: np.ndarray, near=None) -> tuple[float, float] | None:
        """How far the scene is scrolled here, going by the places we know."""
        height, width = rgb.shape[:2]
        found = []
        for at, view in self.views:
            if near is not None and math.dist(at, near) > 0.8:
                continue
            (dx, dy), alike = compare(view, rgb)
            if alike > 0.3:
                found.append((alike, (at[0] + dx / width, at[1] + dy / height)))
        if not found:
            return None
        alike, best = max(found)
        agree = sum(math.dist(best, other) < 0.03 for _, other in found)
        return best if alike > 0.5 or agree >= 2 else None


class MoveTracker:
    """Follows our own sailor by what moves against the scene while we push the stick.

    Turning round changes how a sailor looks, so matching a picture of it doesn't work.
    """

    REACH, MOVED = 0.11, 30  # of the picture's height; how much a pixel changes

    def __init__(self, x: float, y: float) -> None:
        self.x, self.y = x, y  # on screen, as shares of the picture
        self.scroll = [0.0, 0.0]  # how far the scene has moved since we began, the same way
        self.lost = False  # the scene jumped, so places on the map no longer hold
        self._old: np.ndarray | None = None

    def carry_on(self, before: MoveTracker, rgb: np.ndarray) -> None:
        """Take over the count of the scrolling from the tracker we had before this one."""
        shift = None if before._old is None else scrolled(before._old, rgb)
        self.lost = shift is None
        if shift:
            height, width = rgb.shape[:2]
            self.scroll = [
                before.scroll[0] + shift[0] / width,
                before.scroll[1] + shift[1] / height,
            ]
        self._old = rgb

    def update(self, rgb: np.ndarray, still: bool = False) -> bool:
        """Take a new picture. True if we moved against the scene.

        If we're standing still, what moves near us is someone else.
        """
        old, self._old = self._old, rgb
        if old is None:
            return False
        height, width = rgb.shape[:2]
        shift = scrolled(old, rgb)
        self.lost = self.lost or shift is None
        dx, dy = shift or (0, 0)
        self.scroll[0] += dx / width
        self.scroll[1] += dy / height
        self.x, self.y = self.x + dx / width, self.y + dy / height
        if still:
            return False
        moved = moving(old, rgb, (dx, dy))
        r, cx, cy = int(self.REACH * height), int(self.x * width), int(self.y * height)
        x0, y0 = max(0, cx - r), max(0, cy - r)
        ys, xs = np.nonzero(moved[y0 : cy + r + 1 : 2, x0 : cx + r + 1 : 2] > self.MOVED)
        if len(ys) < 12:
            return False
        self.x = float((np.median(xs) * 2 + x0) / width)
        self.y = float((np.median(ys) * 2 + y0) / height)
        return True


def moving(old: np.ndarray, new: np.ndarray, shift: tuple[int, int]) -> np.ndarray:
    """How much each pixel changed, once the scrolling is taken out."""
    height, width = new.shape[:2]
    x, y = shift
    out = np.zeros((height, width), np.int16)
    here = (slice(max(0, y), height - max(0, -y)), slice(max(0, x), width - max(0, -x)))
    there = (slice(max(0, -y), height - max(0, y)), slice(max(0, -x), width - max(0, x)))
    out[here] = np.abs(new[here].astype(np.int16) - old[there]).max(-1)
    # The icons in the corners stay put, so against a scrolling scene they seem to move.
    out[: height // 5, : width // 8] = out[: height // 5, -width // 8 :] = 0
    return out


@dataclass
class Sight:
    """A landmark, such as a pier. Believed once it's been seen twice in the same place."""

    kind: str
    cell: Cell
    looks: int = 1
    tried: bool = False
    until: float | None = None  # when we stop trying to get there
    seen_from: list[tuple[float, float]] = field(default_factory=list)


class Chart:
    """What we know of one chapter's ground. Unknown ground counts as walkable until we bump."""

    def __init__(self, saved: dict | None = None) -> None:
        saved = saved or {}
        self.walked: set[Cell] = {tuple(c) for c in saved.get("walked", [])}
        self.walls: set[Cell] = {tuple(c) for c in saved.get("walls", [])} - self.walked
        self.bumps: dict[Cell, int] = {tuple(c): n for c, n in saved.get("bumps", [])}
        self.goal: Cell | None = tuple(saved["goal"]) if saved.get("goal") else None
        self.best: float | None = saved.get("best_seconds")
        self.seconds: list[float] = list(saved.get("seconds", []))
        self.here_now: set[Cell] = set()  # walked in this session
        self.search: Cell | None = None  # the goal was about here, so look around it first
        self.sights: list[Sight] = []  # landmarks the model has pointed at, this session
        for kind, cell, looks in saved.get("sights", []):
            self.sights.append(Sight(kind, tuple(cell), looks))
        # Where the model saw a landmark, but going there led to nothing.
        self.duds: list[tuple[str, Cell]] = [(k, tuple(c)) for k, c in saved.get("duds", [])]

    def sight(self, kind: str, cell: Cell, seen_from: tuple[float, float] | None = None) -> None:
        """The model pointed at something. From the same spot it makes the same mistake again, so
        only looks from different spots count."""
        if any(k == kind and math.dist(c, cell) <= 4 for k, c in self.duds):
            return
        for s in self.sights:
            if s.kind == kind and math.dist(s.cell, cell) <= 3:
                if seen_from is not None:
                    if any(math.dist(seen_from, old) < 0.12 for old in s.seen_from):
                        return
                    s.seen_from.append(seen_from)
                s.looks += 1
                if not s.tried:
                    s.cell = cell
                return
        self.sights.append(Sight(kind, cell, seen_from=[seen_from] if seen_from else []))

    def saved(self) -> dict:
        return {
            "goal": self.goal, "seconds": self.seconds[-50:],
            "walked": sorted(self.walked), "walls": sorted(self.walls),
            "bumps": sorted((c, n) for c, n in self.bumps.items() if n > 1),
            "duds": self.duds[-200:],
            "sights": [[s.kind, s.cell, s.looks] for s in self.sights if s.looks >= 2],
        }  # fmt: skip

    def bump(self, cell: Cell) -> None:
        """Something was in the way. It may have been our own mistake, so it only counts for more
        when it happens again."""
        self.walls.add(cell)
        self.bumps[cell] = self.bumps.get(cell, 0) + 1

    def passed(self, cell: Cell) -> None:
        self.here_now.add(cell)
        self.walked.add(cell)
        self.walls.discard(cell)
        self.bumps.pop(cell, None)

    def step(self, cell: Cell, avoid=frozenset()) -> float:
        """What it costs to cross a cell. No wall is final, or a few mistakes would shut us in."""
        cost = 1.0 if cell in self.walked else 1.6
        if cell in self.walls:
            cost += min(6.0 * self.bumps.get(cell, 1), 40.0)
        return cost + (15.0 if cell in avoid else 0.0)

    def route(
        self, start: Cell, goal: Cell | None, heading: Cell, reach: int = 60, avoid=frozenset(),
        worth=None,
    ) -> list[Cell]:  # fmt: skip
        """The way to the goal, or to unknown ground: near, straight ahead, and worth seeing."""
        frontier, came, cost, done = [(0.0, start)], {start: None}, {start: 0.0}, set()
        found, best = None, math.inf
        while frontier:
            _, cell = heapq.heappop(frontier)
            if cell in done:
                continue
            done.add(cell)
            spent = cost[cell]
            if goal is not None:
                if cell == goal:
                    found = cell
                    break
                if len(done) > 6000:
                    break
            elif spent > (reach if worth else min(best + 4, reach)):
                continue
            elif self.search is not None:
                near = math.dist(cell, self.search) <= 3.5
                if near and cell not in self.here_now and cell not in self.walls and cell != start:
                    found = cell
                    break
            elif cell not in self.walked and cell not in self.walls and cell != start:
                dx, dy = cell[0] - start[0], cell[1] - start[1]
                ahead = (dx * heading[0] + dy * heading[1]) / (math.hypot(dx, dy) or 1)
                score = spent - 2.0 * ahead - (worth(cell) if worth else 0.0)
                if score < best:
                    found, best = cell, score
                around = ((cell[0] + i, cell[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1))
                if not worth or not any(c in self.walked for c in around):
                    continue  # no planning deep into the unknown, only across a gap
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    to = (cell[0] + i, cell[1] + j)
                    if to in done:
                        continue
                    now = spent + math.hypot(i, j) * self.step(to, avoid)
                    if i and j:  # cutting a corner
                        corner = {(cell[0] + i, cell[1]), (cell[0], cell[1] + j)} & self.walls
                        now += 5.0 * len(corner)
                    if now < cost.get(to, math.inf):
                        cost[to], came[to] = now, cell
                        rest = math.dist(to, goal) if goal is not None else 0.0
                        heapq.heappush(frontier, (now + rest, to))
        route = []
        while found is not None and found != start:
            route.append(found)
            found = came[found]
        return route[::-1]


class Atlas:
    """The charts of every chapter, in one file in the person's home."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.charts: dict[str, Chart] = {}
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.charts = {str(k): Chart(v) for k, v in saved.items()}
        except FileNotFoundError:
            pass
        except (ValueError, TypeError, KeyError, AttributeError):  # keep it for its owner
            path.replace(path.with_suffix(".damaged"))

    def chart(self, chapter: str) -> Chart:
        return self.charts.setdefault(chapter, Chart())

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = self.path.with_suffix(".new")
        # A chapter that we joined halfway starts somewhere else each time, so it's no use later.
        keep = {k: c.saved() for k, c in self.charts.items() if not k.startswith("?")}
        new.write_text(json.dumps(keep), encoding="utf-8")
        new.replace(self.path)
