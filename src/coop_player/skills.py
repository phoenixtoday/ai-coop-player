"""Reflexes: walk, reach, aim and fire. These run on every tick, without any AI model.

Every skill has `tick(view, t)`, which returns what to press now, and turns `done` or `failed`.
"""

from __future__ import annotations

import math

from .controls import IDLE, Action, press
from .layout import Cell, Layout


class Skill:
    done = False
    failed = False


class Tap(Skill):
    """Press one button briefly, then pause."""

    PRESS = 0.09

    def __init__(self, button: str, pause: float = 0.12) -> None:
        self.button, self.pause, self._start = button, pause, None

    def tick(self, view, t: float) -> Action:
        self._start = t if self._start is None else self._start
        if t - self._start < self.PRESS:
            return press(self.button)
        self.done = t - self._start >= self.PRESS + self.pause
        return IDLE


class Reach(Skill):
    """Walk up to something, face it and press a button."""

    ARRIVE = 0.22  # distance from the cell's center, in cells
    TURN = 0.12  # seconds of pushing toward it, which turns the sailor
    SETTLE = 0.08  # let go of the stick before pressing

    def __init__(self, layout: Layout, station: Cell, button: str, timeout: float = 12.0) -> None:
        self.layout, self.station, self.timeout = layout, station, timeout
        self._tap = Tap(button)
        self._phase, self._phase_t = "walk", 0.0
        self._start = None
        self._spot: Cell | None = None
        self._bumps: dict[Cell, float] = {}
        self._best: tuple[float, float] | None = None  # (progress time, distance)
        self._waypoint: Cell | None = None
        self._yield: tuple[Cell, float] | None = None  # (where to step aside, until when)

    def tick(self, view, t: float) -> Action:
        if self.done or self.failed:
            return IDLE
        self._start = t if self._start is None else self._start
        if t - self._start > self.timeout:
            self.failed = True
            return IDLE
        if self._phase == "walk":
            return self._walk(view.me, t)
        if self._phase == "turn":
            if t - self._phase_t < self.TURN:
                dx, dy = self.station[0] - self._spot[0], self.station[1] - self._spot[1]
                return Action((float(dx), float(dy)))
            self._phase, self._phase_t = "settle", t
        if self._phase == "settle":
            if t - self._phase_t < self.SETTLE:
                return IDLE
            self._phase = "press"
        action = self._tap.tick(view, t)
        self.done = self._tap.done
        return action

    def _walk(self, pos, t: float) -> Action:
        if pos is None:  # lost sight of ourselves: stand still until we're found
            return IDLE
        here = (math.floor(pos[0]), math.floor(pos[1]))
        if not self.layout.is_floor(here):
            here = min(
                self._floor_near(here),
                key=lambda c: math.dist(pos, (c[0] + 0.5, c[1] + 0.5)),
                default=here,
            )
        if self._yield is not None:
            aside, until = self._yield
            dx, dy = aside[0] + 0.5 - pos[0], aside[1] + 0.5 - pos[1]
            if t < until:
                return IDLE if math.hypot(dx, dy) < self.ARRIVE else Action(self._steer(dx, dy))
            self._yield = None
        avoid = {c for c, until in self._bumps.items() if until > t}
        routes = []
        for spot in self.layout.spots(self.station):
            if spot in avoid:
                continue
            route = [] if spot == here else self.layout.path(here, spot, avoid)
            if route is not None:
                routes.append((len(route), spot, route))
        if not routes:
            # The only way is blocked, most likely by our partner. Pushing on would pin them
            # there, so step out of their way and try again.
            blocked = set(self._bumps)
            self._bumps.clear()
            self._best = None
            self._yield = (self._aside(here, blocked), t + 0.9)
            return IDLE
        _, self._spot, route = min(routes)
        target = route[0] if route else self._spot
        dx, dy = target[0] + 0.5 - pos[0], target[1] + 0.5 - pos[1]
        dist = math.hypot(dx, dy)
        if not route and dist < self.ARRIVE:
            self._phase, self._phase_t = "turn", t
            return IDLE
        # No progress toward this cell for a while: something we can't see is in the way.
        if target != self._waypoint or self._best is None or dist < self._best[1] - 0.05:
            self._waypoint, self._best = target, (t, dist)
        elif t - self._best[0] > 0.7:
            self._bumps[target] = t + 2.5
            self._best = None
        return Action(self._steer(dx, dy))

    def _aside(self, here: Cell, blocked: set[Cell]) -> Cell:
        """A neighboring cell out of the way, sideways from the blocked one when possible."""
        near = [c for c in self._floor_near(here) if c not in blocked and c != here]
        straight = [c for c in near if c[0] == here[0] or c[1] == here[1]]

        def in_line(c: Cell) -> bool:
            return any(c[0] == b[0] == here[0] or c[1] == b[1] == here[1] for b in blocked)

        return min(straight or [here], key=in_line)

    @staticmethod
    def _steer(dx: float, dy: float) -> tuple[float, float]:
        """Eight directions, straightening out sideways drift before corners."""
        big = max(abs(dx), abs(dy), 1e-6)
        x = math.copysign(1.0, dx) if abs(dx) > 0.12 and abs(dx) > 0.25 * big else 0.0
        y = math.copysign(1.0, dy) if abs(dy) > 0.12 and abs(dy) > 0.25 * big else 0.0
        if x == y == 0.0:
            if abs(dx) >= abs(dy):
                return math.copysign(1.0, dx), 0.0
            return 0.0, math.copysign(1.0, dy)
        return x, y

    def _floor_near(self, cell: Cell) -> list[Cell]:
        x, y = cell
        near = [(x + i, y + j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        return [c for c in near if self.layout.is_floor(c)]


class Shoot(Skill):
    """Aim a cannon we're already holding at the nearest enemy, fire, then let go of it."""

    HOLD, GAP = 0.08, 0.32  # each shot: trigger down, then a pause to re-aim

    def __init__(self, layout: Layout, cannon: Cell, enemies, shots: int, timeout=5.0) -> None:
        self.layout, self.cannon, self.enemies = layout, cannon, enemies
        self.shots, self.timeout = shots, timeout
        self.fired = 0
        self._start = self._seen = self._shot_t = None
        self._leave: Tap | None = None

    def tick(self, view, t: float) -> Action:
        if self._start is None:
            self._start = self._seen = t
        if self._leave is None:
            action = self._aim_and_fire(view, t)
            if action is not None:
                return action
            self._leave = Tap("leave")
        action = self._leave.tick(view, t)
        self.done = self._leave.done
        return action

    def _aim_and_fire(self, view, t: float) -> Action | None:
        shooting = self._shot_t is not None and t - self._shot_t < self.HOLD + self.GAP
        if not shooting and (self.fired >= self.shots or t - self._start > self.timeout):
            return None
        foes = self.enemies(view)
        if not foes:
            return None if t - self._seen > 0.5 else IDLE
        self._seen = t
        cx, cy = self.cannon[0] + 0.5, self.cannon[1] + 0.5
        foe = min(foes, key=lambda e: math.dist(e, (cx, cy)))
        # Aim as seen on screen, since that's how a stick works when the camera is tilted.
        (sx, sy), (ex, ey) = self.layout.to_screen(cx, cy), self.layout.to_screen(*foe)
        dx, dy = (ex - sx) * self.layout.aspect, ey - sy
        size = math.hypot(dx, dy) or 1.0
        aim = (dx / size, dy / size)
        if not shooting and t - self._start > 0.15:  # a moment to swing round before firing
            self._shot_t, self.fired = t, self.fired + 1
        trigger = self._shot_t is not None and t - self._shot_t < self.HOLD
        return Action(buttons=frozenset({"fire"} if trigger else ()), aim=aim, point=(ex, ey))
