"""The two-speed loop: reflexes on every tick, commands from the model as they come in."""

from __future__ import annotations

import threading
import time
from collections import Counter
from dataclasses import dataclass, field

from .controls import IDLE, Action
from .feed import FeedStalled
from .games.base import GameAdapter
from .outputs import SafeOutput
from .skills import Reach
from .vision import Me, find_me

PATIENCE = 20.0  # seconds we keep trying to do what our partner asked
FRESH = 3.0  # a command about pictures older than this many seconds is ignored


@dataclass
class Report:
    ticks: int = 0
    goals: list[tuple[str, str, bool]] = field(default_factory=list)  # goal, who chose it, worked
    chosen_by: Counter = field(default_factory=Counter)
    seen_to_pressed: list[float] = field(default_factory=list)  # picture taken to button pressed
    tick_ms: list[float] = field(default_factory=list)
    stalls: int = 0
    stopped: str = ""


class Agent:
    """Plays one game. `feed` gives the newest picture, `brain` gives commands."""

    def __init__(self, game: GameAdapter, brain, feed, output: SafeOutput, *, hz: float = 20.0,
                 clock=time.monotonic, sleep=time.sleep, log=lambda _: None) -> None:  # fmt: skip
        self.game, self.brain, self.feed, self.output = game, brain, feed, output
        self.period = 1.0 / hz
        self.clock, self.sleep, self.log = clock, sleep, log
        self.stop = threading.Event()
        self.report = Report()
        self.partner = None  # a Companion, told what happens
        self._order: tuple[str, float] | None = None  # what our partner asked for, until when

    def ask(self, order: str) -> None:
        """Our partner wants something. It comes before the model's ideas and our own."""
        self._order = (order, self.clock() + (5.0 if order == "wait" else PATIENCE))

    def _step(self, view, now: float) -> str | None:
        """The next goal toward what our partner asked for, if there is one."""
        if self._order is None:
            return None
        order, until = self._order
        if now > until:
            self._end_order(self._order, order == "wait")
            return None
        return self.game.toward(order, view)

    def _end_order(self, order: tuple[str, float], ok: bool) -> None:
        if self._order is order:  # not if a newer one came in meanwhile
            self._order = None
            if self.partner:
                self.partner.order_ended(order[0], ok)

    def find_myself(self, tries: int = 4, swing: float = 0.28) -> Me | None:
        """Wiggle and watch. Alternates sideways and up-down in case a wall blocks one way."""
        for attempt in range(tries):
            dx, dy = ((1.0, 0.0), (0.0, 1.0))[attempt % 2]
            lefts, rights = [], []
            self._hold(Action((-dx, -dy)), swing)
            for _ in range(3):
                self._hold(Action((dx, dy)), swing)
                rights.append(self.feed.grab().small())
                self._hold(Action((-dx, -dy)), swing)
                lefts.append(self.feed.grab().small())
                if self.stop.is_set():
                    return None
            self.output.release_all()
            if dy:  # find_me thinks in left and right, so turn up-down frames on their side
                flip = [f.transpose(1, 0, 2) for f in lefts], [f.transpose(1, 0, 2) for f in rights]
                me = find_me(*flip)
                me = Me(me.y, me.x, me.color) if me else None
            else:
                me = find_me(lefts, rights)
            if me:
                return me
        return None

    def _hold(self, action: Action, seconds: float) -> None:
        end = self.clock() + seconds
        while self.clock() < end and not self.stop.is_set():
            self.output.apply(action)
            self.sleep(min(0.05, max(0.0, end - self.clock())))

    def run(self, seconds: float) -> Report:
        rep = self.report
        try:
            me = self.find_myself()
            if me is None:
                rep.stopped = "couldn't tell which character is mine"
                return rep
            self.log(f"found myself at {me.x:.2f}, {me.y:.2f}")
            self.game.start(me)
            self._play(seconds)
            rep.stopped = "stopped" if self.stop.is_set() else "time is up"
            return rep
        except FeedStalled as exc:
            rep.stopped = f"no picture: {exc}"
            return rep
        finally:
            self.output.release_all()

    def _play(self, seconds: float) -> None:
        rep = self.report
        goal, chooser, started, todo = None, "", 0.0, []
        used = settled = None  # the last command we took, and when a goal last ended
        rest_until, seen, stalled = 0.0, None, False
        end = self.clock() + seconds
        while (now := self.clock()) < end and not self.stop.is_set():
            try:
                view = self.game.look(self.feed.grab())
                stalled = False
            except FeedStalled as exc:  # never act on an old picture
                self.output.release_all()
                if not stalled:
                    rep.stalls += 1
                    self.log(f"waiting: {exc}")
                stalled = True
                continue
            if self.partner:
                self.partner.notice(view)
            order, step = self._order, self._step(view, now)
            if goal and step and step != goal and todo and isinstance(todo[0], Reach):
                self.game.finished(goal, False)
                self.log(f"{goal} dropped, our partner wants {step}")
                goal, rest_until = None, now
            command = self.brain.command
            fresh = command is not None and command is not used and now - command.seen < FRESH
            if fresh and (settled is None or command.seen > settled):
                self.game.correct(command.holding)

            # Change course if the model saw what we were doing and still wants something else.
            asked = chooser == "partner"
            if goal and not asked and fresh and command.goal != goal and command.goal in view.goals:
                walking = todo and isinstance(todo[0], Reach)
                if walking and command.seen > started + 0.3 and command.goal != "wait":
                    self.game.finished(goal, False)
                    self.log(f"{goal} dropped for {command.goal}")
                    goal = None

            action = IDLE
            if goal is None and now >= rest_until:
                goal, chooser, started = self.game.reflex_goal(view), "reflex", now
                if fresh:
                    used = command
                    if command.goal in view.goals:
                        goal, chooser, seen = command.goal, "model", command.seen
                if step:
                    goal, chooser, seen = step, "partner", None
                todo = self.game.skills(goal, view)
                self.log(f"{goal} ({chooser})")
            if goal is not None:
                if todo:
                    action = todo[0].tick(view, now)
                ok = not (todo and todo[0].failed)
                if todo and todo[0].done:
                    todo.pop(0)
                if not todo or not ok:
                    self.game.finished(goal, ok)
                    rep.goals.append((goal, chooser, ok))
                    rep.chosen_by[chooser] += 1
                    settled = now
                    if chooser == "partner" and ok and order and order[0] != "wait":
                        if goal.startswith(order[0]):
                            self._end_order(order, True)
                    if goal == "wait" or not ok:
                        rest_until = now + 0.3
                    goal = None
            self.output.apply(action)
            if seen is not None and action != IDLE:
                rep.seen_to_pressed.append(self.clock() - seen)
                seen = None
            rep.ticks += 1
            spent = self.clock() - now
            rep.tick_ms.append(spent * 1000)
            self.sleep(max(0.0, self.period - spent))
