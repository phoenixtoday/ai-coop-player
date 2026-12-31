"""Plays both sailors without help, and gets better by trying things and measuring the result.

The vision model only finds things: asked whether a try worked, it says yes to everything. So
the helper code does the rest. It finds each sailor by wiggling, walks to a thing, presses a
button and compares the pictures from before and after. Only the game moving on earns credit: its
goal marker goes elsewhere or a conversation starts. The last tries before that get the credit, and
tries that change nothing on the screen lose some. The counts are kept on disk.

The sailors take turns, so that a change can be put down to the one who caused it. The model
isn't trained by this; the saved pictures and results are what a later training could use.
"""

from __future__ import annotations

import json
import math
import random
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .agent import Agent
from .brains.live import point_at
from .brains.model import ERRORS
from .companion.memory import default_path
from .controls import IDLE, Action
from .feed import FeedStalled
from .games.base import Thing
from .games.fools_screens import WayIn, screen

# What we call a thing, and the plain words with which the model finds it. The wording matters:
# asked for a "hole", it points at the round plates.
LOOK_FOR = {
    "marker": "white marker bubble with a small arrow under it",
    "plate": "round blue floor plate",
    "hole": "black broken gap in the deck",
    "plank": "loose brown plank",
    "ammo": "pile of cannonballs",
    "cannon": "cannon",
    "wheel": "small steering wheel at the pointed end of the ship",
    "enemy": "sea monster",
}
CARRIED = {"plank", "ammo", "cannon"}
BUTTONS = {"interact": "interact", "pick_up": "carry_cannon", "drop": "drop", "attack": "fire"}
BRIEFING = "This is the co-op game Ship of Fools, seen from above."
MOST_PICTURES = 3000
NO_WAY = "couldn't get there"
CHANGED = 40  # this many pixels must change and stay changed for a try to count


class Lessons:
    """How often each try changed something. One small file in the person's home."""

    def __init__(self, path: Path | None = None, rng: random.Random | None = None) -> None:
        self.path = path or default_path().parent / "ship_of_fools_lessons.json"
        self.rng = rng or random.Random()
        self.counts: dict[str, list[int]] = {}  # "holding: button thing" -> [good, bad]
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            self.counts = {str(k): [int(v[0]), int(v[1])] for k, v in saved.items()}
        except FileNotFoundError:
            pass
        except (ValueError, TypeError, IndexError, AttributeError):  # keep it for its owner
            self.path.replace(self.path.with_suffix(".damaged"))

    def learn(self, key: str, good: int = 0, bad: int = 0) -> None:
        old = self.counts.get(key, [0, 0])
        self.counts[key] = [old[0] + good, old[1] + bad]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = self.path.with_suffix(".new")
        new.write_text(json.dumps(self.counts, indent=1, sort_keys=True), encoding="utf-8")
        new.replace(self.path)

    def guess(self, key: str) -> float:
        """A draw from what we believe the odds are, so that unproven tries get their turn."""
        good, bad = self.counts.get(key, [0, 0])
        return self.rng.betavariate(good + 1, bad + 1)

    def words(self, most: int = 12) -> list[str]:
        best = sorted(self.counts.items(), key=lambda kv: (-kv[1][0], kv[1][1]))[:most]
        return [f"{k}: {good} good, {bad} bad" for k, (good, bad) in best]


class Spotter:
    """Keeps asking the model where things are, on the newest picture, while the game goes on."""

    def __init__(self, feed, model, start: bool = True) -> None:
        self.feed, self.model = feed, model
        self.things: list[Thing] = []
        self.frame = None  # the picture they were seen in
        self.looks, self.errors = 0, []
        self.stop = threading.Event()
        if start:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while not self.stop.is_set():
            self.look()
            self.stop.wait(0.05)

    def look(self) -> None:
        names = {words: name for name, words in LOOK_FOR.items()}
        try:
            frame = self.feed.grab(wait=2.0)
            seen = point_at(self.model, frame.rgb, list(names), BRIEFING)
        except (*ERRORS, FeedStalled) as exc:
            self.errors.append(f"{type(exc).__name__}: {exc}")
            self.stop.wait(0.5)
            return
        things = {(names[t.kind], round(t.x, 2), round(t.y, 2)): t for t in seen}
        self.things = [t._replace(kind=names[t.kind]) for t in things.values()]
        self.frame, self.looks = frame, self.looks + 1


def settled_change(before: list[np.ndarray], after: list[np.ndarray]) -> int:
    """Pixels that were steady before, are steady after, and differ. Ignores what just moves."""
    a, b = np.stack(before).astype(np.int16), np.stack(after).astype(np.int16)
    steady = (np.ptp(a, axis=0).max(-1) < 25) & (np.ptp(b, axis=0).max(-1) < 25)
    apart = np.abs(np.median(a, axis=0) - np.median(b, axis=0)).max(-1)
    return int((steady & (apart > 30)).sum())


@dataclass
class Try:
    command: str
    thing: str
    at: tuple[float, float]
    key: str
    t: float = 0.0
    result: str = ""


class MoveTracker:
    """Follows our own sailor by what moves near it while we push the stick.

    Only for a sailor who walks alone in front of a camera that stands still. Turning round
    changes how it looks, so matching a picture of it doesn't work.
    """

    REACH, MOVED = 0.11, 30  # of the picture's height; how much a pixel changes

    def __init__(self, x: float, y: float) -> None:
        self.x, self.y = x, y
        self._old: np.ndarray | None = None

    def update(self, rgb: np.ndarray) -> bool:
        """Take a new picture. True if we moved."""
        old, self._old = self._old, rgb[::2, ::2].astype(np.int16)
        if old is None:
            return False
        height, width = old.shape[:2]
        r, cx, cy = int(self.REACH * height), int(self.x * width), int(self.y * height)
        x0, y0 = max(0, cx - r), max(0, cy - r)
        part = (slice(y0, cy + r + 1), slice(x0, cx + r + 1))
        ys, xs = np.nonzero(np.abs(self._old[part] - old[part]).max(-1) > self.MOVED)
        if len(ys) < 12:
            return False
        self.x, self.y = (np.median(xs) + x0) / width, (np.median(ys) + y0) / height
        return True


class Sailor:
    """One of the two characters: where it is, what it holds and what it tried lately."""

    FEET = 0.035  # how far they are below its middle

    def __init__(self, name: str, output) -> None:
        self.name, self.output = name, output
        self.tracker: MoveTracker | None = None
        self.held = "empty"
        self.stuck = 0
        self.recent: deque[Try] = deque(maxlen=8)

    @property
    def at(self) -> tuple[float, float] | None:
        """Our feet, since that's what has to be near a thing on the deck."""
        return (self.tracker.x, self.tracker.y + self.FEET) if self.tracker else None


class Learner:
    CLOSE = 0.045  # how near counts as there, as a share of the picture's height
    WALK, NO_PROGRESS = 4.0, 0.6  # seconds

    def __init__(self, feed, spotter, outputs: dict, lessons: Lessons, folder: Path | None = None,
                 log=print, clock=time.monotonic, sleep=time.sleep) -> None:  # fmt: skip
        self.feed, self.spotter, self.lessons = feed, spotter, lessons
        self.sailors = [Sailor(name, out) for name, out in outputs.items()]
        self.folder, self.log, self.clock, self.sleep = folder, log, clock, sleep
        self.tries: list[Try] = []
        self.progress = 0  # times the game's marker moved on
        self._marker: Thing | None = None  # where the game's marker is, seen twice
        self._maybe: Thing | None = None  # seen once somewhere else
        self._looks = 0
        self._talked = True  # one that's already going on when we start isn't our doing
        self.stop = lambda: False
        self.way_in = WayIn(outputs, feed.grab, sleep, log)
        self._where = ""

    def hold(self, sailor: Sailor, action: Action, seconds: float) -> None:
        end = self.clock() + seconds
        while self.clock() < end and not self.stop():
            sailor.output.apply(action)
            self.sleep(0.04)

    def press(self, sailor: Sailor, command: str, aim=None, point=None) -> None:
        if screen(self.feed.grab().rgb) not in ("game", "talk"):
            return  # the game may have gone back to its menus while we were walking
        self.hold(sailor, Action(buttons=frozenset({BUTTONS[command]}), aim=aim, point=point), 0.12)
        sailor.output.release_all()

    def find(self, sailor: Sailor) -> bool:
        """Wiggle and watch who moves. Someone at a wheel or cannon can't, so let go and retry."""
        for attempt in range(2):
            agent = Agent(None, None, self.feed, sailor.output, clock=self.clock, sleep=self.sleep)
            me = agent.find_myself(tries=2)
            if me:
                sailor.tracker = MoveTracker(me.x, me.y)
                sailor.stuck = 0
                self.log(f"{sailor.name}: found myself at {me.x:.2f}, {me.y:.2f}")
                return True
            if attempt == 0:
                self.press(sailor, "drop")
                self.sleep(0.5)
        self.log(f"{sailor.name}: can't find myself")
        sailor.tracker = None
        return False

    def walk(self, sailor: Sailor, at: tuple[float, float], close: float) -> bool:
        """Go there, watching where we are. False if something was in the way."""
        start = progress = self.clock()
        best = math.inf
        while not self.stop():
            frame, now = self.feed.grab(), self.clock()
            if screen(frame.rgb) != "game":
                sailor.output.release_all()
                return False
            sailor.tracker.update(frame.rgb)
            height, width = frame.rgb.shape[:2]
            x, y = sailor.at
            dx, dy = (at[0] - x) * width / height, at[1] - y
            far = math.hypot(dx, dy)
            if far < best - 0.01:
                best, progress = far, now
            blocked = now - progress > self.NO_PROGRESS or now - start > self.WALK
            if far <= close or blocked:
                sailor.output.release_all()
                there = far <= close * 1.6
                sailor.stuck = 0 if there else sailor.stuck + 1
                return there
            sailor.output.apply(Action((dx / far, dy / far)))
            self.sleep(0.08)  # long enough to see a step
        return False

    def window(self, at: tuple[float, float], seconds: float = 0.35) -> list[np.ndarray]:
        """A few pictures of the area around a place."""
        out, end = [], self.clock() + seconds
        while self.clock() < end or len(out) < 3:
            rgb = self.feed.grab().rgb
            height, width = rgb.shape[:2]
            x, y, r = int(at[0] * width), int(at[1] * height), height // 7
            out.append(rgb[max(0, y - r) : y + r, max(0, x - r) : x + r])
            self.sleep(0.06)
        return out

    def ideas(self, sailor: Sailor) -> list[Try]:
        things = [t for t in self.spotter.things if t.kind != "marker"]
        out = []
        for t in things:
            # Swinging at the deck looks like a result, because the sailor itself moves.
            for command in ("attack",) if t.kind == "enemy" else ("interact", "pick_up"):
                key = f"{sailor.held}: {command} {t.kind}"
                out.append(Try(command, t.kind, (t.x, t.y), key))
        spot = (self.lessons.rng.uniform(0.27, 0.75), self.lessons.rng.uniform(0.38, 0.55))
        out.append(Try("interact", "floor", spot, f"{sailor.held}: interact floor"))
        if sailor.held != "empty":
            out.append(Try("drop", "it", spot, f"{sailor.held}: drop it"))
        return out

    def wanted(self) -> Thing | None:
        """The thing the game's marker hangs over: the nearest one below it."""
        marker = next((t for t in self.spotter.things if t.kind == "marker"), None)
        below = [
            t for t in self.spotter.things
            if marker and t.kind != "marker" and abs(t.x - marker.x) < 0.06
            and 0 < t.y - marker.y < 0.25
        ]  # fmt: skip
        return min(below, key=lambda t: math.dist((t.x, t.y), marker[1:]), default=None)

    def choose(self, sailor: Sailor) -> Try:
        wanted = self.wanted()

        def score(idea: Try) -> float:
            again = sum(
                old.key == idea.key and math.dist(old.at, idea.at) < 0.04 for old in sailor.recent
            )
            goal = wanted and idea.thing == wanted.kind and math.dist(idea.at, wanted[1:]) < 0.01
            walls = sum(
                old.result == NO_WAY and math.dist(old.at, idea.at) < 0.06 for old in sailor.recent
            )
            return self.lessons.guess(idea.key) * 0.5**again * 0.3**walls * (2.0 if goal else 1.0)

        return max(self.ideas(sailor), key=score)

    def turn(self, sailor: Sailor) -> None:
        where = screen(self.feed.grab().rgb)
        if where != self._where:
            self.log(f"on screen: {where}")
            self._where = where
        if where not in ("game", "talk"):
            for each in self.sailors:
                each.tracker, each.held = None, "empty"
            self._marker = self._maybe = None
            self._talked = True
            self.way_in.step(where)
            return
        if where == "talk":
            if not self._talked:
                self.moved_on("a conversation started")
            self._talked = True
            self.press(sailor, "interact")
            self.log("a conversation: moving it on")
            self.sleep(1.0)
            return
        self._talked = False
        if sailor.tracker is None or sailor.stuck >= 2:
            if not self.find(sailor):
                self.sleep(0.3)
                return
        idea = self.choose(sailor)
        idea.t = self.clock()
        reached = True
        if idea.command != "drop":
            close = self.CLOSE * (3 if idea.command == "attack" else 1)
            reached = self.walk(sailor, idea.at, close)
        if self.stop():
            return
        if reached:
            here = idea.at if idea.command == "attack" else sailor.at
            quiet, before = self.window(here), self.window(here)
            aim = None
            if idea.command == "attack":
                dx, dy = idea.at[0] - sailor.at[0], idea.at[1] - sailor.at[1]
                size = math.hypot(dx, dy) or 1.0
                aim = (dx / size, dy / size)
            self.press(sailor, idea.command, aim, idea.at if aim else None)
            self.sleep(0.6)
            after = self.window(here)
            # What changes without us, such as water, doesn't count.
            noise, change = settled_change(quiet, before), settled_change(before, after)
            good = change > max(CHANGED, 2.5 * noise)
            if not good:
                self.lessons.learn(idea.key, bad=1)
            idea.result = f"changed {change} pixels" if good else "nothing happened"
            if good:
                self._hands(sailor, idea)
        else:
            idea.result = NO_WAY
        sailor.recent.append(idea)
        self.tries.append(idea)
        self.log(f"{sailor.name}: {idea.key} at {idea.at[0]:.2f}, {idea.at[1]:.2f}: {idea.result}")
        self._note(sailor, idea)

    def _hands(self, sailor: Sailor, idea: Try) -> None:
        if idea.command in ("interact", "pick_up") and idea.thing in CARRIED:
            sailor.held = idea.thing if sailor.held == "empty" else "empty"
        elif idea.command in ("drop", "interact"):
            sailor.held = "empty"

    def check_progress(self) -> None:
        """When the game's marker moves on, credit what was just done. That's the real reward."""
        if self.spotter.looks == self._looks:
            return
        self._looks = self.spotter.looks
        marker = next((t for t in self.spotter.things if t.kind == "marker"), None)
        if marker is None:
            return  # more often overlooked than gone
        if self._marker and math.dist(marker[1:], self._marker[1:]) < 0.06:
            self._maybe = None
            return
        if self._maybe is None or math.dist(marker[1:], self._maybe[1:]) > 0.06:
            self._maybe = marker  # wait for a second look before believing it
            return
        first, self._marker, self._maybe = self._marker is None, marker, None
        if first:
            return
        self.moved_on("the goal marker moved")

    def moved_on(self, why: str) -> None:
        """The game moved on. The latest tries that did something get the credit, newest most."""
        self.progress += 1
        self.log(f"   PROGRESS: {why}")
        did = [
            t for t in self.tries if t.result.startswith("changed") and self.clock() - t.t < 25
        ]  # fmt: skip
        for idea, good in zip(reversed(did), (4, 2, 1), strict=False):
            self.lessons.learn(idea.key, good=good)
            self.log(f"   credit {good}: {idea.key}")

    def _note(self, sailor: Sailor, idea: Try) -> None:
        """Keep the picture and the result, for a later training. Never in the project."""
        n = len(self.tries)
        if self.folder is None or n > MOST_PICTURES:
            return
        from PIL import Image

        self.folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.feed.grab().rgb).save(self.folder / f"{n:05d}.jpg", quality=88)
        note = {
            "picture": n, "sailor": sailor.name, "me": sailor.at, "tried": idea.key, "at": idea.at,
            "result": idea.result, "seen": [list(t) for t in self.spotter.things],
        }  # fmt: skip
        with open(self.folder / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(note) + "\n")

    def run(self, seconds: float, stop=lambda: False) -> None:
        end = self.clock() + seconds
        self.stop = lambda: stop() or self.clock() > end
        n = 0
        try:
            while not self.stop():
                try:
                    self.check_progress()
                    self.turn(self.sailors[n % len(self.sailors)])
                except FeedStalled as exc:
                    self.log(f"waiting: {exc}")
                    self.sleep(0.5)
                n += 1
        finally:
            for sailor in self.sailors:
                sailor.output.apply(IDLE)
                sailor.output.release_all()
