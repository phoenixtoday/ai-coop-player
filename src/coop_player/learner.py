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

from .brains.live import point_at
from .brains.model import ERRORS
from .companion.memory import default_path
from .controls import IDLE, Action
from .explore import CELL, Atlas, Chart, MoveTracker, Sight, Views, moving, scrolled
from .feed import FeedStalled
from .games import fools_eyes
from .games.base import Thing
from .games.fools_eyes import SLACK, WIDE, crab, health, ship_shift
from .games.fools_labels import labels
from .games.fools_screens import WayIn, screen, shop, speech
from .vision import _blur

# What we call a thing, and the plain words with which the model finds it. The wording matters:
# asked for a "hole", it points at the round plates.
LOOK_FOR = {
    "marker": "white marker bubble with a small arrow under it",
    "plate": "round blue floor plate",
    "hole": "black broken gap in the deck",
    "plank": "loose brown plank",
    "ammo": "pile of cannonballs",
    "cannon": "cannon",
    "wheel": "ship's helm with wooden spokes, on the right",
    "paddles": "paddle wheel at the back",  # only here so it isn't taken for the helm
    "arrow": "small yellow arrow pointing down",
    "enemy": "sea monster",
    "tendril": "sparkling green tentacle in the water",
    "pier": "red wooden pier leading to the water",
    "ship": "wooden ship on the water",
    "stairs": "wide stone staircase",
    "bridge": "red wooden bridge or steps",
    "beach": "sandy beach",
}
WAYS_ON = {"stairs", "bridge", "beach"}  # these lead to other parts of the island
LANDMARKS = {"pier", "ship"} | WAYS_ON
BELIEVED = 2  # looks from different spots that agree. What the model invents rarely does
ASHORE = (
    "pier",
    "ship",
    "stairs",
    "bridge",
    "beach",
    "marker",
)  # fewer, so quicker
ON_DECK = tuple(k for k in LOOK_FOR if k not in LANDMARKS)
EXACT = {"plank", "ammo", "hole"}
CARRIED = {"plank", "ammo", "cannon", "generator"}
SEEN_BY_CODE = ("hole", "plank", "generator", "shells", "stand", "cannon", "ammo")
USED = ("shells", "cannon", "stand", "plate", "hole")  # never to be picked up from their place
# What a thing in our hands is good for. With empty hands, these places have nothing to offer.
PURPOSE = {"plank": "hole", "generator": "plate", "cannon": "stand", "ammo": "cannon"}
FETCHED = ("plank", "generator")  # what code can tell to be in someone's hands
BUTTONS = {"interact": "interact", "pick_up": "carry_cannon", "drop": "drop", "attack": "fire"}
# Ways to harpoon something. The game doesn't say, so the best one is learned.
HARPOON = {
    "both buttons": (False, True),
    "fetch one, then both buttons": (True, True),
    "one button": (False, False),
    "fetch one, then one button": (True, False),
}
# Ways out of the cook's shop: where to stand first, and which way to walk from there.
SHOP_EXITS = {
    "the steps below": ((0.5, 0.78), (0.0, 1.0)),
    "the bridge on the left": ((0.2, 0.62), (-1.0, 0.0)),
    "the right": ((0.75, 0.65), (1.0, 0.0)),
}
BRIEFING = "This is the co-op game Ship of Fools, seen from above."
MOST_PICTURES = 3000
# Ways to swing at what climbs aboard: seconds pressed, seconds between. The best one is learned.
SWINGS = {"quick": (0.08, 0.17), "steady": (0.1, 0.4), "held": (0.6, 0.15)}
# A swing that was held long enough and let go while the ball is still in the air sends it back.
# Once it has landed, a swing only puts it out. When to let go, in seconds from when it lands, is
# learned.
RELEASE = {
    "0.6 s before": -0.6,
    "0.45 s before": -0.45,
    "0.3 s before": -0.3,
    "0.15 s before": -0.15,
}
SPEED = 190  # pixels a second that the ball flies
CHARGE = 1.0  # seconds
LANDS = 3.7  # seconds from when the ring shows to when the ball lands in it
FUSE = 2.75  # seconds from when it lands to when it blows a hole in the deck
HEAD = 0.033  # how far the middle of a sailor is below its head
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
        self.kinds = ASHORE
        self.stop = threading.Event()
        if start:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while not self.stop.is_set():
            self.look()
            self.stop.wait(0.05)

    def look(self) -> None:
        names = {LOOK_FOR[kind]: kind for kind in self.kinds}
        try:
            frame = self.feed.grab(wait=2.0)
            seen = point_at(self.model, frame.rgb, list(names), BRIEFING)
        except (*ERRORS, FeedStalled) as exc:
            self.errors.append(f"{type(exc).__name__}: {exc}")
            self.stop.wait(0.5)
            return
        things = {(names[t.kind], round(t.x, 2), round(t.y, 2)): t for t in seen}
        self.things = [
            t._replace(kind=names[t.kind]) for t in things.values()
            if not (t.y < 0.25 and (t.x > 0.92 or t.x < 0.11))  # the icons in the corners
        ]  # fmt: skip
        self.frame, self.looks = frame, self.looks + 1


def dark(pictures: list[np.ndarray]) -> float:
    """How much of a place is nearly black, as a hole is."""
    return float((np.median(np.stack(pictures), axis=0).max(-1) < 75).mean())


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
    fetched: str = ""  # the lesson that brought what we used
    long: bool = False  # keep the button down for a while


class Sailor:
    """One of the two characters: where it is, what it holds and what it tried lately."""

    FEET = 0.035  # how far they are below its middle

    def __init__(self, name: str, output) -> None:
        self.name, self.output = name, output
        self._tracker: MoveTracker | None = None
        self.before: MoveTracker | None = None  # the last one, for its count of the scrolling
        self.held = "empty"
        self.fetched = ""  # the lesson that put it in our hands
        self.took = 0.0  # when we last picked something up
        self.stuck = 0
        self.recent: deque[Try] = deque(maxlen=8)
        # For following the other one ashore:
        self.route: list[tuple[int, int]] = []
        self.bumped: set[tuple[int, int]] = set()  # where we couldn't pass lately
        self.cell: tuple[int, int] | None = None
        self.since = 0.0  # when we came to that place
        self.look_again = 0.0  # when to try finding ourselves again
        self.walking = False
        self.sure = False  # the game itself told us what we hold
        self.glimpse: tuple[float, float] | None = None  # where plain code last saw us on deck

    @property
    def tracker(self) -> MoveTracker | None:
        return self._tracker

    @tracker.setter
    def tracker(self, new: MoveTracker | None) -> None:
        self.before = self._tracker or self.before
        self._tracker = new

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
        self.done = self.changed = self.no_way = 0  # tries, over all games
        self.lost = 0  # ships
        self._game_began = clock()
        self.progress = 0  # times the game's marker moved on
        self._marker: Thing | None = None  # where the game's marker is, seen twice
        self._maybe: Thing | None = None  # seen once somewhere else
        self._looks = 0
        self._talked = True  # one that's already going on when we start isn't our doing
        self.stop = lambda: False
        self.way_in = WayIn(outputs, feed.grab, sleep, log)
        self._where = ""
        self.atlas = Atlas(lessons.path.with_name("ship_of_fools_maps.json"))
        self.island = self.chart = self.atlas.chart("island")
        self.views = Views(lessons.path.with_name("ship_of_fools_views"))
        self.placed = False  # do we know where on the island we are?
        self._from_start = False  # did we see this game begin?
        self._aboard = False
        self._last_cell: tuple[int, int] | None = None  # the last place ashore
        self._heading = (1, 0)
        self._bumps = 0
        self._pictured = -math.inf
        self._spot: tuple[tuple[int, int], float] | None = None  # where we are, and since when
        self._wander: tuple[int, int] | None = None  # where to go to get out of a circle
        self._scenery: list[tuple[float, float]] = []  # red things that turned out not to be crabs
        self._mapped = 0
        self._labelled = False
        self._broke_off = False
        self._lay: list[Thing] = []  # what was lying around at the last look
        self._ring_until = -math.inf
        self._ring_at = (0.0, 0.0)
        self._shift = (0, 0)  # how far the ship is from its usual place on screen
        self._dock_noted = -math.inf
        self._goal_again = 0.0  # not going back to where we boarded before this time
        self._boarded = False  # in this game
        self._stepped_off = False
        self._played = -math.inf  # when we last saw the game itself
        self._sailing = False  # since the last ship we lost
        self._foe: tuple[float, float] | None = None  # the crab beside the ship, last we saw it
        self._foe_seen = -math.inf
        self._reload_after = self._swat_after = -math.inf
        self._stalled = 0  # times that a paused game didn't react
        self._caught: list[tuple] = []  # what the last looks said about something to harpoon
        self._caught_look = 0
        self._harpoon_after = -math.inf
        self._gunner: Sailor | None = None  # stays at a cannon, in a thread of its own
        self._refused: dict[str, float] = {}  # who couldn't use a cannon, and when
        self._fired = False
        self._manning = False  # on the way to a cannon, where a ball is no reason to turn back
        self._red = 0  # how often the first player was seen on deck with red hair
        self._post: threading.Thread | None = None
        self._relieved = False
        self._dry: tuple | None = None  # the manned cannon, if it's empty, and since when
        self._waits: float | None = None  # since when the wheel is all that's left to do
        self._wheel_after, self._misses = -math.inf, 0
        self._reloading = False  # which is worth more than one more ball put out
        self._armed_until = -math.inf  # there's a cannon on a stand, as far as we know
        self._goal_before: tuple[int, int] | None = None
        self._docked = False  # the ship is off its usual place, so we haven't sailed yet
        self._deck: np.ndarray | None = None  # the picture in which we saw we're on the ship
        self._marker_look: np.ndarray | None = None
        self._heard: list[np.ndarray] = []  # first lines of this game's conversations

    def hold(self, sailor: Sailor, action: Action, seconds: float) -> None:
        end = self.clock() + seconds
        while self.clock() < end and not self.stop():
            sailor.output.apply(action)
            self.sleep(0.04)

    def press(self, sailor: Sailor, command: str, aim=None, point=None) -> None:
        if screen(self.feed.grab().rgb) not in ("game", "talk"):
            return  # the game may have gone back to its menus while we were walking
        act = Action(buttons=frozenset({BUTTONS[command]}), aim=aim, point=point)
        for _ in range(5 if command == "attack" else 1):  # one swing rarely settles it
            self.hold(sailor, act, 0.12)
            sailor.output.release_all()
            self.sleep(0.15 if command == "attack" else 0)
        if point:  # the crosshair stays where it was put, and would hide what's under it
            self.hold(sailor, Action(point=(0.5, 0.03)), 0.05)

    def find(self, sailor: Sailor) -> bool:
        """Wiggle and watch who moves. Someone at a wheel or cannon can't, so let go and retry."""
        for attempt in range(2):
            if at := self._wiggle(sailor):
                sailor.tracker, sailor.stuck = MoveTracker(*at), 0
                if sailor is self.sailors[0] and not self.on_deck():
                    self._see_myself(sailor, self.feed.grab().rgb)
                    at = sailor.at
                    self.place(sailor)
                self.log(f"{sailor.name}: found myself at {at[0]:.2f}, {at[1]:.2f}")
                return True
            if attempt == 0:
                self.press(sailor, "drop")
                self.sleep(0.5)
        self.log(f"{sailor.name}: can't find myself")
        sailor.tracker = None
        return False

    def _see_myself(self, sailor: Sailor, rgb: np.ndarray) -> None:
        """Ashore a bird or some mist can pass for us. Our looks can't, if we know them from the
        ship, where no strangers walk about."""
        if self._red < 5 or sailor is not self.sailors[0]:
            return
        if (head := fools_eyes.redhead(rgb)) is None:
            return
        at, t = (head[0], head[1] + HEAD), sailor.tracker
        if math.dist((t.x, t.y), at) > 0.08:
            t.x, t.y = at

    def _know(self, rgb: np.ndarray) -> None:
        """On the ship plain code can see who is where, so nobody loses themselves in a scuffle."""
        if not (self._labelled and self._aboard):
            return
        seen = fools_eyes.sailors(rgb, self._shift)
        if "green" in seen:  # in town the first player can change, so go by the latest looks
            red = fools_eyes.redhead(fools_eyes.plain(rgb)[0])
            same = red is not None and math.dist(red, seen["green"]) < 0.03
            self._red = min(10, self._red + 1) if same else max(0, self._red - 1)
        for sailor in self.sailors:
            at = seen.get(sailor.name)
            if at is None:
                continue
            at, before = (at[0], at[1] + HEAD), sailor.glimpse
            sailor.glimpse = at
            t = sailor.tracker
            # Something may look like us for a moment. Twice in a row it's really us.
            if (before and math.dist(before, at) < 0.06) or (
                t and math.dist((t.x, t.y), at) < 0.06
            ):
                if t is None:
                    sailor.tracker, sailor.stuck = MoveTracker(*at), 0
                    sailor.tracker._old = rgb
                else:
                    t.x, t.y = at

    def _wiggle(self, sailor: Sailor) -> tuple[float, float] | None:
        """Where things move while we push but not while we stand still, scrolling taken out."""

        def motion(action: Action | None, seconds: float) -> np.ndarray:
            total, n, old = 0.0, 0, self.feed.grab().rgb
            end = self.clock() + seconds
            while self.clock() < end:
                if action:
                    sailor.output.apply(action)
                self.sleep(0.08)
                new = self.feed.grab().rgb
                total = total + (moving(old, new, scrolled(old, new) or (0, 0))[::2, ::2] > 30)
                n, old = n + 1, new
            sailor.output.release_all()
            return total / max(n, 1)

        idle = motion(None, 0.6)
        pushes = [
            motion(Action(d), 0.32) for d in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
        ]
        height, width = idle.shape
        r = height // 20

        def ours(push: np.ndarray) -> np.ndarray:
            return _blur(np.clip(push - 1.5 * idle, 0, None).astype(np.float32), r)

        # A wall may block some of the ways, so the best two count.
        maps = sorted((ours(p) for p in pushes), key=lambda m: float(m.max()))
        both = maps[-1] + maps[-2]
        if both.max() < 0.16:
            return None
        y, x = np.unravel_index(int(both.argmax()), both.shape)
        last = ours(pushes[-1])  # the newest push shows best where we are now
        y0, x0 = max(0, y - 4 * r), max(0, x - 4 * r)
        near = last[y0 : y + 4 * r, x0 : x + 4 * r]
        if near.max() > 0.06:
            y, x = np.unravel_index(int(near.argmax()), near.shape)
            y, x = y + y0, x + x0
        return float(x / width), float(y / height)

    def _playing(self, rgb: np.ndarray) -> bool:
        """Is this the game itself? A flicker isn't the end of it."""
        where, now = screen(rgb), self.clock()
        if where == "game":
            self._played = now
        return where == "game" or (where == "unknown" and now < self._played + 0.8)

    def walk(self, sailor: Sailor, at: tuple[float, float], close: float) -> bool:
        """Go there, watching where we are. False if something was in the way."""
        start = progress = self.clock()
        best = math.inf
        was = tuple(sailor.tracker.scroll)
        while not self.stop():
            frame, now = self.feed.grab(), self.clock()
            if not self._playing(frame.rgb):
                sailor.output.release_all()
                return False
            danger = self._labelled and self._aboard and sailor.held != "cannon"
            danger = danger and not self._reloading
            if danger and (self._crab(frame.rgb) or (not self._manning and self._ring(frame.rgb))):
                sailor.output.release_all()
                self._broke_off = True
                return False
            sailor.tracker.update(frame.rgb)
            self._know(frame.rgb)
            height, width = frame.rgb.shape[:2]
            x, y = sailor.at
            moved = [now_at - then for now_at, then in zip(sailor.tracker.scroll, was, strict=True)]
            dx, dy = (at[0] + moved[0] - x) * width / height, at[1] + moved[1] - y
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

    def cell(self, sailor: Sailor) -> tuple[int, int]:
        """Where we are on the map."""
        t = sailor.tracker
        return self._cell_at((t.x - t.scroll[0]) * 16 / 9, t.y - t.scroll[1])

    @staticmethod
    def _cell_at(x: float, y: float) -> tuple[int, int]:
        return math.floor(x / CELL + 0.5), math.floor(y / CELL + 0.5)

    def _bring_mate(self, leader: Sailor) -> None:
        """Know where the other one is, so it can come along."""
        for mate in self.sailors[1:]:
            if mate.tracker or self.clock() < mate.look_again:
                continue
            leader.output.release_all()
            mate.look_again = self.clock() + 15
            mate.route, mate.cell, mate.walking = [], None, False
            mate.bumped = set()
            found = self.find(mate)
            rgb = self.feed.grab().rgb
            leader.tracker.update(rgb, still=True)
            if found:
                mate.tracker._old = rgb

    def _follow(self, leader: Sailor, rgb: np.ndarray) -> None:
        """One step of the others after the leader. Everyone has to stay in the picture, so one
        who stays behind would hold the leader back."""
        now = self.clock()
        for mate in self.sailors[1:]:
            if mate.tracker is None:
                continue
            mate.tracker.update(rgb, still=not mate.walking)
            mate.tracker.scroll = list(leader.tracker.scroll)
            here, there = self.cell(mate), self.cell(leader)
            if math.dist(here, there) <= 2.5:
                mate.output.release_all()
                mate.walking, mate.cell = False, None
                continue
            if here != mate.cell:
                mate.cell, mate.since = here, now
            if mate.route and mate.route[0] == here:
                mate.route.pop(0)
            if now - mate.since > 0.7:  # something is in the way
                if mate.route:
                    mate.bumped.add(mate.route[0])
                mate.route, mate.since = [], now
                if len(mate.bumped) > 8:  # more likely we follow the wrong thing
                    mate.output.release_all()
                    mate.tracker = None
                    continue
            route = mate.route
            if not route or math.dist(route[0], here) > 2.3 or math.dist(route[-1], there) > 3:
                route = mate.route = self.chart.route(here, there, (1, 0), avoid=mate.bumped)
            to = route[0] if route else there
            t = mate.tracker
            dx = to[0] * CELL - (t.x - t.scroll[0]) * 16 / 9
            dy = to[1] * CELL - (t.y - t.scroll[1])
            far = math.hypot(dx, dy) or 1e-6
            mate.walking = True
            mate.output.apply(Action((dx / far, dy / far)))

    def _halt(self) -> None:
        for each in self.sailors:
            each.output.release_all()
            each.walking = False

    def explore(self, sailor: Sailor, seconds: float = 6.0) -> None:
        """Walk to where we once boarded the ship, or else to ground we don't know yet."""
        rgb, t = self.feed.grab().rgb, sailor.tracker
        if screen(rgb) != "game":
            return
        t.update(rgb)
        if not self.placed:
            self.place(sailor)
        elif known := self.views.locate(rgb, near=t.scroll):  # small errors add up otherwise
            t.scroll = list(known)
        if self._in_circles(sailor):
            return
        self._bring_mate(sailor)
        chart, end = self.chart, self.clock() + seconds
        route, best, progress = [], math.inf, self.clock()
        lure = None
        while self.clock() < end and not self.stop():
            frame, now = self.feed.grab(), self.clock()
            if screen(frame.rgb) != "game":
                break
            if shop(frame.rgb):  # it leads nowhere, so don't come this way again
                self._halt()
                for cell in route[:1]:
                    chart.walls.add(cell)
                if lure:
                    self._dud(chart, lure)
                sailor.tracker = sailor.before = None
                return
            sailor.tracker.update(frame.rgb)
            self._see_myself(sailor, frame.rgb)
            if sailor.tracker.lost:
                self.log("   the scene jumped")
                sailor.output.release_all()
                sailor.tracker = sailor.before = None
                return
            here = self._last_cell = self.cell(sailor)
            self._follow(sailor, frame.rgb)
            if self.placed:
                if known := self.views.add(frame.rgb, sailor.tracker.scroll):
                    self._halt()
                    self.log("   lost count, but I know this place")
                    sailor.tracker.scroll = list(known)
                    route, self._wander, self._spot = [], None, None
                    continue
            chart.passed(here)
            if self._wander and math.dist(here, self._wander) <= 1.5:
                self._wander, route = None, []
            if self._landmarks(chart, frame.rgb, sailor) and lure is None:
                route = []  # something worth walking to
            if lure and (
                math.dist(here, lure.cell) <= 1.5
                or (not route and math.dist(here, lure.cell) <= 3)
            ):  # fmt: skip
                self._halt()
                self.log(f"   at the {lure.kind}")
                self._dud(chart, lure)
                lure, route = None, []
                self.press(sailor, "interact")
                progress = self.clock()
                continue
            goal = chart.goal if self.clock() >= self._goal_again else None
            if goal and math.dist(here, goal) <= 1 and not self._wander:
                self._halt()
                self.press(sailor, "interact")
                self.sleep(1.5)
                if screen(self.feed.grab().rgb) == "game":
                    chart.search, self._goal_again = chart.goal, self.clock() + 45
                    self.log("   nothing right here, so looking around")
                    route, progress = [], self.clock()
                    continue
                break
            if route and route[0] == here:
                route.pop(0)
                best, progress, self._bumps = math.inf, now, 0
            if not route or math.dist(route[0], here) > 2.3:
                lure = None if goal or chart.search else self._lure(chart)
                worth = self._worth if self.placed else None
                target = self._wander or goal or (lure and lure.cell)
                route = chart.route(here, target, self._heading, worth=worth)
                if lure and (not route or self.clock() > lure.until):
                    self._dud(chart, lure)
                    lure, route = None, []
                    continue
                if not route and chart.search is not None:
                    chart.search = None  # looked everywhere around it
                    continue
                if not route:
                    # Walled in on paper, so the paper is wrong, but most likely just around us.
                    close = {w for w in chart.walls if math.dist(w, here) <= 2.9}
                    chart.walls -= close or set(chart.walls)
                    break
                best, progress = math.inf, now
            t = sailor.tracker
            x, y = (t.x - t.scroll[0]) * 16 / 9, t.y - t.scroll[1]
            dx, dy = route[0][0] * CELL - x, route[0][1] * CELL - y
            far = math.hypot(dx, dy) or 1e-6
            if far < best - 0.008:
                best, progress = far, now
            if now - progress > 0.45 and (mate := self._held_back(sailor, dx, dy)):
                sailor.output.release_all()  # it's the edge of the picture, not a wall
                if now - progress > 4:
                    self.log(f"   {mate.name} doesn't come along, so looking for it again")
                    mate.output.release_all()
                    mate.tracker, mate.look_again = None, 0.0
                    break
                self.sleep(0.06)
                continue
            if now - progress > 0.45:
                self._halt()
                chart.bump(route[0])
                if lure and math.dist(here, lure.cell) <= 3:  # as near as we can get
                    self._dud(chart, lure)
                    lure = None
                self._bumps += 1
                self.press(sailor, "interact")  # what's in the way may be what we need
                self.sleep(0.3)
                if self._bumps >= 6:  # held by a wheel, or we follow the wrong thing
                    self._bumps, sailor.tracker = 0, None
                    break
                self._heading = self.lessons.rng.choice([(1, 0), (0, 1), (-1, 0), (0, -1)])
                route, progress = [], self.clock()
                continue
            self._heading = (route[0][0] - here[0], route[0][1] - here[1])
            sailor.output.apply(Action((dx / far, dy / far)))
            self.sleep(0.06)
        self._halt()
        self.atlas.save()
        rgb = self.feed.grab().rgb
        if screen(rgb) == "game" and (shift := ship_shift(rgb, WIDE)):
            self._note_dock(rgb, shift)
        if self.folder and self.clock() - self._pictured > 12:  # to see later how it went
            from PIL import Image

            self._pictured = self.clock()
            self.folder.mkdir(parents=True, exist_ok=True)
            name = self.folder / f"ashore-{int(self.clock() - self._game_began):05d}.jpg"
            Image.fromarray(self.feed.grab().rgb).save(name, quality=85)
        self.log(
            f"{sailor.name}: explored to {self.cell(sailor) if sailor.tracker else 'a dead end'}, "
            f"{len(chart.here_now)} places seen, {len(chart.walls)} walls"
        )

    def leave_shop(self) -> None:
        """Walk both sailors out of the cook's shop, and learn which way out works."""
        way = max(SHOP_EXITS, key=lambda w: self.lessons.guess(f"leave the shop: {w}"))
        spot, push = SHOP_EXITS[way]
        inside = lambda: shop(self.feed.grab().rgb)  # noqa: E731
        for sailor in self.sailors:
            if not inside():
                break
            self.hold(sailor, Action((1.0, 0.0)), 1.2)  # out from behind the cards
            if self.find(sailor):
                if sailor.at[1] < 0.6:  # around the end of the table
                    self.walk(sailor, (0.7, sailor.at[1]), 0.05)
                    self.walk(sailor, (0.7, 0.68), 0.05)
                self.walk(sailor, spot, 0.04)
        end = self.clock() + 4
        while inside() and self.clock() < end and not self.stop():
            for sailor in self.sailors:
                sailor.output.apply(Action(push))
            self.sleep(0.05)
        self._halt()
        out = not inside() and screen(self.feed.grab().rgb) in ("game", "unknown")
        self.lessons.learn(f"leave the shop: {way}", good=int(out), bad=int(not out))
        self.log(f"SHOP: leaving by {way}: {'we are out' if out else 'still in it'}")
        for sailor in self.sailors:
            sailor.tracker = sailor.before = None

    def _in_circles(self, sailor: Sailor) -> bool:
        """If we've been around one spot for a while, look again who and where we are, and then go
        somewhere else first."""
        here, now = self.cell(sailor), self.clock()
        if self._spot is None or math.dist(here, self._spot[0]) > 5:
            self._spot = (here, now)
        if now - self._spot[1] < 40:
            return False
        others = [c for c in sorted(self.chart.walked) if 8 <= math.dist(c, here) <= 25]
        self._wander = self.lessons.rng.choice(others) if others else None
        self.log(f"   going in circles at {here}, so trying {self._wander} first")
        self._spot = None
        for each in self.sailors:
            each.tracker, each.look_again = None, 0.0
        return True

    def _held_back(self, leader: Sailor, dx: float, dy: float) -> Sailor | None:
        """Who keeps the view from scrolling, if we're pushing against the picture's edge."""
        x, y = leader.tracker.x, leader.tracker.y
        size = math.hypot(dx, dy) or 1.0
        at_edge = (
            (x < 0.07 and dx < -0.4 * size) or (x > 0.93 and dx > 0.4 * size)
            or (y < 0.12 and dy < -0.4 * size) or (y > 0.88 and dy > 0.4 * size)
        )  # fmt: skip
        return self.sailors[1] if at_edge and len(self.sailors) > 1 else None

    def _landmarks(self, chart: Chart, rgb: np.ndarray, sailor: Sailor) -> bool:
        """Put what the model just saw on the map. True if a landmark became believable."""
        if self.spotter.looks == self._mapped or self.spotter.frame is None:
            return False
        self._mapped, old = self.spotter.looks, self.spotter.frame
        things, shift = self.spotter.things, scrolled(old.rgb, rgb)
        if shift is None:
            return False
        before = sum(s.looks >= BELIEVED for s in chart.sights)
        t = sailor.tracker
        for thing in things:
            if thing.kind in LANDMARKS:
                x = (thing.x + shift[0] / rgb.shape[1] - t.scroll[0]) * 16 / 9
                y = thing.y + shift[1] / rgb.shape[0] - t.scroll[1]
                chart.sight(thing.kind, self._cell_at(x, y), tuple(t.scroll))
        return sum(s.looks >= BELIEVED for s in chart.sights) > before

    def _worth(self, cell: tuple[int, int]) -> float:
        """Unknown ground around stairs and the like leads further than another corner."""
        news = min(self.views.news(cell[0] * CELL, cell[1] * CELL) / CELL, 12)
        near = [(cell[0] + i, cell[1] + j) for i in range(-2, 3) for j in range(-2, 3)]
        # Ground lined with walls is the foot of a cliff rather than a way on.
        way_on = any(
            s.kind in WAYS_ON and s.looks >= BELIEVED and math.dist(s.cell, cell) <= 8
            for s in self.chart.sights
        )
        # A gap among places we know tells us little.
        known = sum(c in self.chart.walked for c in near)
        return 15.0 * way_on + news - 2.0 * known - 3.0 * sum(c in self.chart.walls for c in near)

    def _dud(self, chart: Chart, lure: Sight) -> None:
        """We went there, or couldn't. If we board near it after all, `boarded` puts it right."""
        lure.tried = True
        chart.duds.append((lure.kind, lure.cell))
        self.lessons.learn(f"walk to {lure.kind}", bad=1)

    def _lure(self, chart: Chart) -> Sight | None:
        """The most promising landmark we haven't been to."""
        open_ = [
            s for s in chart.sights
            if s.looks >= BELIEVED and not s.tried and s.kind not in WAYS_ON
        ]  # fmt: skip
        # Going by how often this kind led somewhere, it may be better to just look around.
        drawn = [(self.lessons.guess(f"walk to {s.kind}"), n) for n, s in enumerate(open_)]
        chance, n = max(drawn, default=(0.0, 0))
        lure = open_[n] if chance > 0.4 else None
        if lure and lure.until is None:
            lure.until = self.clock() + 25
            self.log(f"   walking to a {lure.kind} at {lure.cell}")
        return lure

    def new_game(self) -> None:
        self._game_began, self._from_start = self.clock(), True
        self._heard, self._aboard, self._last_cell = [], False, None
        self._spot = self._wander = None
        self._scenery = []
        self._boarded, self._docked, self._goal_again = False, False, 0.0
        for chart in (self.island, self.chart):
            chart.here_now, chart.search = set(), None
            for sight in chart.sights:
                sight.tried, sight.until = False, None
        self._heading, self._bumps = (1, 0), 0
        for each in self.sailors:
            each.tracker = each.before = None

    def boarded(self) -> None:
        """We got to the ship. Remember from where, and how long it took."""
        self._aboard = True
        if self._last_cell is None:
            return  # we were already here when we began
        if self._boarded:
            return  # we only stepped off for a moment
        self._boarded = True
        took, chart = round(self.clock() - self._game_began), self.chart
        note = "" if self._from_start else " (joined halfway)"
        self.log(f"ABOARD after {took} s{note}; from the start before: {self.island.seconds}")
        at_pier = self._docked or not self._labelled  # at sea, where we were says nothing
        if self._from_start and at_pier:
            self.island.seconds.append(took)
        if self.placed and at_pier:
            self._goal_before, chart.goal = chart.goal, self._last_cell
        led_here = set()
        for s in chart.sights:  # which landmarks lead somewhere is worth knowing
            near = math.dist(s.cell, self._last_cell) <= 6
            if near:
                led_here.add(s.kind)
        for kind in sorted(led_here):
            self.lessons.learn(f"walk to {kind}", good=3)
        chart.duds = [d for d in chart.duds if math.dist(d[1], self._last_cell) > 6]
        self.atlas.save()

    def stepped_off(self) -> None:
        """Back on land. On deck nobody counted from the island's start, so forget those counts."""
        self.log("   stepped off the ship")
        self._stepped_off = True
        if self._goal_before:  # perhaps we never were aboard, so go by where it was before
            self.chart.goal, self._goal_before = self._goal_before, None
            self.atlas.save()
        for each in self.sailors:
            each.tracker = each.before = None

    def place(self, sailor: Sailor) -> None:
        """Work out where on the island we are, from views we know or from where we just were."""
        rgb = self.feed.grab().rgb
        known = self.views.locate(rgb)
        off, self._stepped_off = self._stepped_off, False
        if off and not known and self.island.goal:  # then we're still about where we boarded
            x, y = self.island.goal
            t = sailor.tracker
            known = (t.x - x * CELL * 9 / 16, t.y - y * CELL)
        if known:
            sailor.tracker.scroll = list(known)
            sailor.tracker._old = rgb
            if not self.placed:
                self.log("   I know this place")
            self.placed, self.chart = True, self.island
            return
        if sailor.before:
            sailor.tracker.carry_on(sailor.before, rgb)
            if not sailor.tracker.lost:
                return
            sailor.tracker.lost = False
        # Nowhere we know. The first place ever starts the map; otherwise use a loose sheet.
        self.placed = not self.views.views
        self.chart = self.island if self.placed else Chart()
        self.log("   a new map" if self.placed else "   I don't know this place yet")

    def window(self, at: tuple[float, float], seconds: float = 0.35, r=None) -> list[np.ndarray]:
        """A few pictures of the area around a place."""
        out, end = [], self.clock() + seconds
        while self.clock() < end or len(out) < 3:
            rgb = self.feed.grab().rgb
            height, width = rgb.shape[:2]
            x, y, half = int(at[0] * width), int(at[1] * height), r or height // 7
            out.append(rgb[max(0, y - half) : y + half, max(0, x - half) : x + half])
            self.sleep(0.06)
        return out

    def ideas(self, sailor: Sailor) -> list[Try]:
        skip = {"marker", "arrow", "paddles", "tendril"} | LANDMARKS
        things = [t for t in self.seen() if t.kind not in skip]
        if self._docked and all(t.kind != "wheel" for t in things):
            # The model may not have answered yet, and a random spot can lead back up the pier.
            x, y = (at + off for at, off in zip(fools_eyes.WHEEL, self._shift, strict=True))
            things.append(Thing("wheel", x / 640, y / 360))
        carried = [(s.held, s.at) for s in self.sailors if s.held != "empty" and s.at]
        things = [
            t for t in things
            if not any(t.kind == held and math.dist((t.x, t.y), at) < 0.12 for held, at in carried)
        ]  # fmt: skip
        # The marker hangs over what matters, also when the eyes can't name that.
        things += [
            Thing("goal", t.x, t.y + 0.13)
            for t in self.seen()
            if t.kind == "marker" and not self.wanted()
        ]  # fmt: skip
        out = []
        if self._labelled:  # plain code sees the crab, and what the model takes for one isn't
            things = [t for t in things if t.kind != "enemy"]
            if fit := PURPOSE.get(sailor.held):
                things = [t for t in things if t.kind == fit]
            elif sailor.held == "empty":
                things = [t for t in things if t.kind not in ("plate", "hole")]
        for t in things:
            # Swinging at the deck looks like a result, because the sailor itself moves.
            if self._labelled:
                if not self._aboard_too(t):
                    continue
                key = f"{'docked, ' * self._docked}{sailor.held}: use {t.kind}"
                out.append(Try("use", t.kind, (t.x, t.y), key))
                out.append(Try("use", t.kind, (t.x, t.y), key + ", holding on", long=True))
                continue
            can = {"enemy": ("attack",), "goal": ("interact", "attack")}
            for command in can.get(t.kind, ("interact", "pick_up")):
                key = f"{sailor.held}: {command} {t.kind}"
                out.append(Try(command, t.kind, (t.x, t.y), key))
        spot = (self.lessons.rng.uniform(0.27, 0.75), self.lessons.rng.uniform(0.38, 0.55))
        if not self._labelled or not out:
            out.append(Try("interact", "floor", spot, f"{sailor.held}: interact floor"))
        useful = self._labelled and sailor.held in PURPOSE and self.clock() < sailor.took + 15
        if sailor.held != "empty" and not useful:
            out.append(Try("drop", "it", spot, f"{sailor.held}: drop it"))
        return out

    def _note_dock(self, rgb: np.ndarray, shift: tuple[int, int]) -> None:
        """Remember where on the island the ship lies, so that we always find back to it."""
        known = self.views.locate(rgb)
        if not known:
            return
        x, y = (316 + shift[0]) / 640, (178 + shift[1]) / 360  # the middle of the deck
        dock = self._cell_at((x - known[0]) * 16 / 9, y - known[1])
        if self.island.goal is None or math.dist(self.island.goal, dock) > 2:
            self.log(f"   the ship lies at {dock}")
            self.island.goal = dock
            self.atlas.save()

    def _aboard_too(self, thing: Thing) -> bool:
        """Is it on our deck? The model also sees things on the shore and in the water."""
        x, y = thing.x * 640 - self._shift[0], thing.y * 360 - self._shift[1]
        return 155 <= x <= 480 and 105 <= y <= 222

    def _read_label(self, sailor: Sailor, idea: Try) -> bool:
        """The game says beside us which button does something here. False if it says nothing."""
        for _ in range(5):  # it fades in
            found = labels(self.feed.grab().rgb, (sailor.at[0], sailor.at[1] - 0.06))
            if idea.thing in FETCHED and sailor.held == "empty":
                # Someone to talk to may stand beside it, with a label as well.
                found = [f for f in found if f.command == "pick_up"]
            elif idea.thing in USED:
                found = [f for f in found if f.command == "interact"]
            if found:
                idea.command = found[0].command
                if idea.command == "pick_up":
                    sailor.held = "empty"  # or it wouldn't offer that
                return True
            self.sleep(0.1)
        return False

    def seen(self) -> list[Thing]:
        """What the model found, moved along with the scrolling since then."""
        old = self.spotter.frame
        if old is None:
            return []
        now = self.feed.grab().rgb
        shift = scrolled(old.rgb, now)
        if shift is None:
            return []  # we're somewhere else by now
        dx, dy = shift[0] / now.shape[1], shift[1] / now.shape[0]
        things = [t._replace(x=t.x + dx, y=t.y + dy) for t in self.spotter.things]
        if self._labelled and self._aboard:  # code sees these at once, and invents nothing
            things = [t for t in things if t.kind not in SEEN_BY_CODE] + self._quick(now)
        return things

    def _quick(self, rgb: np.ndarray) -> list[Thing]:
        if self._docked:
            return []
        seen = fools_eyes.on_deck(rgb, self._shift)
        if seen["shells"]:  # there's only one, so the other green thing is ammo in our hands
            seen["generator"] = []
        if seen["generator"] or seen["shells"]:  # only now is there anything to shoot with
            seen |= fools_eyes.stands(rgb, self._shift)
            if seen["cannon"]:
                self._armed_until = self.clock() + 20
        return [Thing(kind, x, y) for kind, spots in seen.items() for x, y in spots]

    def _loose(self) -> list[Thing]:
        """What can be picked up, wherever it is now."""
        return [t for t in self._quick(self.feed.grab().rgb) if t.kind in FETCHED]

    @staticmethod
    def _beside(sailor: Sailor, spot: tuple[float, float]) -> bool:
        x, y = sailor.at
        return abs(spot[0] - x) * 640 < 34 and -30 < (spot[1] - y) * 360 < 16

    def _nearest(self, sailor: Sailor, thing: Thing) -> bool:
        """Is nobody else nearer to it? Two sailors often stand side by side."""
        far = {s.name: math.dist(s.at, thing[1:]) for s in self.sailors if s.at}
        return min(far, key=far.get) == sailor.name

    def _see_hands(self, sailor: Sailor) -> None:
        """A thing beside a sailor is being carried if none was lying at that place before."""
        loose, now = self._loose(), self.clock()
        near = [t for t in loose if self._beside(sailor, t[1:]) and self._nearest(sailor, t)]

        def lay(t: Thing) -> bool:
            return any(old.kind == t.kind and math.dist(old[1:], t[1:]) < 0.02 for old in self._lay)

        carried = [t for t in near if not lay(t)]
        if carried and sailor.held != carried[0].kind:
            sailor.held, sailor.took, sailor.sure = carried[0].kind, now, False
        elif sailor.held != "empty" and now > sailor.took + (
            1.5 if sailor.held in FETCHED and not sailor.sure else 25
        ):
            if not near:
                sailor.held = "empty"
        self._lay = [t for t in loose if t not in carried]

    def _after_use(self, sailor: Sailor, idea: Try, before: list[Thing]) -> None:
        """Did what we did put something in our hands, or take it out of them?"""
        loose = self._loose()
        changed = idea.result.startswith("changed")
        if idea.command == "pick_up" and idea.thing in FETCHED:
            # The game stops offering it once we have it.
            if not self._label(sailor, "pick_up"):
                sailor.held, sailor.took, sailor.fetched = idea.thing, self.clock(), idea.key
                sailor.sure = True
                for mate in self.sailors:
                    if mate is not sailor and mate.held == idea.thing:
                        mate.held = "empty"
        elif idea.command == "pick_up":
            gone = [
                t for t in before
                if self._beside(sailor, t[1:])
                and all(new.kind != t.kind or math.dist(t[1:], new[1:]) > 0.012 for new in loose)
            ]  # fmt: skip
            took = gone[0].kind if gone else "cannon" if changed and idea.thing == "cannon" else ""
            if took:
                sailor.held, sailor.took, sailor.fetched = took, self.clock(), idea.key
        elif sailor.held != "empty" and changed:
            sailor.held = "empty"
        elif changed and idea.thing == "shells":
            sailor.held, sailor.took, sailor.fetched = "ammo", self.clock(), idea.key
        if sailor.held == "empty":
            self._lay = loose

    def on_deck(self) -> bool:
        """On the ship. Holds until the view moves away, whatever may hide the deck."""
        now = self.feed.grab().rgb
        shift = ship_shift(now, WIDE if self._aboard else SLACK)
        if shift is not None:
            self._labelled = True  # this is the real game, which says what can be done
            docked = fools_eyes.docked(now, shift)
            if self._docked and not docked and self._aboard:
                self._docked = False
                self._goal_before = None
                self.moved_on("we set sail")
            self._deck, self._docked, self._shift = now, docked, shift
            self._sailing = self._sailing or not docked
            if docked and self.clock() > self._dock_noted + 10:
                self._dock_noted = self.clock()
                self._note_dock(now, shift)
            return True
        shift = None if self._deck is None else scrolled(self._deck, now)
        if shift is None or math.hypot(*shift) >= 12:
            self._deck = None
        return self._deck is not None

    def wanted(self) -> Thing | None:
        """The thing the game's marker hangs over: the nearest one below it."""
        things = self.seen()
        signs = ("marker", "arrow", "paddles")
        marker = next((t for t in things if t.kind in signs[:2]), None)
        below = [
            t for t in things
            if marker and t.kind not in signs and abs(t.x - marker.x) < 0.06
            and 0 < t.y - marker.y < 0.25
        ]  # fmt: skip
        return min(below, key=lambda t: math.dist((t.x, t.y), marker[1:]), default=None)

    def choose(self, sailor: Sailor) -> Try:
        wanted = self.wanted()
        holes = any(t.kind == "hole" for t in self.seen())
        carried = any(s.held == "plank" for s in self.sailors)
        armed = any(t.kind == "cannon" for t in self.seen())
        # What the thing in our hands is for. A stand says "Place" only to someone with a cannon,
        # so with none in place, trying one tells who has it.
        fits = {("generator", "plate"): 6, ("empty", "generator"): 4, ("ammo", "cannon"): 6}
        fits |= (
            {("empty", "shells"): 3} if armed else {("empty", "stand"): 5, ("cannon", "stand"): 6}
        )

        def score(idea: Try) -> float:
            again = sum(
                old.key == idea.key and math.dist(old.at, idea.at) < 0.04 for old in sailor.recent
            )
            goal = idea.thing == "goal" or (
                wanted and idea.thing == wanted.kind and math.dist(idea.at, wanted[1:]) < 0.01
            )
            walls = sum(
                old.result == NO_WAY and math.dist(old.at, idea.at) < 0.06 for old in sailor.recent
            )
            # What the marker points at may need something brought to it.
            fetch = idea.command in ("pick_up", "use")
            bring = sailor.held == "empty" and fetch and idea.thing in CARRIED
            if self._labelled and holes and fetch:  # a leak matters most
                if idea.thing == "hole" and sailor.held == "plank":
                    return self.lessons.guess(idea.key) * 0.7**again * 0.5**walls * 6
                if idea.thing == "plank" and sailor.held == "empty" and not carried:
                    return self.lessons.guess(idea.key) * 0.7**again * 0.5**walls * 4
            if self._labelled and fetch:  # what doesn't stand on a pedestal gets lost
                if better := fits.get((sailor.held, idea.thing)):
                    return self.lessons.guess(idea.key) * 0.6**again * 0.5**walls * better
            push = (3.0 if sailor.held != "empty" else 1.5) if goal else 2.0 if bring else 1.0
            return self.lessons.guess(idea.key) * 0.5**again * 0.3**walls * push

        return max(self.ideas(sailor), key=score)

    def turn(self, sailor: Sailor) -> None:
        where = screen(self.feed.grab().rgb)
        if where != self._where:
            self.log(f"on screen: {where}")
            self._where = where
        if where == "unknown":  # often a fade between two scenes, so keep what we know
            self.sleep(0.3)
            return
        if where not in ("game", "talk"):
            for each in self.sailors:
                each.tracker, each.held = None, "empty"
            self._marker = self._maybe = None
            self._talked = True
            if where == "summary" and self._sailing:
                self._sailing = False
                self.log(f"SHIP LOST, {self.clock() - self._game_began:.0f} s into the game")
                self.lost += 1
                self.tries.clear()
            if where in ("join", "summary"):
                fools_eyes.forget_light()
                self.new_game()
            self.way_in.step(where)
            return
        if where == "talk":
            if not self._talked:
                self._talked = True
                self.sleep(2.5)  # let the first line be written out
                if self._heard_before(self.feed.grab().rgb):
                    self.log("a conversation we've had before")
                    if self.tries and self.clock() - self.tries[-1].t < 10:
                        self.lessons.learn(self.tries[-1].key, bad=2)  # chatting leads nowhere
                else:
                    self.moved_on("a new conversation started")
            before = self.feed.grab().rgb
            if self._stalled < 3 and speech(before):
                self.press(sailor, "interact")
                self.log("a conversation: moving it on")
            else:
                self._wake(max(0, self._stalled - 3 * speech(before)))
            self.sleep(1.0)
            after = self.feed.grab().rgb
            still = (np.abs(after.astype(np.int16) - before).max(-1) > 40).mean() < 0.002
            self._stalled = self._stalled + 1 if still else 0
            return
        self._stalled = 0
        self._talked = False
        ashore = not self.on_deck()
        at_sea = self._aboard and self._sailing and not self._docked
        if ashore and at_sea and not self.views.locate(self.feed.grab().rgb):
            ashore = False  # out at sea the ship isn't always at its usual place
        self.spotter.kinds = ASHORE if ashore else ON_DECK
        if not ashore and not self._aboard:
            self.boarded()
            for each in self.sailors:
                each.tracker = None
        if ashore and self._aboard:
            self.stepped_off()
        self._aboard = not ashore
        if ashore and sailor is not self.sailors[0]:
            return  # the view follows one who walks; two would pull it apart
        if not ashore:
            for _ in range(2):
                self._know(self.feed.grab().rgb)
                self.sleep(0.06)
            if sailor.glimpse and sailor.tracker and sailor.stuck >= 2:
                near = math.dist(sailor.glimpse, (sailor.tracker.x, sailor.tracker.y))
                sailor.stuck = 1 if near < 0.01 else sailor.stuck  # we do know where we are
        if ashore and shop(self.feed.grab().rgb):
            self.leave_shop()
            return
        if sailor.tracker is None or sailor.stuck >= 2:
            if not self.find(sailor):
                self.sleep(0.3)
                return
        if ashore:
            self.explore(sailor)
            return
        if self._labelled and sailor.held == "cannon":  # it's lost if it isn't on a stand
            crab_at = self._enemy(self.feed.grab().rgb)
            self.place_cannon(sailor, crab_at or sailor.at)
            return
        target = self._target() if self._labelled and not self._gunner else None
        # One reloads for the other. When it fails, look after the ship for a while.
        if self._labelled and not target and self.clock() > self._reload_after:
            hand = next((s for s in reversed(self.crew) if s.tracker), None)
            if hand and (empty := self._empty_gun()):
                if not self.reload(hand, *empty):
                    self._reload_after = self.clock() + 6
                return
        strange = target and fools_eyes.plain(self.feed.grab().rgb)[1]
        if self._labelled and not strange and (ring := self._ring()):
            self.parry(ring)
            return
        shooter = self._shooter(target[0]) if target else None
        if shooter and self._enemy(self.feed.grab().rgb):
            self.shoot(shooter, *target)  # there the other one can see to the rest alone
            self._broke_off = False
            return
        if self._go_on():
            return
        if fools_eyes.frogs(self.feed.grab().rgb, self._shift) and any(
            s.tracker for s in self.crew
        ):
            if self.clock() > self._swat_after:
                self.swat()
                self._swat_after = self.clock() + 1.5  # there may be holes to mend as well
                return
        if self._crab(self.feed.grab().rgb):
            for each in self.sailors:
                if each.tracker is None and not self.stop():
                    self.find(each)
            self.fight()
            return
        if self._labelled and (catch := self._catch()):
            self.harpoon(self.sailors[0], catch)
            return
        gunner = self.sailors[0]
        leak = any(t.kind == "hole" for t in self._quick(self.feed.grab().rgb))
        if target and gunner.tracker and (sailor is gunner or not leak):
            self.shoot(gunner, *target)
            self._broke_off = False
            return
        if self._labelled:
            self._see_hands(sailor)
        else:
            self._look_at_hands(sailor)
        idea = self.choose(sailor)
        idea.t = self.clock()
        reached = True
        if idea.command != "drop":
            close = self.CLOSE * (3 if idea.command == "attack" else 1)
            reached = self.walk(sailor, idea.at, close)
        if self.stop() or self._broke_off:  # the crab is here, which matters more
            self._broke_off = False
            return
        if reached and idea.command == "use" and not self._read_label(sailor, idea):
            idea.result = "nothing to do there"
            self.lessons.learn(idea.key, bad=1)
        elif reached:
            here = idea.at if idea.command == "attack" else sailor.at
            # A thing that can be taken or mended is judged on its own few pixels.
            exact = idea.command != "attack" and idea.thing in EXACT and sailor.held == "empty"
            exact = exact or (idea.command == "interact" and idea.thing == "hole")
            where, r = (idea.at, 11) if exact else (here, None)
            lay = self._loose() if self._labelled else []
            quiet, before = self.window(where, r=r), self.window(where, r=r)
            hands = self.window(sailor.at) if exact and sailor.held != "empty" else None
            aim, calm = None, True
            if idea.command == "attack":
                dx, dy = idea.at[0] - sailor.at[0], idea.at[1] - sailor.at[1]
                size = math.hypot(dx, dy) or 1.0
                aim = (dx / size, dy / size)
            if idea.long:
                act = Action(buttons=frozenset({BUTTONS[idea.command]}))
                calm = self._wait(sailor, 1.5, act)
            else:
                self.press(sailor, idea.command, aim, idea.at if aim else None)
            if not calm or not self._wait(sailor, 0.6):
                return  # a ball is coming, so we'll never know whether it worked
            after = self.window(where, r=r)
            # What changes without us, such as water, doesn't count.
            noise, change = settled_change(quiet, before), settled_change(before, after)
            good = change > max(4 * r * r * 0.3 if exact else CHANGED, 2.5 * noise)
            if not good:
                self.lessons.learn(idea.key, bad=1)
            idea.result = f"changed {change} pixels" if good else "nothing happened"
            idea.fetched = sailor.fetched if sailor.held != "empty" else ""
            if good and idea.thing == "hole" and dark(before) > 0.15 and dark(after) < 0.07:
                self.tries.append(idea)
                self.moved_on("the hole is mended", newest=1)
                self.tries.pop()
            if self._labelled:
                self._after_use(sailor, idea, lay)
            elif hands and not good:  # it may have been put down next to the thing instead
                if settled_change(hands, self.window(sailor.at)) > 3 * CHANGED:
                    sailor.held = "empty"
            elif good:
                self._hands(sailor, idea)
        else:
            idea.result = NO_WAY
        sailor.recent.append(idea)
        self.tries.append(idea)
        self.done += 1
        self.changed += idea.result.startswith("changed")
        self.no_way += idea.result == NO_WAY
        self.log(f"{sailor.name}: {idea.key} at {idea.at[0]:.2f}, {idea.at[1]:.2f}: {idea.result}")
        self._note(sailor, idea)

    def _wake(self, n: int) -> None:
        """The game stands still until someone does what it has just taught, such as a roll. So
        go through the buttons, for one sailor, the other and both together. Failing that, open
        and close the pause menu, which gives a stuck game a push."""
        ways = [(b, m) for m in ((0.0, 0.0), (-1.0, 0.0), (0.0, -1.0), (1.0, 0.0))
                for b in ("roll", "fire", "drop", "interact")]  # fmt: skip
        ways = [w for w in ways if w[0] == "roll" or w[1] == (0.0, 0.0)] + [("start", (0.0, 0.0))]
        button, move = ways[n // 3 % len(ways)]
        self.way_in.hopeless = n >= 3 * len(ways) - 3  # after everything else has been tried
        crews = [self.sailors[:1], self.sailors[-1:], self.sailors]
        crew = self.sailors[-1:] if button == "start" else crews[n % 3]
        if button == "start" and n % 3 == 2:
            return  # an even number of presses, so that the menu is closed again
        self.log(f"the game waits: {' and '.join(s.name for s in crew)}: {button}, going {move}")
        for buttons, long in ((frozenset(), 0.2), (frozenset({button}), 0.4)):
            end = self.clock() + long
            while self.clock() < end and not self.stop():
                for sailor in crew:
                    sailor.output.apply(Action(move, buttons, point=(0.4, 0.5)))
                self.sleep(0.04)
        for sailor in crew:
            sailor.output.release_all()

    def _heard_before(self, rgb: np.ndarray) -> bool:
        """The same first line again isn't progress, or it would talk to one person forever."""
        lines = rgb[284:334, 170:480:].astype(int).max(-1) < 150
        for old in self._heard:
            if (lines & old).sum() > 0.75 * max((lines | old).sum(), 1):
                return True
        self._heard.append(lines)
        return False

    def _hands(self, sailor: Sailor, idea: Try) -> None:
        """What we hold after a try that changed something."""
        if sailor.held != "empty":
            sailor.held = "empty"  # used, or put down
            return
        near = [
            t for t in self.seen() if t.kind in CARRIED and math.dist((t.x, t.y), idea.at) < 0.09
        ]  # fmt: skip
        if idea.command == "pick_up":  # whatever we took it for, what lay there is in our hands
            sailor.held = near[0].kind if near else "something"
        elif idea.command == "interact" and idea.thing in CARRIED:
            sailor.held = idea.thing
        sailor.took = self.clock()

    def _upper(self, at: tuple[float, float]) -> bool:
        """On the upper side of the ship, wherever that is in the picture."""
        return at[1] < 0.49 + self._shift[1] / 360

    def _enemy(self, rgb: np.ndarray, gun=None, near=None) -> tuple[float, float] | None:
        """Something big to shoot at, on this cannon's side if there is any."""
        if self._docked:
            return None
        if at := fools_eyes.crab_anywhere(rgb):
            return at
        seen = fools_eyes.spiders(rgb)
        seen += fools_eyes.red_frogs(rgb, self._shift) + fools_eyes.flies(rgb, self._shift)
        if near:  # keep to one, as turning the cannon back and forth hits nothing
            seen.sort(key=lambda at: math.dist(at, near))
        if gun:
            seen.sort(key=lambda at: self._upper(at) != self._upper(gun))
        return seen[0] if seen else None

    def swat(self, seconds: float = 4.0) -> None:
        """Whoever is free hits the small beasts on deck, each the nearest one."""
        crew = [s for s in self.crew if s.tracker]
        for sailor in crew:
            if sailor.held != "empty":
                self.press(sailor, "drop")
                sailor.held = "empty"
        down, pause = SWINGS["quick"]
        start = seen = self.clock()
        first = most = len(fools_eyes.frogs(self.feed.grab().rgb, self._shift))
        left = first
        while self.clock() < start + seconds and not self.stop():
            rgb, now = self.feed.grab().rgb, self.clock()
            if not self._playing(rgb) or self._ring(rgb):
                break
            small = fools_eyes.frogs(rgb, self._shift)
            if small:
                seen, left = now, len(small)
                most = max(most, left)
            elif now > seen + 0.5:
                left = 0
                break
            for sailor in crew:
                sailor.tracker.update(rgb)
            self._know(rgb)
            swinging = (now - start) % (down + pause) < down
            for sailor in crew:
                x, y = sailor.at
                far = [(math.hypot((a - x) * 16 / 9, b - y), a, b) for a, b in small]
                if not far:
                    sailor.output.apply(IDLE)
                    continue
                size, a, b = min(far)
                way = ((a - x) * 16 / 9 / (size or 1), (b - y) / (size or 1))
                hit = size < 0.13 and swinging
                sailor.output.apply(
                    Action(
                        way if size > 0.05 else (0.0, 0.0),
                        frozenset({"fire"}) if hit else frozenset(),
                        aim=way if hit else None,
                        point=(a, b),
                    )
                )
            self.sleep(0.04)
        for sailor in crew:
            sailor.output.release_all()
            self.hold(sailor, Action(point=(0.5, 0.03)), 0.05)
            sailor.stuck = 1
        self.log(
            f"FROGS: {first} at first, {most} at most, {left} after {self.clock() - start:.1f} s"
        )

    def fight(self, seconds: float = 12.0) -> None:
        """Both go to the crab and swing until it's gone. Which way to swing is learned."""
        self._relieve()
        for sailor in self.sailors:
            if sailor.held != "empty":  # full hands can't swing
                self.press(sailor, "drop")
                sailor.held = "empty"
        way = max(SWINGS, key=lambda w: self.lessons.guess(f"fight: {w}"))
        down, pause = SWINGS[way]
        before, start = health(self.feed.grab().rgb), self.clock()
        seen, gone, swings, last = start, False, 0, None
        while self.clock() < start + seconds and not self.stop():
            rgb, now = self.feed.grab().rgb, self.clock()
            if screen(rgb) != "game":
                gone = screen(rgb) == "talk"
                break
            if self._labelled and self._ring(rgb):
                for sailor in self.sailors:
                    sailor.output.release_all()
                return  # something is coming, which matters more
            at = self._crab(rgb, fighting=True)
            last = at or last
            if at is None:
                if now - seen > 0.7:
                    gone = self.on_deck()  # rather than us having left it
                    break
                for sailor in self.sailors:
                    sailor.output.apply(IDLE)
                self.sleep(0.04)
                continue
            seen = now
            swinging = (now - start) % (down + pause) < down
            swings += swinging
            for sailor in self.sailors:
                if sailor.tracker:
                    sailor.tracker.update(rgb)
            self._know(rgb)
            for sailor in self.sailors:
                sailor.output.apply(self._toward(sailor, rgb, at, swinging))
            self.sleep(0.04)
        for sailor in self.sailors:
            sailor.output.release_all()
            self.hold(sailor, Action(point=(0.5, 0.03)), 0.05)
            sailor.stuck = 1  # we may have lost count of where we are in the scuffle
        hurt = max(0, before - health(self.feed.grab().rgb))
        if not gone and hurt < 8:
            if last is None or not self.on_deck():
                return
            self.log("   that wasn't a crab, so I'll leave it alone")
            self._scenery.append(last)
            return
        lost = hurt if gone else before
        good = gone and lost < 8
        self.lessons.learn(f"fight: {way}", good=2 * int(good), bad=int(not good))
        took = self.clock() - start
        self.log(
            f"FIGHT ({way}): {'drove it off' if gone else 'it stayed'} in {took:.1f} s, "
            f"{'no harm done' if lost < 8 else 'the ship was hurt'}"
        )

    def _ring(self, rgb: np.ndarray | None = None) -> tuple[float, float] | None:
        """Where something is about to land on our deck."""
        if self._docked:
            return None
        if ring := fools_eyes.landing(self.feed.grab().rgb if rgb is None else rgb, self._shift):
            self._ring_until, self._ring_at = self.clock() + 0.6, ring
        return ring

    def _ring_since(self, ring: tuple[float, float]) -> float | None:
        """When this ring first showed, from the pictures we've kept. None if we can't tell."""
        frames = self.feed.clip(40, 0.1)[::-1]  # the newest first
        since = frames[0].t
        for frame in frames:
            if since - frame.t > 0.7:  # someone may stand on it for a moment
                return since
            at = fools_eyes.landing(frame.rgb, self._shift)
            if at and math.dist(at, ring) < 0.05:
                since = frame.t
        return None  # it was there all along

    def _alarm(self, sailor: Sailor) -> bool:
        """Is a ball on its way? That can't wait until we've finished what we're doing."""
        if not (self._labelled and self._aboard) or self._reloading or sailor.held == "cannon":
            return False
        return self._ring() is not None

    def _wait(self, sailor: Sailor, seconds: float, action: Action | None = None) -> bool:
        """Wait, perhaps with a button down. False if something more urgent came up."""
        end, calm = self.clock() + seconds, True
        while calm and self.clock() < end and not self.stop():
            if action:
                sailor.output.apply(action)
            self.sleep(0.06)
            calm = not self._alarm(sailor)
        if action:
            sailor.output.release_all()
        return calm

    def parry(self, ring: tuple[float, float]) -> None:
        """Hold a swing beside the ring until the glowing ball has landed, then let go to send it
        back at the crab. Only a ball that's seen flying off counts."""
        crew = self.crew
        for sailor in crew:
            if sailor.held != "empty":
                self.press(sailor, "drop")
                sailor.held = "empty"
        way = max(RELEASE, key=lambda w: self.lessons.guess(f"swing {w} it lands"))
        began = shown = game = self.clock()
        crab_at, landed, gone = (ring[0], 0.1), None, None
        far_off, crab_seen = math.inf, None
        since = self._ring_since(ring)
        due = since + LANDS if since else None  # when it should land
        spare = due - began if due else None
        timely = False  # did we let go of a full swing before it landed?
        held: dict[str, float] = {}  # since when each has been holding the swing
        rest: dict[str, float] = {}  # until when each lets the button be
        swings, tapped, back = 0, False, False
        while not self.stop() and self.clock() < began + 9:
            rgb, now = self.feed.grab().rgb, self.clock()
            if screen(rgb) == "game":
                game = now
            elif now - game > 1.5:  # not just a flash or the black bars of a close-up
                break
            if swings and crab_seen is not None and fools_eyes.struck(rgb, crab_seen):
                back = True
                break
            if at := fools_eyes.crab_anywhere(rgb):
                crab_at, crab_seen = at, rgb
            new = self._ring(rgb)
            if new and landed is None:
                ring, shown = new, now
            if landed is None and (off := fools_eyes.coming(rgb, ring)):
                if since is None and 60 < off < far_off < 140:  # two looks in a row, coming nearer
                    due = now + off / SPEED
                far_off = off
            if fools_eyes.ball(rgb, ring, new=landed is None) and not new:
                landed, gone = landed or now, None
                due = min(due or now, now)
            elif landed:
                gone = gone or now
                if now - gone > 0.9:
                    break
            elif due is not None and now > due + 1.2:
                break  # we got it in the air
            elif now - shown > 4:  # we may be hiding it from ourselves
                break
            for sailor in crew:
                if sailor.tracker:
                    sailor.tracker.update(rgb)
            self._know(rgb)
            late = landed is not None and now - landed > FUSE - 0.7
            for sailor in crew:
                me, let_go = sailor.name, False
                if me in held:
                    ready = now - held[me] >= CHARGE
                    let_go = due is not None and (ready and now >= due + RELEASE[way] or late)
                    if let_go:
                        tapped = tapped or not ready
                        swings += ready
                        timely = timely or (ready and landed is None)
                        del held[me]
                        rest[me] = now + 0.25
                act, near = self._bat(sailor, ring, crab_at, me in held)
                if near and me not in held and now > rest.get(me, 0) and gone is None:
                    held[me] = now
                sailor.output.apply(act)
            self.sleep(0.03)
        for sailor in crew:
            sailor.output.release_all()
            self.hold(sailor, Action(point=(0.5, 0.03)), 0.05)
            sailor.stuck = 1
        self._ring_until = -math.inf
        if landed is None and not swings:
            self.log("BALL: it never landed")
            return
        lay = (gone or self.clock()) - landed if landed else 0.0
        if timely:  # a late swing says nothing about the best moment
            self.lessons.learn(f"swing {way} it lands", good=4 * int(back), bad=int(not back))
        what = "HIT THE CRAB" if back else "put out" if lay < FUSE - 0.3 else "it blew up"
        quick = ", a quick one" if tapped else ""
        quick += ", in time" if timely else ", too late"
        quick += f", {spare:.1f} s to spare" if spare is not None else ", no idea when"
        self.log(
            f"BALL (let go {way} it lands): {swings} held swings{quick}, after {lay:.1f} s: {what}"
        )

    def _bat(self, sailor: Sailor, ring, crab_at, holding: bool) -> tuple[Action, bool]:
        """One tick: stand so that the ball is between us and the crab, facing it. Also says
        whether we're close enough to hit it."""
        if sailor.tracker is None:
            return IDLE, False
        ax, ay = (crab_at[0] - ring[0]) * 16 / 9, crab_at[1] - ring[1]
        size = math.hypot(ax, ay) or 1.0
        ax, ay = ax / size, ay / size
        side = 0.02 if sailor is self.sailors[0] else -0.02  # not on each other's feet
        x = ring[0] + (-ax * 0.055 - ay * side) * 9 / 16
        y = min(max(ring[1] - ay * 0.055 + ax * side, 0.37), 0.575)  # on the deck
        dx, dy = (x - sailor.at[0]) * 16 / 9, y - sailor.at[1]
        far = math.hypot(dx, dy)
        move = (0.0, 0.0) if far < 0.02 else (dx / far, dy / far)
        near = math.hypot((ring[0] - sailor.at[0]) * 16 / 9, ring[1] - sailor.at[1]) < 0.1
        if not near and not holding:
            return Action(move), False
        fire = frozenset({"fire"}) if holding else frozenset()
        return Action(move if far > 0.04 else (0.0, 0.0), fire, aim=(ax, ay), point=crab_at), near

    def _crab(self, rgb: np.ndarray, fighting: bool = False) -> tuple[float, float] | None:
        at = None if self._docked else crab(rgb)  # they come at sea; the pier is red as well
        if at and not fighting and at[1] < 0.235:
            return None  # behind the ship, throwing things. It rears up this high only in a fight
        if at and self.clock() < self._armed_until and not 0.31 < at[1] < 0.66:
            return None  # beside the ship, where a swing won't reach but a cannon will
        if at and any(math.dist(at, old) < 0.04 for old in self._scenery):
            return None
        return at

    def _toward(self, sailor: Sailor, rgb: np.ndarray, at, swinging: bool) -> Action:
        """One tick of a fight: get beside the crab, press against the railing and swing."""
        if sailor.tracker is None:
            return IDLE
        x, y = sailor.at
        side = -1.0 if at[1] < 0.47 else 1.0  # it hangs on the upper or the lower railing
        dx = (at[0] - x) * 16 / 9
        near = abs(dx) < 0.09
        move = (0.0 if abs(dx) < 0.04 else math.copysign(1.0, dx), side if near else 0.0)
        aim = ((at[0] - x) * 16 / 9, at[1] - y)
        size = math.hypot(*aim) or 1.0
        aim = (aim[0] / size, aim[1] / size)
        buttons = frozenset({"fire"}) if near and swinging else frozenset()
        # On a controller the walking stick also aims, so aim only while the blow falls.
        return Action(move, buttons, aim=aim if buttons else None, point=at)

    def _label(self, sailor: Sailor, command: str) -> bool:
        """Does the game offer this here?"""
        for _ in range(6):  # it fades in
            near = (sailor.at[0], sailor.at[1] - 0.06)
            if any(f.command == command for f in labels(self.feed.grab().rgb, near)):
                return True
            self.sleep(0.1)
        return False

    def _target(self) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """A loaded cannon, and the enemy to use it on."""
        if self._docked:
            return None
        rgb = self.feed.grab().rgb
        self._quick(rgb)  # which notes whether there's a cannon
        guns = fools_eyes.stands(rgb, self._shift)["cannon"]
        guns = [g for g in guns if fools_eyes.loaded(rgb, g, self._shift)]
        now, at = self.clock(), self._enemy(rgb, guns[0] if len(guns) == 1 else None)
        if at:
            self._foe, self._foe_seen = at, now
        elif now < self._foe_seen + 8:
            at = self._foe  # it dives all the time, and comes up again
        if at and 0.31 < at[1] - self._shift[1] / 360 < 0.66 and 0.23 < at[0] < 0.83:
            return None  # it's on the ship
        if not at or not guns:
            return None
        # One that points the right way, if there is one.
        return min(guns, key=lambda g: self._upper(g) != self._upper(at)), at

    def _gun_at(self, spot: tuple[float, float]) -> bool:
        """Is there a cannon on this stand? Asks a few pictures, as things pass in front of it."""
        votes = 0
        for _ in range(5):
            guns = fools_eyes.stands(self.feed.grab().rgb, self._shift)["cannon"]
            votes += any(math.dist(gun, spot) < 0.03 for gun in guns)
            self.sleep(0.06)
        return votes >= 3

    def _do_there(self, sailor: Sailor, spot, command: str, done) -> bool:
        """Press a button at a stand until it has worked. What the game offers may be for a thing
        beside it, so look at the result, and come closer if it didn't work."""
        for close in (self.CLOSE, self.CLOSE * 0.6, self.CLOSE * 0.4):
            if not self.walk(sailor, spot, close) and self._broke_off:
                return False
            if sailor.tracker is None or self.stop():
                return False
            if self._label(sailor, command):
                self.press(sailor, command)
                self.sleep(0.35)
                if command == "pick_up":  # what we carry would still cover the stand
                    self.hold(sailor, Action((0.0, 1.0 if self._upper(spot) else -1.0)), 0.2)
                    sailor.output.release_all()
                    self._know(self.feed.grab().rgb)
                if done():
                    return True
                if command == "pick_up":  # then it was something else
                    self.press(sailor, "drop")
        return False

    def place_cannon(self, sailor: Sailor, near: tuple[float, float]):
        """Put down the cannon we carry, on the enemy's side of the ship. Returns where."""
        free = fools_eyes.stands(self.feed.grab().rgb, self._shift)["stand"]
        side = [s for s in free if self._upper(s) == self._upper(near)]
        for spot in sorted(side, key=lambda s: abs(s[0] - near[0])) or free:
            if self._do_there(sailor, spot, "interact", lambda spot=spot: self._gun_at(spot)):
                sailor.held = "empty"
                self.log(f"CANNON: {sailor.name} put it at {spot[0]:.2f}, {spot[1]:.2f}")
                return spot
        self.log(f"CANNON: {sailor.name} found no place for it")
        sailor.held = "empty"  # perhaps we don't carry it after all
        return None

    def _go_on(self) -> bool:
        """With nothing left to do here, load the cannons and take the wheel."""
        rgb, now = self.feed.grab().rgb, self.clock()
        if not self._labelled or self._docked or not fools_eyes.wheel_waits(rgb, self._shift):
            self._waits, self._misses = None, 0
            return False
        self._waits = self._waits or now
        hand = next((s for s in reversed(self.crew) if s.tracker), None)
        if self._gunner or not hand or now < self._waits + 1 or now < self._wheel_after:
            return False
        seen = {kind: [t[1:] for t in self._quick(rgb) if t.kind == kind] for kind in SEEN_BY_CODE}
        empty = [g for g in seen["cannon"] if not fools_eyes.loaded(rgb, g, self._shift)]
        if empty and seen["shells"] and now < self._waits + 40 and self._misses < 3:
            loaded = self.reload(hand, empty[0], seen["shells"][0])
            self._misses = 0 if loaded else self._misses + 1
            return True
        if hand.held != "empty":
            self.press(hand, "drop")
            hand.held = "empty"
        wheel = [(a + b) for a, b in zip(fools_eyes.WHEEL, self._shift, strict=True)]
        spot = (wheel[0] / 640, wheel[1] / 360)
        gone = self._do_there(
            hand, spot, "interact", lambda: screen(self.feed.grab().rgb) not in ("game", "unknown")
        )
        self._wheel_after = self.clock() + 3
        self.log(f"WHEEL: {hand.name} {'opened the map' if gone else 'tried it'}")
        return True

    def _empty_gun(self) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """A cannon without shots and the generator to fill it from, if there's a fight on."""
        if self._docked or self.clock() > self._foe_seen + 20:
            return None
        rgb = self.feed.grab().rgb
        seen = {kind: [t[1:] for t in self._quick(rgb) if t.kind == kind] for kind in SEEN_BY_CODE}
        if self._gunner and (dry := self._dry) and seen["shells"]:
            return dry[0], seen["shells"][0]  # someone stands there waiting for it
        if not seen["cannon"] or not seen["shells"]:
            return None
        empty = [g for g in seen["cannon"] if not fools_eyes.loaded(rgb, g, self._shift)]
        some = len(empty) < len(seen["cannon"])
        if not empty or (some and fools_eyes.frogs(rgb, self._shift)):
            return None  # with one ready to fire, what's on deck comes first
        if self._foe:
            empty.sort(key=lambda g: self._upper(g) != self._upper(self._foe))
        return empty[0], seen["shells"][0]

    def reload(self, sailor: Sailor, gun, shells) -> bool:
        """Fetch shells and load the cannon in one go. A pause between the two loses them."""
        start, self._reloading = self.clock(), True
        try:
            if sailor.held != "empty":
                self.press(sailor, "drop")
                sailor.held = "empty"

            def taken() -> bool:  # with full hands there's nothing more to take
                return not self._label(sailor, "pick_up")

            def filled() -> bool:
                looks = []
                for _ in range(5):
                    looks.append(fools_eyes.loaded(self.feed.grab().rgb, gun, self._shift))
                    self.sleep(0.06)
                return sum(looks) >= 3

            took = self._do_there(sailor, shells, "interact", taken)
            done = took and self._do_there(sailor, gun, "interact", filled)
            if not done:  # or our hands stay full, and we can't take any more
                self.press(sailor, "drop")
            elif self._gunner and self._gunner is not sailor:
                # The game offers a cannon to whoever stands closest, so make room for the gunner.
                away = (0.9, 1.0 if self._upper(gun) else -1.0)
                self.hold(sailor, Action((away[0] * 0.7, away[1] * 0.7)), 0.45)
                sailor.output.release_all()
        finally:
            self._reloading = False
        if self._labelled:
            self.lessons.learn("reload the cannon", good=int(done), bad=int(not done))
        what = "loaded it" if done else "couldn't load it" if took else "got no shells"
        self.log(f"CANNON: {sailor.name} {what}, {self.clock() - start:.1f} s")
        sailor.held = "empty"
        return done

    def _man(self, sailor: Sailor, gun, at) -> tuple[float, float] | None:
        """Take a cannon, to use it on what's over there. If it points the wrong way, carry it
        across first. Returns where it stands, or None if that didn't work."""
        self.press(sailor, "drop")  # whatever we believe, as nothing works with full hands
        sailor.held = "empty"
        if self._upper(gun) != self._upper(at):
            if not self._do_there(sailor, gun, "pick_up", lambda: not self._gun_at(gun)):
                self.log(f"CANNON: {sailor.name} couldn't lift it")
                return None
            sailor.held, sailor.took = "cannon", self.clock()
            self.log(f"CANNON: {sailor.name} carries it to the other side")
            # Whoever put it there now hides it from view, so go by where it was put.
            gun = self.place_cannon(sailor, at)
            if gun is None or self._upper(gun) != self._upper(at):
                return None

        def manned() -> bool:  # then the game no longer offers to use it
            return not self._label(sailor, "interact")

        if not self._do_there(sailor, gun, "interact", manned):
            self.log(f"CANNON: {sailor.name} couldn't take it")
            return None
        return gun

    def _catch(self) -> tuple[float, float] | None:
        """Something to harpoon. The model sees such things everywhere, so go by two looks that
        agree, at a place that glitters."""
        if self._docked or self._gunner or self.spotter.frame is None:
            return None
        if self.spotter.looks != self._caught_look:
            self._caught_look = self.spotter.looks
            things = self.spotter.things
            prey = [t[1:] for t in things if t.kind == "tendril"]
            seen = self.spotter.frame.rgb
            prey = [at for at in prey if fools_eyes.glitter(seen, at) > 30]
            # What's on the deck has been caught already.
            prey = [at for at in prey if not (0.24 < at[0] < 0.8 and 0.33 < at[1] < 0.66)]
            self._caught = [*self._caught[-1:], prey[0] if prey else None]
        if len(self._caught) < 2 or None in self._caught or self.clock() < self._harpoon_after:
            return None
        before, prey = self._caught
        return prey if math.dist(before, prey) < 0.04 else None

    def harpoon(self, sailor: Sailor, prey) -> None:
        """Try to harpoon something in the water. How is learned."""
        way = max(HARPOON, key=lambda w: self.lessons.guess(f"harpoon: {w}"))
        fetch, both = HARPOON[way]
        box = [(at + off) for at, off in zip(fools_eyes.HARPOONS, self._shift, strict=True)]
        box = (box[0] / 640, box[1] / 360)
        self._harpoon_after = self.clock() + 3
        guns = fools_eyes.stands(self.feed.grab().rgb, self._shift)["cannon"]
        if not guns:
            return
        gun = min(guns, key=lambda g: self._upper(g) != self._upper(prey))
        if sailor.held != "empty":
            self.press(sailor, "drop")
            sailor.held = "empty"
        if fetch:
            offered = "interact" if self._offer_at(sailor, box, "interact") else "pick_up"
            if not self._do_there(sailor, box, offered, lambda: not self._label(sailor, offered)):
                self.log(f"HARPOON ({way}): {sailor.name} got none, offered {offered}")
                return
            self.log(f"HARPOON ({way}): {sailor.name} took one, by {offered}")
            if not self._do_there(sailor, gun, "interact", lambda: True):
                self.log(f"HARPOON ({way}): {sailor.name} couldn't load it")
                return
        if not (gun := self._man(sailor, gun, prey)):
            return
        self._gunner, caught = sailor, False
        try:
            dx, dy = (prey[0] - gun[0]) * 16 / 9, prey[1] - gun[1]
            size = math.hypot(dx, dy) or 1.0
            aim = (dx / size, dy / size)
            for _ in range(3):
                start = self.clock()
                while (now := self.clock()) < start + 2.8 and not self.stop():
                    rgb = self.feed.grab().rgb
                    if self._crab(rgb) or self._ring(rgb):
                        return
                    # Aim first. The game shows one button held and the other pressed with it.
                    down = {"roll"} if start + 0.6 < now < start + 2.6 else set()
                    if both and start + 1.2 < now < start + 1.5:
                        down.add("fire")
                    act = Action(buttons=frozenset(down), aim=aim, point=prey)
                    sailor.output.apply(act)
                    self.sleep(0.04)
                # Our own crosshair glitters as well, so look when it's out of the way.
                self.hold(sailor, Action(point=(0.5, 0.03)), 0.3)
                looks = []
                for _ in range(8):
                    rgb = self.feed.grab().rgb
                    if screen(rgb) == "game":
                        looks.append(fools_eyes.glitter(rgb, prey))
                    self.sleep(0.06)
                caught = len(looks) >= 5 and max(looks) < 15
                if caught or self.stop():
                    break
        finally:
            sailor.output.release_all()
            self.press(sailor, "drop")
            self.hold(sailor, Action(point=(0.5, 0.03)), 0.05)
            sailor.stuck, self._gunner = 1, None
        self.lessons.learn(f"harpoon: {way}", good=4 * int(caught), bad=int(not caught))
        self.log(f"HARPOON ({way}): {'GOT IT' if caught else 'it is still there'}")
        if caught:
            self._caught = []

    def _offer_at(self, sailor: Sailor, spot, command: str) -> bool:
        return self.walk(sailor, spot, self.CLOSE) and self._label(sailor, command)

    def _shooter(self, gun) -> Sailor | None:
        """Who uses this cannon: the closest one, as the game offers it to them. That's mostly
        the one who loaded it. After a failed try it's the other one's turn."""
        ready = [s for s in self.crew if s.tracker]
        if not ready:
            return None
        now = self.clock()
        fresh = [s for s in ready if now > self._refused.get(s.name, -math.inf) + 6]

        def cost(sailor: Sailor) -> float:  # what has worked is worth a few steps
            works = self.lessons.guess(f"fire: {sailor.name}") if self._labelled else 0.5
            return math.dist(sailor.at, gun) - 0.3 * works

        return min(fresh or ready, key=cost)

    def shoot(self, sailor: Sailor, gun, at) -> None:
        """Use a loaded cannon, for as long as that makes sense."""
        spot = gun
        # Flies throw balls all the time, and only shooting ends that. The crab's are rarer, and
        # sending them back is what beats it.
        self._manning = fools_eyes.plain(self.feed.grab().rgb)[1]
        try:
            gun = self._man(sailor, gun, at)
        finally:
            self._manning = False
        if not gun:
            self._refused[sailor.name] = self.clock()
            if sailor.tracker and sailor.held == "empty" and not self.stop():  # make room
                self.hold(sailor, Action((0.6, 0.7 if self._upper(spot) else -0.7)), 0.4)
                sailor.output.release_all()
            return
        self._fired = False
        self._gunner = sailor
        if self.clock is time.monotonic:  # the other one goes on meanwhile
            self._post = threading.Thread(target=self._stay_at_gun, args=(sailor, gun, at))
            self._post.daemon = True
            self._post.start()
        else:
            self._stay_at_gun(sailor, gun, at)

    def _stay_at_gun(self, sailor: Sailor, gun, at) -> None:
        start = self.clock()
        shots = left = fools_eyes.charge(self.feed.grab().rgb, gun, self._shift)
        hits, why = 0, "told to"
        try:
            hits, why = self._gunnery(sailor, gun, at)
            left = fools_eyes.charge(self.feed.grab().rgb, gun, self._shift)
        except FeedStalled:
            why = "the picture stopped"
        finally:
            sailor.output.release_all()
            try:
                self.press(sailor, "drop")  # or we stay at the cannon
                self.hold(sailor, Action(point=(0.5, 0.03)), 0.05)
            except FeedStalled:
                pass
            sailor.stuck = 1
            self._gunner = self._dry = None
        if self._labelled and hits:
            self.lessons.learn("shoot the cannon", good=hits)
        if self._labelled and (self._fired or self.clock() > start + 2.5):
            self.lessons.learn(f"fire: {sailor.name}", good=int(self._fired), bad=1 - self._fired)
            if not self._fired:
                self._refused[sailor.name] = self.clock()
        self.log(
            f"CANNON: {sailor.name} shot for {self.clock() - start:.1f} s, {hits} hits, "
            f"lights {shots} to {left}, left because {why}"
        )

    def _gunnery(self, sailor: Sailor, gun, at) -> tuple[int, str]:
        """Shoot at the crab for as long as that makes sense. The other one brings more shells."""
        start = seen = lit = played = self.clock()
        hits, before, hit_at, away = 0, None, 0.0, None
        alone = self._post is None  # then nobody does anything else meanwhile
        most, fewer = 0, 0  # shells used up are the proof that we do shoot
        while not self.stop() and not self._relieved:
            if alone and self.clock() > start + 8:
                break
            rgb, now = self.feed.grab().rgb, self.clock()
            if screen(rgb) == "game":
                played = now
            elif now > played + 0.8:
                return hits, "the game paused"
            if self._crab(rgb):
                return hits, "the crab came aboard"
            if before is not None and now > hit_at + 0.5 and fools_eyes.struck(rgb, before):
                hits, hit_at = hits + 1, now
            if new := self._enemy(rgb, gun, near=at):
                at, seen, before = new, now, rgb
                self._foe, self._foe_seen = new, now
            if fools_eyes.loaded(rgb, gun, self._shift):
                lit = now
            lights = fools_eyes.charge(rgb, gun, self._shift)
            most = max(most, lights)
            fewer = fewer + 1 if 0 < lights < 0.7 * most else 0
            self._fired = self._fired or fewer >= 3
            if now <= lit + 0.4:
                self._dry = None
            elif self._dry is None:
                self._dry = gun, now  # the other one can't see that, with us in front of it
            if now > lit + 15:
                return hits, "there are no shells"
            away = (away or now) if self._upper(at) != self._upper(gun) else None
            if away and now > away + 1:
                return hits, "the crab is on the other side"
            if now > seen + 10:
                return hits, "the crab is gone"
            dx, dy = (at[0] - gun[0]) * 16 / 9, at[1] - gun[1]
            size = math.hypot(dx, dy) or 1.0
            aim = (dx / size, dy / size)
            # Aim first, then a shot about every half second.
            fire = now < seen + 0.3 and now > start + 0.5 and (now - start) % 0.5 < 0.25
            buttons = frozenset({"fire"}) if fire else frozenset()
            # The mouse aims for a keyboard. The walking keys would make us step away.
            sailor.output.apply(Action(buttons=buttons, aim=aim, point=at))
            self.sleep(0.04)
        return hits, "told to"

    @property
    def crew(self) -> list[Sailor]:
        """Whoever isn't busy at a cannon."""
        return [s for s in self.sailors if s is not self._gunner]

    def _relieve(self) -> None:
        """Call the gunner back."""
        self._relieved = True
        if self._post:
            self._post.join(3)
            self._post = None
        self._relieved = False

    def _look_at_hands(self, sailor: Sailor) -> None:
        """If the thing we think we hold lies somewhere else, we don't hold it."""
        frame = self.spotter.frame
        if sailor.held == "empty" or not sailor.at or frame is None or frame.t < sailor.took + 1:
            return
        mates = [s.at for s in self.sailors if s.at]
        for t in self.seen():
            if t.kind == sailor.held and all(math.dist((t.x, t.y), m) > 0.12 for m in mates):
                self.log(f"{sailor.name}: I'm not holding the {t.kind} after all")
                sailor.held = "empty"
                return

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
        if self._marker and self._still_there(self._marker, self.spotter.frame):
            self._maybe = None  # there are two that look alike, such as someone's speech bubble
            return
        first, self._marker, self._maybe = self._marker is None, marker, None
        self._marker_look = self._around(marker, self.spotter.frame, 9)
        if first:
            return
        self.moved_on("the goal marker moved")

    def _around(self, thing: Thing, frame, r: int) -> np.ndarray | None:
        if frame is None:
            return None
        height, width = frame.rgb.shape[:2]
        x = min(max(int(thing.x * width), r), width - r)
        y = min(max(int(thing.y * height), r), height - r)
        return frame.rgb[y - r : y + r, x - r : x + r].astype(np.int16)

    def _still_there(self, thing: Thing, frame) -> bool:
        """Does it look the same there, give or take the marker's bobbing?"""
        old, area = self._marker_look, self._around(thing, frame, 17)
        if old is None or area is None:
            return False
        n, m = old.shape[0], area.shape[0]
        return any(
            np.abs(area[y : y + n, x : x + n] - old).mean() < 22
            for y in range(m - n + 1) for x in range(m - n + 1)
        )  # fmt: skip

    def moved_on(self, why: str, newest: int = 3) -> None:
        """The game moved on. The latest tries that did something get the credit, newest most."""
        self.progress += 1
        self.log(f"   PROGRESS: {why}")
        did = [t for t in self.tries if t.result.startswith("changed")]
        did = [t for t in did if self.clock() - t.t < (8 if self._labelled else 25)]
        if self._labelled:  # there it's clear what did it, and what was brought for it
            for idea in did[-1:]:
                self.lessons.learn(idea.key, good=4)
                self.log(f"   credit 4: {idea.key}")
                if idea.fetched:
                    self.lessons.learn(idea.fetched, good=3)
                    self.log(f"   credit 3: {idea.fetched}")
            return
        for idea, good in zip(reversed(did), (4, 2, 1)[:newest], strict=False):
            self.lessons.learn(idea.key, good=good)
            self.log(f"   credit {good}: {idea.key}")

    def _note(self, sailor: Sailor, idea: Try) -> None:
        """Keep the picture and the result, for a later training. Never in the project."""
        n = self.done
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

    def _film(self) -> None:
        """Keep a short film of what happens at sea, to learn its timing from. Only of the last
        few runs, in the person's home."""
        from PIL import Image

        old = sorted(self.folder.parent.glob("*/film"))
        for folder in old[:-3]:
            for picture in folder.glob("*.jpg"):
                picture.unlink()
            folder.rmdir()
        film, last, began = self.folder / "film", None, self.clock()
        kept: deque[Path] = deque()  # the newest, so a long run doesn't fill the disk
        while not self.stop():
            time.sleep(0.11)
            if self._where not in ("map", "talk") and (not self._aboard or self._docked):
                continue
            try:
                frame = self.feed.grab()
            except FeedStalled:
                continue
            if last is None:
                film.mkdir(parents=True, exist_ok=True)
            if frame.t != last:
                last = frame.t
                name = film / f"{int((frame.t - began) * 1000):08d}.jpg"
                Image.fromarray(frame.rgb).save(name, quality=80)
                kept.append(name)
                if len(kept) > 5000:
                    kept.popleft().unlink(missing_ok=True)

    def run(self, seconds: float, stop=lambda: False) -> None:
        end = self.clock() + seconds
        self.stop = lambda: stop() or self.clock() > end
        self._game_began = self.clock()
        if self.folder and self.clock is time.monotonic:
            threading.Thread(target=self._film, daemon=True).start()
        n = 0
        for sailor in self.sailors:  # a crosshair left over the deck would hide what's under it
            self.hold(sailor, Action(point=(0.5, 0.03)), 0.05)
        try:
            while not self.stop():
                try:
                    self.check_progress()
                    crew = self.crew
                    self.turn(crew[n % len(crew)])
                except FeedStalled as exc:
                    self.log(f"waiting: {exc}")
                    self.sleep(0.5)
                n += 1
        finally:
            self._relieve()
            for sailor in self.sailors:
                sailor.output.apply(IDLE)
                sailor.output.release_all()
