"""Crewing a ship with cannons. Shared by the practice ship and Ship of Fools.

facts: held     None, ammo or plank
       cannons  {cell: "loaded" or "empty"}
       enemies  [(x, y)] at sea
       boarders [(x, y)] on deck
       holes    [cell]
Positions are in deck cells; x below the middle of the deck is the left side.
"""

from __future__ import annotations

import math
import re

from ..capture import Frame
from ..controls import Bindings
from ..layout import Cell, Layout
from ..skills import Reach, Shoot, Skill, Tap
from ..vision import ColorTracker, Me
from .base import Eyes, View

SHOTS = 3  # how many times a cannon fires before it needs loading again
MANY_HOLES = 3

ORDERS = [
    "load", "load_left", "load_right", "shoot", "shoot_left", "shoot_right", "repair", "swat",
    "fetch_ammo", "fetch_plank", "drop", "wait",
]  # fmt: skip
WORDS = [  # the first match wins. Some are what the speech recognizer makes of the word before.
    ("load", r"\b(?:re)?load\b|\b(?:low|lowed|lowered|below|lode)\b.*\bcann?ons?\b"),
    ("shoot", r"\b(?:shoot|fire|attack|kill|take out|deal with|get rid of)\b"),
    ("repair", r"\b(?:repair|patch|fix)\b|\brepel the ship\b|\bplug the\b"),
    ("swat", r"\b(?:swat|whack|smack)\b|\bhit (?:it|that|them|the)\b|\bget (?:it|them) off\b"),
    ("fetch_ammo", r"\b(?:get|grab|bring|fetch)\b.*\b(?:ammo|cannon ?balls?)\b"),
    ("fetch_plank", r"\b(?:get|grab|bring|fetch)\b.*\b(?:wood|planks?)\b"),
    ("drop", r"\b(?:drop|put down) (?:it|that|the|what)\b"),
    ("wait", r"\b(?:wait|hold on|stay there|stand still|don't move|stop moving)\b|\bweight\W*$"),
]
# These aren't orders: a question about the past, or something we should not do.
NOT_ORDERS = re.compile(
    r"^\W*(?:\w+\W+)?(?:why|what|who|when|where|how|did|do you|are|is|was|should)\b"
    r"|\b(?:don't|do not|never|stop) (?!move|moving)\w+|\b(?:i'll|i will|i'm|let me|i can)\b",
    re.I,
)


def legal_goals(facts: dict, middle: float) -> dict[str, str]:
    held, cannons = facts["held"], facts["cannons"]
    foes = {s: len(on_side(facts["enemies"], s, middle)) for s in ("left", "right")}

    def guns(side: str, state: str) -> bool:
        return any(v == state for c, v in cannons.items() if side_of(c[0], middle) == side)

    out = {}
    if held is None:
        if facts["boarders"]:
            out["swat"] = f"hit the {len(facts['boarders'])} creatures that climbed aboard"
        for side, n in foes.items():
            if n and guns(side, "loaded"):
                out[f"shoot_{side}"] = f"fire the {side} cannon at {n} enemies there"
        if "empty" in cannons.values():
            out["fetch_ammo"] = "get ammo for an empty cannon"
        if facts["holes"]:
            out["fetch_plank"] = f"get wood to fix {len(facts['holes'])} holes in the deck"
    elif held == "ammo":
        for side, n in foes.items():
            if guns(side, "empty"):
                out[f"load_{side}"] = f"load the empty {side} cannon ({n} enemies on that side)"
    elif held == "plank" and facts["holes"]:
        out["repair"] = f"fix the nearest of {len(facts['holes'])} holes"
    if held is not None:
        out["drop"] = "put down what you hold"
    out["wait"] = "stand still for a moment"
    return out


def reflex_goal(facts: dict, goals: dict[str, str], middle: float) -> str:
    """Plain sailor's sense, good enough to keep the ship afloat without a model."""
    foes = {s: len(on_side(facts["enemies"], s, middle)) for s in ("left", "right")}
    busy = sorted(foes, key=foes.get, reverse=True)
    order = [
        "swat",
        "fetch_plank" if len(facts["holes"]) >= MANY_HOLES else "",
        *[f"shoot_{s}" for s in busy],
        *[f"load_{s}" for s in busy],
        "repair",
        "fetch_ammo",
        "fetch_plank",
        "drop",
        "wait",
    ]
    return next(g for g in order if g in goals)


def side_of(x: float, middle: float) -> str:
    return "left" if x < middle else "right"


def on_side(spots, side: str, middle: float) -> list:
    return [p for p in spots if side_of(p[0], middle) == side]


class ShipAdapter:
    """Turns what the eyes see into facts, and goals into reflexes."""

    name = "ship"
    # Whether the eyes can tell what we hold and which cannons are loaded. When they can't,
    # we keep track of what we did ourselves.
    sees_state = False
    briefing = (
        "This is a co-op game seen from above. You and a partner crew a small ship. "
        "Sea monsters attack from the left and right. Keep the cannons loaded, shoot, "
        "hit creatures that climb aboard and fix holes before the ship sinks."
    )

    def __init__(self, layout: Layout, bindings: Bindings, eyes: Eyes) -> None:
        self.layout, self.bindings, self.eyes = layout, bindings, eyes
        self.commander = eyes if hasattr(eyes, "situation") else None  # a LiveModel, or nobody
        self.middle = layout.size[0] / 2
        self._tracker: ColorTracker | None = None
        self.held: str | None = None
        self.shots: dict[Cell, int] = dict.fromkeys(layout.stations("cannon"), 0)
        self._doing: tuple[Cell | None, Shoot | None] = (None, None)
        self._last: tuple[str, Cell | None] = ("", None)
        self._repeats = 0

    def start(self, me: Me) -> None:
        self._tracker = ColorTracker(me)

    def look(self, frame: Frame) -> View:
        seen = self._tracker.update(frame.small()) if self._tracker else None
        me = self.layout.to_grid(*seen) if seen else None
        spots: dict[str, list] = {}
        for thing in self.eyes.look(frame):
            spots.setdefault(thing.kind, []).append(self.layout.to_grid(thing.x, thing.y))
        if self.sees_state:
            self._see_state(me, spots)
        holes = {(math.floor(x), math.floor(y)) for x, y in spots.get("hole", [])}
        facts = {
            "held": self.held,
            "cannons": {c: "loaded" if n else "empty" for c, n in self.shots.items()},
            "enemies": [p for p in spots.get("enemy", []) if not self._on_deck(p)],
            "boarders": [p for p in spots.get("boarder", []) if self._on_deck(p)],
            "holes": sorted(c for c in holes if self.layout.is_floor(c)),
        }
        if self.commander:  # tell the model what it can't see
            guns = [f"{side_of(x, self.middle)} {facts['cannons'][x, y]}" for x, y in self.shots]
            self.commander.situation = {
                "who": "second",
                "held": self.held or "nothing",
                "cannons": ", ".join(sorted(guns)),
            }
        return View(me, facts, legal_goals(facts, self.middle))

    def _see_state(self, me, spots: dict[str, list]) -> None:
        loaded = {(math.floor(x), math.floor(y)) for x, y in spots.get("loaded", [])}
        self.shots = {c: SHOTS if c in loaded else 0 for c in self.shots}
        if me is None:
            return
        near = [(math.dist(p, me), kind) for kind in ("ammo", "plank") for p in spots.get(kind, [])]
        self.held = min(near)[1] if near and min(near)[0] < 0.5 else None

    def _on_deck(self, p) -> bool:
        return self.layout.is_floor((math.floor(p[0]), math.floor(p[1])))

    def reflex_goal(self, view: View) -> str:
        return reflex_goal(view.facts, view.goals, self.middle)

    def skills(self, goal: str, view: View) -> list[Skill]:
        lay, f = self.layout, view.facts
        me = view.me or (self.middle, lay.size[1] / 2)

        def nearest(cells):
            return min(cells, key=lambda c: math.dist((c[0] + 0.5, c[1] + 0.5), me), default=None)

        self._doing = (None, None)
        if goal == "drop":
            return [Tap("drop")]
        verb, _, side = goal.partition("_")
        state = {"shoot": "loaded", "load": "empty"}.get(verb)
        if state:
            cell = nearest([c for c in on_side(f["cannons"], side, self.middle)
                            if f["cannons"][c] == state])  # fmt: skip
        elif verb == "fetch":
            cell = nearest(lay.stations(side))
        elif goal == "repair":
            cell = nearest(f["holes"])
        elif goal == "swat":
            on = [(math.floor(x), math.floor(y)) for x, y in f["boarders"]]
            cell = nearest(on)
        else:
            return []
        if cell is None:
            return []
        out: list[Skill] = [Reach(lay, cell, "fire" if goal == "swat" else "interact")]
        shoot = None
        if verb == "shoot":
            shoot = Shoot(
                lay,
                cell,
                lambda v: on_side(v.facts["enemies"], side, self.middle),
                self.shots[cell] or SHOTS,
            )
            out.append(shoot)
        self._doing = (cell, shoot)
        # Doing the same thing to the same spot again and again means it isn't working. The usual
        # cause is that we hold something we don't know about, so put it down first.
        self._repeats = self._repeats + 1 if self._last == (goal, cell) else 0
        self._last = (goal, cell)
        if self._repeats >= 2 and self.held is None and not self.sees_state:
            self._repeats = 0
            out.insert(0, Tap("drop"))
        return out

    def finished(self, goal: str, ok: bool) -> None:
        cell, shoot = self._doing
        if shoot is not None:
            self.shots[cell] = max(0, self.shots[cell] - shoot.fired)
        if not ok:
            return
        if goal.startswith("fetch_"):
            self.held = goal.removeprefix("fetch_")
        elif goal.startswith("load_"):
            self.held, self.shots[cell] = None, SHOTS
        elif goal in ("repair", "drop"):
            self.held = None

    orders = ORDERS

    def understand(self, text: str) -> str | None:
        text = text.replace("\u2019", "'")
        if NOT_ORDERS.search(text):
            return None
        verb = next((v for v, words in WORDS if re.search(words, text, re.I)), None)
        sides = set(re.findall(r"\b(left|right)\b", text.lower()))
        return f"{verb}_{sides.pop()}" if verb in ("load", "shoot") and len(sides) == 1 else verb

    def toward(self, order: str, view: View) -> str | None:
        goals, held = view.goals, view.facts["held"]
        if order in goals:
            return order
        verb, _, side = order.partition("_")
        sides = [side] if side else ["left", "right"]
        need = None
        if verb == "shoot":
            ready = [s for s in sides if f"shoot_{s}" in goals]
            if ready:
                return f"shoot_{ready[0]}"
            if held == "plank" and on_side(view.facts["enemies"], sides[0], self.middle):
                return "drop"
            sides = [s for s in sides if on_side(view.facts["enemies"], s, self.middle)]
            verb = "load"
        if verb == "load":
            for s in sides:
                if f"load_{s}" in goals:
                    return f"load_{s}"
                guns = on_side(view.facts["cannons"], s, self.middle)
                if any(view.facts["cannons"][c] == "empty" for c in guns):
                    need = "ammo"
        elif order == "repair" and view.facts["holes"]:
            need = "plank"
        elif order == "swat" and view.facts["boarders"]:
            need = "nothing"  # with full hands, hitting does nothing
        elif verb == "fetch" and held != side:
            need = side
        if need is None:
            return None
        if held is not None:
            return "drop" if held != need else None
        return f"fetch_{need}" if f"fetch_{need}" in goals else None

    def describe(self, view: View) -> str:
        f = view.facts
        guns = sorted(f"{side_of(c[0], self.middle)} {s}" for c, s in f["cannons"].items())
        return (
            f"You hold {f['held'] or 'nothing'}. Cannons: {', '.join(guns)}. You know of "
            f"{len(f['enemies'])} enemies at sea, {len(f['boarders'])} creatures aboard and "
            f"{len(f['holes'])} holes in the deck."
        )

    def remarks(self, view: View) -> dict[str, list[str]]:
        f, out = view.facts, {}
        if len(f["holes"]) >= MANY_HOLES:
            out["leaking"] = ["We're leaking badly!", "So many holes! I'll help patch them."]
        if f["boarders"]:
            out["boarders"] = ["Something climbed aboard!", "Hey, get off our ship!"]
        for side in ("left", "right"):
            if len(on_side(f["enemies"], side, self.middle)) >= 3:
                out[f"crowd {side}"] = [f"Lots of them on the {side}!", f"Watch the {side} side!"]
        return out

    def correct(self, holding: str) -> None:
        """Take the model's word for what's in our hands, when it's a clear answer."""
        if self.sees_state:
            return
        if holding == "nothing":
            self.held = None
        elif holding in ("ammo", "plank"):
            self.held = holding
