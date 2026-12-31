"""Streams the live feed into a vision model and turns its answers into commands.

The model watches a short clip, says where things are and gives one command. By the time it
answers, the clip is a second or so old. So each thing it pointed at is followed through the
pictures that came in meanwhile, and from then on in every new picture, by simple matching. The
model says what something is. The matching keeps track of where it is now.

The command comes first in the answer and is used as soon as it's written, while the model is
still listing what it sees.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass

from ..capture import Frame
from ..feed import Feed
from ..games.base import Thing
from ..vision import Follower
from .model import ERRORS, VisionModel

COMMANDS = {
    "swat": "hit a creature that climbed aboard",
    "shoot_left": "fire a loaded left cannon",
    "shoot_right": "fire a loaded right cannon",
    "fetch_ammo": "get ammo, with empty hands",
    "load_left": "put the ammo you hold into a left cannon",
    "load_right": "put the ammo you hold into a right cannon",
    "fetch_plank": "get wood, with empty hands",
    "repair": "fix a hole with the wood you hold",
    "wait": "nothing useful to do",
}
SEEN = {"enemies": ("enemy", 4), "boarders": ("boarder", 3), "holes": ("hole", 6)}
HOLDING = ["nothing", "ammo", "plank", "unsure"]

PROMPT = """{briefing}
{clip} You are the {who} sailor. I believe you hold {held}, and the cannons are: {cannons}.
Give the one command that helps the team most right now:
{commands}
Then say where you see things in the newest picture, as [x, y] from 0 to 1000 across and down:
enemies in the sea, boarders (creatures on the deck) and holes in the deck."""
WRITTEN = re.compile(r'"command"\s*:\s*"(\w+)"\s*,\s*"holding"\s*:\s*"(\w+)"')


def _schema() -> dict:
    spot = {
        "type": "array",
        "items": {"type": "integer", "minimum": 0, "maximum": 1000},
        "minItems": 2,
        "maxItems": 2,
    }
    fields = {
        "command": {"type": "string", "enum": list(COMMANDS)},
        "holding": {"type": "string", "enum": HOLDING},
    }
    fields |= {k: {"type": "array", "items": spot, "maxItems": n} for k, (_, n) in SEEN.items()}
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


@dataclass(frozen=True)
class Command:
    goal: str
    holding: str
    seen: float  # when the newest picture the model saw was taken
    answered: float


class LiveModel:
    """Both the eyes and the commander. Runs until closed, always on the newest pictures."""

    def __init__(self, feed: Feed, model: VisionModel, briefing: str, frames: int = 3,
                 gap: float = 0.25, keep: float = 4.0, start: bool = True) -> None:  # fmt: skip
        self.feed, self.model, self.briefing = feed, model, briefing
        self.frames, self.gap, self.keep = frames, gap, keep
        self.errors: list[str] = []
        self.picture_age: list[float] = []  # how old the newest picture was when it was sent
        self.command: Command | None = None
        self.situation: dict = {"who": "second", "held": "nothing", "cannons": "unknown"}
        self._followers: list[Follower] = []
        self.delays: list[float] = []  # from picture taken to command given
        self._asked = self._looked = float("-inf")
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.hold = threading.Event()  # set while the model is needed for a conversation
        if start:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while not self._stop.is_set():
            if self.hold.is_set() or not self.think():
                self._stop.wait(0.05)

    def think(self) -> bool:
        """One round: newest clip in, a command and things out. False if there's nothing new."""
        clip = self.next_clip()
        if clip is None:
            return False

        def early(text: str) -> None:
            if self.command is None or self.command.seen < clip[-1].t:
                if found := WRITTEN.search(text):
                    self.order(clip, *found.groups())

        try:
            pictures = [f.rgb for f in clip]
            said = self.model.ask(self.prompt(clip), pictures, _schema(), 220, while_writing=early)
            self.learn(clip, said)
        except ERRORS as exc:
            self.errors.append(f"{type(exc).__name__}: {exc}")
            self._stop.wait(0.3)
        return True

    def next_clip(self) -> list[Frame] | None:
        clip = self.feed.clip(self.frames, self.gap)
        if not clip or clip[-1].t <= self._asked or self.feed.age() > self.feed.max_age:
            return None
        self._asked = clip[-1].t
        self.picture_age.append(self.feed.clock() - clip[-1].t)
        return clip

    def order(self, clip: list[Frame], goal: str, holding: str) -> None:
        if goal not in COMMANDS:
            raise ValueError(f"not a command: {goal!r}")
        self.command = Command(goal, holding, clip[-1].t, self.feed.clock())
        self.delays.append(self.command.answered - self.command.seen)

    def learn(self, clip: list[Frame], said: dict) -> None:
        things = [
            Thing(kind, x / 1000, y / 1000)
            for name, (kind, most) in SEEN.items()
            for x, y in said[name][:most]
        ]
        if self.command is None or self.command.seen < clip[-1].t:
            self.order(clip, said["command"], said["holding"])
        followers = [Follower(clip[-1], t) for t in things]
        for frame in self.feed.since(clip[-1].t):  # catch up with what happened meanwhile
            for f in followers:
                f.update(frame)
        with self._lock:
            self._followers, self._looked = followers, clip[-1].t

    def status(self) -> str:
        """One line for the person watching: is the video live and is the model keeping up?"""

        def middle(values):
            recent = sorted(values[-20:])
            return recent[len(recent) // 2] if recent else float("nan")

        text = (
            f"live: {self.feed.rate():.0f} pictures/s, the newest {self.feed.age() * 1000:.0f} ms "
            f"old; commands {middle(self.delays):.2f} s after the picture, "
            f"full answers in {middle(self.model.seconds):.2f} s"
        )
        return text + (
            f"; {len(self.errors)} errors, last: {self.errors[-1]}" if self.errors else ""
        )

    def prompt(self, clip: list[Frame]) -> str:
        n, span = len(clip), clip[-1].t - clip[0].t
        text = "This is a picture of the game." if n == 1 else (
            f"These {n} pictures are the last {span:.1f} seconds of live video, oldest first. "
            "Use them to see what moves and where."
        )  # fmt: skip
        listed = "\n".join(f"- {k}: {v}" for k, v in COMMANDS.items())
        return PROMPT.format(briefing=self.briefing, clip=text, commands=listed, **self.situation)

    def look(self, frame: Frame) -> list[Thing]:
        """Where the things the model pointed at are in this picture."""
        with self._lock:
            followers, looked = self._followers, self._looked
        if frame.t - looked > self.keep:
            return []
        for f in followers:
            f.update(frame)
        return [f.thing for f in followers if not f.lost]

    def close(self) -> None:
        self._stop.set()


class ScriptedBrain:
    """No model at all: the game's own rules pick every goal. The baseline to beat."""

    command = None


def point_at(model: VisionModel, picture, kinds: list[str], briefing: str) -> list[Thing]:
    """A careful one-off look for things that never move, such as the ship's stations."""
    thing = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": kinds},
            "x": {"type": "integer"},
            "y": {"type": "integer"},
        },
        "required": ["kind", "x", "y"],
    }
    schema = {
        "type": "object",
        "properties": {"things": {"type": "array", "items": thing, "maxItems": 20}},
        "required": ["things"],
    }
    prompt = (
        f"{briefing}\nPoint at every one of these you can see: {', '.join(kinds)}. Give x and y of "
        "its center from 0 to 1000, across and down the picture. Leave out what you can't see."
    )
    written = [""]

    def keep(text: str) -> None:
        written[0] = text

    try:
        said = model.ask(prompt, [picture], schema, 500, long_edge=1024, while_writing=keep)
        things = said["things"]
    except json.JSONDecodeError:  # it repeated itself until it was cut off: use what's whole
        things = [json.loads(t) for t in re.findall(r'\{"kind"[^{}]*\}', written[0])]
    return [Thing(t["kind"], t["x"] / 1000, t["y"] / 1000) for t in things]
