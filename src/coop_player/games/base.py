"""What each game has to provide. Add a game by writing one of these."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NamedTuple, Protocol

from ..capture import Frame
from ..controls import Bindings
from ..skills import Skill


class Thing(NamedTuple):
    """Something seen on the screen, with its center as fractions of the picture."""

    kind: str
    x: float
    y: float


class Eyes(Protocol):
    """Finds things in a picture. Swap this to go from colors to a model to a detector."""

    def look(self, frame: Frame) -> list[Thing]: ...


@dataclass
class View:
    """What player 2 currently believes about the game."""

    me: tuple[float, float] | None = None  # in layout cells
    facts: dict[str, Any] = field(default_factory=dict)
    # The goals that make sense now, each with a plain description for the model.
    goals: dict[str, str] = field(default_factory=dict)


class GameAdapter(Protocol):
    name: str
    bindings: Bindings
    briefing: str  # tells the model what it's looking at

    def start(self, me) -> None:
        """Called once after we've found our own character."""

    def look(self, frame: Frame) -> View: ...

    def reflex_goal(self, view: View) -> str:
        """A sensible goal when the model is slow, silent or wrong."""

    def skills(self, goal: str, view: View) -> list[Skill]: ...

    def finished(self, goal: str, ok: bool) -> None:
        """Called when a goal ends, for games that can't see the result."""

    def correct(self, holding: str) -> None:
        """Called with what the model says is in our hands."""

    # For the companion, who talks with the person playing.
    orders: list[str]  # what a partner can ask for

    def understand(self, text: str) -> str | None:
        """The order in a sentence, if it plainly is one."""

    def toward(self, order: str, view: View) -> str | None:
        """The goal that brings an order closer now, or None if nothing does."""

    def describe(self, view: View) -> str:
        """What's going on, in a sentence or two for the model."""

    def remarks(self, view: View) -> dict[str, list[str]]:
        """Things worth a remark right now, each with a few ways to say it."""
