"""What player 2 can do, independent of keyboard or controller."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DIRECTIONS = ("left", "right", "up", "down")


@dataclass(frozen=True)
class Action:
    """One tick of input. `move` and `aim` are (right, down), each from -1 to 1."""

    move: tuple[float, float] = (0.0, 0.0)
    buttons: frozenset[str] = field(default_factory=frozenset)
    aim: tuple[float, float] | None = None  # where to point the cannon, for a stick
    point: tuple[float, float] | None = None  # the same target on screen (0 to 1), for a mouse


IDLE = Action()


def press(*names: str, **kw) -> Action:
    return Action(buttons=frozenset(names), **kw)


@dataclass(frozen=True)
class Bindings:
    """How a game names its controls. Only what's listed here can ever be pressed."""

    # semantic name -> a character ("e"), a key ("shift", "space") or "mouse_left"
    keys: dict[str, str | None]
    # semantic name -> A B X Y LB RB LT RT START BACK
    pad: dict[str, str | None]
    aim_stick: str = "left"
    checked: bool = False  # a person has compared these with the game's own controls menu

    @classmethod
    def load(cls, path: str | Path) -> Bindings:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["keyboard"], d["gamepad"], d.get("aim_stick", "left"), d.get("checked", False))

    def missing(self, kind: str) -> list[str]:
        table = self.keys if kind == "keyboard" else self.pad
        return sorted(name for name, key in table.items() if not key)

    def keys_for(self, action: Action, threshold: float = 0.38) -> set[str]:
        """Turn a stick direction plus buttons into the set of keys to hold."""
        x, y = action.move
        wanted = [
            name
            for name, on in zip(
                DIRECTIONS,
                (x <= -threshold, x >= threshold, y <= -threshold, y >= threshold),
                strict=True,
            )
            if on
        ]
        return {self._get(self.keys, n) for n in [*wanted, *action.buttons]}

    def pad_buttons(self, action: Action) -> set[str]:
        return {self._get(self.pad, n) for n in action.buttons}

    def sticks(self, action: Action) -> tuple[tuple[float, float], tuple[float, float]]:
        """(left stick, right stick), both with down as positive."""
        left, right = action.move, (0.0, 0.0)
        if action.aim is not None:
            if self.aim_stick == "left":
                left = action.aim
            else:
                right = action.aim
        return left, right

    @staticmethod
    def _get(table: dict[str, str | None], name: str) -> str:
        key = table[name]
        if not key:
            raise ValueError(f"the control for '{name}' isn't filled in yet")
        return key
