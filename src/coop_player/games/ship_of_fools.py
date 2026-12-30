"""Ship of Fools, played as an ordinary second local player.

NOT YET RUN AGAINST THE REAL GAME. The controller buttons come from players' posts. The
keyboard keys aren't published anywhere I could find, so data/ship_of_fools_controls.json
leaves them empty until someone copies them from the game's controls menu.
"""

from __future__ import annotations

from pathlib import Path

from ..controls import Bindings
from ..layout import Layout
from .base import Eyes
from .ship import ShipAdapter

DATA = Path(__file__).parent.parent / "data"
CONTROLS = DATA / "ship_of_fools_controls.json"

# What `map` looks for, to help a person write the deck's layout file.
STATIONS = ["ammo", "plank", "cannon", "empty cannon stand"]


class ShipOfFoolsAdapter(ShipAdapter):
    name = "ship_of_fools"
    briefing = "This is Ship of Fools, seen from above. " + ShipAdapter.briefing.partition(". ")[2]

    def __init__(self, layout: Layout, eyes: Eyes, bindings: Bindings | None = None) -> None:
        if not layout.checked:
            raise ValueError(
                f"layout '{layout.name}' hasn't been checked. Compare it with the ship in the "
                'game, fix it, then set "checked": true in its file.'
            )
        super().__init__(layout, bindings or Bindings.load(CONTROLS), eyes)
