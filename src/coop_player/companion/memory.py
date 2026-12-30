"""What the companion remembers between sessions: names, facts and games played together.

It's one small JSON file on this computer, outside the project so it can't be published by
accident. Read it, edit it or delete it whenever you like.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

MOST_FACTS, LONGEST_FACT = 40, 140


def default_path() -> Path:
    if path := os.environ.get("COOP_MEMORY"):
        return Path(path)
    return Path.home() / ".local" / "share" / "coop-player" / "memory.json"


class Memory:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_path()
        self._lock = threading.RLock()
        self._blank()
        try:
            self._read(json.loads(self.path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            pass
        except (ValueError, TypeError, AttributeError):  # keep a damaged file for its owner
            self._blank()
            self.path.replace(self.path.with_suffix(".damaged"))

    def _blank(self) -> None:
        self.name = ""  # the companion's own
        self.partner = ""  # the person's
        self.facts: list[str] = []
        self.games: dict[str, dict] = {}

    def _read(self, saved: dict) -> None:
        self.name, self.partner = str(saved.get("name", "")), str(saved.get("partner", ""))
        self.facts = [str(f) for f in saved.get("facts", [])][-MOST_FACTS:]
        self.games = {str(k): dict(v) for k, v in saved.get("games", {}).items()}

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            body = {k: getattr(self, k) for k in ("name", "partner", "facts", "games")}
            new = self.path.with_suffix(".new")
            new.touch(mode=0o600)
            new.write_text(json.dumps(body, indent=2, ensure_ascii=False), encoding="utf-8")
            new.replace(self.path)  # all or nothing, so a crash can't leave half a file

    def rename(self, name: str) -> None:
        self.name = name
        self.save()

    def meet(self, partner: str) -> None:
        self.partner = partner
        self.save()

    def remember(self, fact: str) -> bool:
        fact = " ".join(fact.split())[:LONGEST_FACT]
        with self._lock:
            if not fact or fact.lower() in (f.lower() for f in self.facts):
                return False
            self.facts = [*self.facts, fact][-MOST_FACTS:]
            self.save()
        return True

    def forget(self, about: str) -> int:
        """Drop the facts that mention something. Returns how many."""
        with self._lock:
            keep = [f for f in self.facts if about.lower() not in f.lower()]
            gone, self.facts = len(self.facts) - len(keep), keep
            self.save()
        return gone

    def forget_everything(self) -> None:
        with self._lock:
            self._blank()
            self.path.unlink(missing_ok=True)

    def played(self, game: str, seconds: float) -> None:
        with self._lock:
            g = self.games.setdefault(game, {"times": 0, "minutes": 0})
            g["times"] += 1
            g["minutes"] = round(g["minutes"] + seconds / 60, 1)
            g["last"] = time.strftime("%Y-%m-%d")
            self.save()

    def summary(self) -> str:
        lines = [f"Your partner is called {self.partner}."] if self.partner else []
        lines += self.facts
        for game, g in self.games.items():
            lines.append(
                f"You played {game.replace('_', ' ')} together {g.get('times')} times, "
                f"{g.get('minutes')} minutes in all, last on {g.get('last')}."
            )
        return "\n".join(f"- {line}" for line in lines) or "- nothing yet, you just met"
