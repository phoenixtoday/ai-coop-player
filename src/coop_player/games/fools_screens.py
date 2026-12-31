"""Which screen of Ship of Fools is showing, and the way from the menus into a local game.

A player that presses buttons must know when it isn't in the game. These checks look at a few
places in the camera's 640x360 picture. On a screen they don't know, nothing is pressed. From the
menus there's only one way on: Play, Local, both sailors join. Never Online.
"""

from __future__ import annotations

import numpy as np

from ..controls import IDLE, Action, press

SIZE = (360, 640)
MENU_ROWS = {"play": 173, "join_friend": 191, "options": 210, "credits": 228, "exit": 246}
TITLES = {
    "play": (74, 90),
    "pause": (93, 99),
    "options": (100, 114),
    "join": (148, 164),
}  # where its frame ends


def speech(rgb: np.ndarray) -> bool:
    """Is there paper with someone's words on it?"""
    paper = rgb[284:334, 200:440].astype(int)
    pale = (paper.min(-1) > 170) & (paper[..., 0] > paper[..., 2] + 8)
    return rgb.shape[:2] == SIZE and bool(pale.mean() > 0.7)


def talking(rgb: np.ndarray) -> bool:
    """A conversation: the paper it's written on, or the black bars above and below."""
    if speech(rgb):
        return True
    bar = rgb.shape[0] // 12
    return bool(rgb[:bar].mean() < 4 and rgb[-bar // 2 :].mean() < 12 and rgb.mean() > 12)


def _white(part: np.ndarray) -> np.ndarray:
    return part.min(-1) > 205


def _teal(part: np.ndarray) -> int:
    p = part.astype(int)
    return int(((p[..., 0] < 90) & (p[..., 1] > 180) & (p[..., 2] > 150)).sum())


def sea_map(rgb: np.ndarray) -> bool:
    """The map where the next destination is chosen, with a pink and a teal button below."""
    p, q = rgb[326:343, 18:34].astype(int), rgb[326:343, 526:542].astype(int)
    pink = (p[..., 0] > 190) & (p[..., 1] < 110) & (p[..., 2] > 80)
    teal = (q[..., 1] > 180) & (q[..., 1] - q[..., 0] > 60) & (q[..., 2] > 150)
    return bool(pink.sum() > 70 and teal.sum() > 70 and rgb[320:350, 200:440].max() < 90)


def resuming(rgb: np.ndarray) -> bool:
    """On the pause screen: is Resume chosen, rather than Give Up or Return to Menu?"""
    lines = rgb[[246, 258], 294:348].min(-1) > 130
    return bool(lines.mean(1).min() > 0.8)


def shop(rgb: np.ndarray) -> bool:
    """The cook's stall in town: four price cards side by side, which hide who is behind them."""
    if rgb.shape[:2] != SIZE:
        return False
    row = rgb[60:66].astype(int)
    pale = (row.min(-1) > 190) & (row[..., 0] > row[..., 2] + 8)
    cards = [pale[:, a:b].mean() for a, b in ((152, 229), (239, 314), (329, 401), (415, 489))]
    gaps = [pale[:, x : x + 3].mean() for x in (233, 320, 407)]
    return bool(min(cards) > 0.8 and max(gaps) < 0.3)


def asking(rgb: np.ndarray) -> bool:
    """The question "Are you sure?" on paper in the middle, with a pink No and a teal Yes."""
    p = rgb[190:216, 180:460].astype(int)
    pink = (p[..., 0] > 190) & (p[..., 1] < 110) & (p[..., 2] > 80)
    teal = (p[..., 1] > 180) & (p[..., 1] - p[..., 0] > 60) & (p[..., 2] > 150)
    paper = rgb[158:164, 200:440].min(-1) > 170
    return bool(paper.mean() > 0.8 and pink[:, :140].sum() > 40 and teal[:, 140:].sum() > 40)


def menu_row(rgb: np.ndarray) -> str | None:
    """The main menu's chosen line. Its frame fades in and out, so ask about several pictures."""
    ends = {
        name: int(_white(rgb[y - 7 : y + 8, 450:458]).sum())
        + int(_white(rgb[y - 7 : y + 8, 502:511]).sum())
        for name, y in MENU_ROWS.items()
    }
    best = max(ends, key=ends.get)
    others = sum(ends.values()) - ends[best]
    return best if ends[best] >= 8 and others <= 3 else None


def _sinking(rgb: np.ndarray) -> bool:
    """A badly damaged ship puts a red edge around the picture, which hides the marks at times."""
    sides = (rgb[40:320, :6], rgb[40:320, -6:], rgb[-6:, 40:600])
    p = np.concatenate([s.reshape(-1, 3) for s in sides]).astype(np.int16)
    red = (p[:, 0] > 90) & (p[:, 0] - p[:, 1] > 70) & (p[:, 0] > p[:, 2] + 25)
    return float(red.mean()) > 0.6


def screen(rgb: np.ndarray) -> str:
    """game, talk, question, map, pause, main, play, options, join, summary or unknown."""
    if rgb.shape[:2] != SIZE:
        return "unknown"
    if sea_map(rgb):
        return "map"
    if asking(rgb):
        return "question"
    if talking(rgb):
        return "talk"
    # The marks after the ship disappear with damage, so go by the ship itself and the purse.
    ship, purse = _white(rgb[18:34, 18:34]).sum(), _white(rgb[18:66, 596:624]).sum()
    # A sinking ship makes the picture pulse red, which dims both.
    if ship >= 12 and purse > 60:
        return "game"
    if purse > 14 and _sinking(rgb):
        return "game"
    if purse > 10:  # no menu has one, so it's the game, fading in or out
        return "unknown"
    if (rgb[176:182, 70:330].min(-1) > 150).mean(1).max() > 0.95:
        return "summary"  # what the last trip brought in, with a line above the total
    line = _white(rgb[26:29, 0:200]).any(0)
    end = 200 if line.all() else int(line.argmin())
    for name, (low, high) in TITLES.items():
        if low <= end <= high:
            return name
    return "main" if menu_row(rgb) else "unknown"


class WayIn:
    """Takes both sailors from the menus into a local game, checking the screen at every step."""

    # Each joins, each takes the character on offer, then start.
    JOINING = (("green", "interact"), ("blue", "interact")) * 2 + (("blue", "start"),)

    def __init__(self, outputs: dict, grab, sleep, log) -> None:
        self.outputs, self.grab, self.sleep, self.log = outputs, grab, sleep, log
        self._step = 0
        self.hopeless = False  # the voyage is stuck for good, so give it up
        self._way = 0  # of choosing on the sea map: the last one that did something

    # On the sea map: who, which way to push first, and how long to press.
    CHOOSING = (
        ("green", None, 1.5),
        ("green", (1.0, 0.0), 0.12),
        ("green", (1.0, 0.0), 1.5),
        ("blue", None, 1.5),
        ("blue", (1.0, 0.0), 1.5),
    )

    def _give_up(self) -> None:
        """End this voyage, which leads back to town. It's the line below Resume."""
        self._tap("green", Action((0.0, 1.0)))
        looks = []
        for _ in range(8):
            rgb = self.grab().rgb
            line = max(float((rgb[y, 298:344].min(-1) > 130).mean()) for y in (265, 266, 267))
            looks.append((screen(rgb) == "pause" and not resuming(rgb), line))
            self.sleep(0.1)
        if all(moved for moved, _ in looks) and max(line for _, line in looks) > 0.7:
            self.log("the game is stuck for good: giving up this voyage")
            self.hopeless = False
            self._tap("green", press("interact"))
            for _ in range(80):  # the question is written out slowly, then come the buttons
                if asking(self.grab().rgb):
                    self.sleep(0.3)
                    self._tap("green", press("interact"))  # yes
                    break
                self.sleep(0.1)
        else:
            self.log("couldn't make out Give Up, so pressing nothing")
            self._tap("green", Action((0.0, -1.0)))

    def _choose(self) -> None:
        """Pick a destination. When nothing comes of it, try another way next time."""
        who, push, long = self.CHOOSING[self._way % len(self.CHOOSING)]
        before = self.grab().rgb.astype(np.int16)
        if push:
            self._tap(who, Action(push))
        self._tap(who, press("interact"), long)
        self.sleep(1.0)
        after = self.grab().rgb
        moved = (np.abs(after.astype(np.int16) - before).max(-1) > 50).mean()
        done = not sea_map(after) or moved > 0.02
        self.log(
            f"sea map: {who} pushed {push}, pressed for {long} s: "
            f"{'something happened' if done else 'nothing'}"
        )
        if not done:
            self._way += 1

    def _tap(self, who: str, action: Action, seconds: float = 0.12) -> None:
        self.outputs[who].apply(action)
        self.sleep(seconds)
        self.outputs[who].apply(IDLE)
        self.sleep(0.8)

    def step(self, where: str) -> None:
        if where != "join":
            self._step = 0
        if where == "main":
            rows = []
            for _ in range(8):  # the frame around the chosen line comes and goes
                rows.append(menu_row(self.grab().rgb))
                self.sleep(0.1)
            row = next((r for r in reversed(rows) if r), None)
            if row == "play":
                self._tap("green", press("interact"))
            elif row:
                self._tap("green", Action((0.0, -1.0)))
        elif where == "play":
            rgb = self.grab().rgb
            local, online = _teal(rgb[100:111, 34:72]), _teal(rgb[121:132, 34:72])
            if online > 5:
                self._tap("green", Action((0.0, -1.0)))
            elif local > 5:
                self.log("choosing a local game")
                self._tap("green", press("interact"))
        elif where == "pause":
            chosen = False
            for _ in range(8):  # the frame comes and goes
                chosen = chosen or resuming(self.grab().rgb)
                self.sleep(0.1)
            if chosen and self.hopeless:
                self._give_up()
                return
            self.log("the game is paused: " + ("going on" if chosen else "looking for Resume"))
            self._tap("green", press("interact") if chosen else Action((0.0, -1.0)))
        elif where == "question":  # not one that we've brought up, so no
            self.log("a question I didn't expect: no")
            self._tap("blue", press("drop"))
        elif where == "map":  # a neighbor of where we are is chosen already
            self._choose()
        elif where == "summary":  # Continue. Escape would leave for the menu
            self._tap("green", press("interact"))
            self._tap("blue", press("start"))
        elif where == "join" and self._step < len(self.JOINING):
            who, button = self.JOINING[self._step]
            self.log(f"{who}: {button} to join the crew")
            self._tap(who, press(button))
            self._step += 1
        self.sleep(0.3)
