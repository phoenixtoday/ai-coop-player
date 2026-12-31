"""The self-playing loop, on a tiny pretend deck instead of the game."""

import copy
import json
import math
import random
from types import SimpleNamespace

import numpy as np
import pytest

from coop_player.capture import Frame
from coop_player.controls import Action
from coop_player.explore import MoveTracker, Views
from coop_player.games import fools_eyes
from coop_player.games.base import Thing
from coop_player.games.fools_eyes import (
    crab,
    landing,
    loaded,
    on_deck,
    plain,
    sailors,
    ship_shift,
    stands,
)
from coop_player.games.fools_labels import labels
from coop_player.games.fools_screens import WayIn, screen, shop, talking
from coop_player.learner import Learner, Lessons, Try, settled_change


class Deck:
    """One blue sailor and a plank that disappears when used. Time passes only on sleep."""

    def __init__(self):
        self.talk_until = 0.0
        self.now, self.x, self.y = 0.0, 200.0, 170.0
        self.plank, self.wall = (400, 170), 1000
        self.action = None
        self.water = random.Random(1)

    def apply(self, action):
        self.action = action
        if "interact" in action.buttons and self.plank:
            if abs(self.x - self.plank[0]) < 30:
                self.plank, self.talk_until = None, self.now + 4  # the game has something to say

    def release_all(self):
        self.action = None

    def sleep(self, seconds):
        if self.action:
            self.x = min(self.wall, self.x + self.action.move[0] * 140 * seconds)
            self.y += self.action.move[1] * 140 * seconds
        self.now += seconds

    def grab(self, wait=None):
        rgb = BOARDS.copy()
        rgb[250:] = self.water.randrange(80, 200)  # never still
        if self.plank:
            x, y = self.plank
            rgb[y - 11 : y + 11, x - 11 : x + 11] = (150, 130, 110)
        x, y = int(self.x), int(self.y)
        rgb[y - 12 : y + 12, x - 8 : x + 8] = (60, 160, 230)
        rgb[20:30, 20:60] = rgb[20:60, 600:620] = 255  # the icons that are there during play
        if self.now < self.talk_until:
            rgb[:42] = rgb[-42:] = 0
        return Frame(rgb, self.now)


# A deck with some texture, since scrolling is measured from it.
BOARDS = np.random.default_rng(2).integers(100, 140, (45, 80, 1), np.uint8)
BOARDS = BOARDS.repeat(8, 0).repeat(8, 1).repeat(3, 2)
PLATES = [Thing("plate", 0.2, 0.3), Thing("plate", 0.308, 0.3)]


class Spotter:
    looks = 1
    frame = None

    def __init__(self, deck):
        self.deck, self.frame = deck, deck.grab()

    @property
    def things(self):
        if not self.deck.plank:
            return []
        x, y = self.deck.plank
        self.frame = self.deck.grab()
        return PLATES + [Thing("marker", x / 640, (y - 60) / 360), Thing("plank", x / 640, y / 360)]


def make(tmp_path, deck):
    lessons = Lessons(tmp_path / "lessons.json", random.Random(3))
    learner = Learner(
        deck, Spotter(deck), {"blue": deck}, lessons, tmp_path / "run",
        log=lambda _: None, clock=lambda: deck.now, sleep=deck.sleep,
    )  # fmt: skip
    learner.on_deck = lambda: True
    return learner


def test_finds_itself_tries_things_and_measures_what_worked(tmp_path):
    deck = Deck()
    learner = make(tmp_path, deck)
    learner.run(90)
    assert deck.plank is None, "it never worked out how to pick up the plank"
    good, _ = Lessons(tmp_path / "lessons.json").counts["empty: interact plank"]
    assert good == 4 and learner.progress == 1
    assert not any("attack plank" in k for k in learner.lessons.counts)
    assert "tried" in json.loads((tmp_path / "run" / "log.jsonl").read_text().splitlines()[0])


def test_a_wall_is_not_a_failed_button(tmp_path):
    deck = Deck()
    deck.wall = 260
    learner = make(tmp_path, deck)
    sailor = learner.sailors[0]
    assert learner.find(sailor)
    assert not learner.walk(sailor, (400 / 640, 170 / 360), 0.045)
    assert learner.lessons.counts == {} and deck.now < 12


def test_moving_water_is_not_a_result():
    rng = np.random.default_rng(0)
    before = [rng.integers(0, 255, (50, 50, 3), np.uint8) for _ in range(5)]
    after = [rng.integers(0, 255, (50, 50, 3), np.uint8) for _ in range(5)]
    assert settled_change(before, after) == 0
    still = [np.zeros((50, 50, 3), np.uint8)] * 5
    assert settled_change(still, [f + 90 for f in still]) == 2500


def test_what_works_is_tried_more(tmp_path):
    lessons = Lessons(tmp_path / "lessons.json", random.Random(0))
    lessons.learn("empty: interact plank", good=6)
    lessons.learn("empty: attack plank", bad=6)
    draws = [
        lessons.guess("empty: interact plank") > lessons.guess("empty: attack plank")
        for _ in range(100)
    ]
    assert sum(draws) > 90
    assert Lessons(lessons.path).counts == lessons.counts


def test_a_damaged_notebook_is_kept(tmp_path):
    path = tmp_path / "lessons.json"
    path.write_text("{oops")
    assert Lessons(path).counts == {}
    assert path.with_suffix(".damaged").exists()


def test_notices_a_conversation():
    rgb = np.full((360, 640, 3), 120, np.uint8)
    assert not talking(rgb)
    rgb[:42] = rgb[-42:] = 0
    assert talking(rgb) and not talking(np.zeros_like(rgb))


def test_the_goal_moves_on_only_when_seen_twice(tmp_path):
    deck = Deck()
    learner = make(tmp_path, deck)
    eyes = learner.spotter = type("Eyes", (), {"looks": 0, "things": [], "frame": None})()
    key = "empty: interact plank"
    learner.tries = [Try("interact", "plank", (0.5, 0.5), key, 0.0, "changed 99 pixels")]

    def look(*spots):
        eyes.looks, eyes.things = eyes.looks + 1, [Thing("marker", *s) for s in spots]
        learner.check_progress()

    for spots in [(0.5, 0.3)], [(0.5, 0.3)], [], [(0.8, 0.3)], [(0.5, 0.3)], []:
        look(*spots)
    assert learner.progress == 0, "a slip of the eyes isn't progress"
    look((0.8, 0.3))
    look((0.8, 0.3))
    assert learner.progress == 1 and learner.lessons.counts[key] == [4, 0]


def play_menu(teal_row):
    rgb = np.full((360, 640, 3), 40, np.uint8)
    rgb[26:29, 0:80] = 255
    rgb[teal_row - 3 : teal_row + 3, 38:60] = (40, 220, 190)
    return rgb


def test_never_chooses_online():
    class Menu:
        row, chosen = 126, None

        def apply(self, action):
            if "interact" in action.buttons:
                self.chosen = self.row
            elif action.move[1] < 0:
                self.row = 105

    menu = Menu()
    way = WayIn(
        {"green": menu}, lambda: Frame(play_menu(menu.row), 0.0), lambda s: None, lambda t: None
    )
    assert screen(play_menu(126)) == "play"
    way.step("play")
    assert menu.chosen is None and menu.row == 105
    way.step("play")
    assert menu.chosen == 105


def test_presses_nothing_on_an_unknown_screen(tmp_path):
    deck = Deck()
    learner = make(tmp_path, deck)
    plain = Frame(np.full((360, 640, 3), 90, np.uint8), 0.0)
    learner.feed = type("Feed", (), {"grab": lambda self, wait=None: plain})()
    learner.way_in.grab = learner.feed.grab
    pressed = []
    deck.apply = pressed.append
    learner.turn(learner.sailors[0])
    learner.press(learner.sailors[0], "interact")
    assert screen(plain.rgb) == "unknown" and pressed == []


def test_notices_a_speech_box_without_black_bars():
    rgb = np.full((360, 640, 3), 120, np.uint8)
    rgb[20:30, 20:60] = rgb[20:60, 600:620] = 255
    assert screen(rgb) == "game"
    rgb[276:340, 153:487] = (240, 235, 215)
    assert screen(rgb) == "talk"


def test_talking_to_the_same_person_again_is_not_progress(tmp_path):
    learner = make(tmp_path, Deck())
    rng = np.random.default_rng(0)
    first, second = (np.full((360, 640, 3), 230, np.uint8) for _ in range(2))
    for rgb in (first, second):
        rgb[290:300, 180:460][rng.random((10, 280)) > 0.5] = 60
    assert [learner._heard_before(p) for p in (first, second, first)] == [False, False, True]


def test_knows_what_it_picked_up_by_what_lay_there(tmp_path):
    learner = make(tmp_path, Deck())
    sailor = learner.sailors[0]
    where = (400 / 640, 175 / 360)
    learner._hands(sailor, Try("pick_up", "plate", where, "empty: pick_up plate"))
    assert sailor.held == "plank"
    learner._hands(sailor, Try("interact", "hole", where, "plank: interact hole"))
    assert sailor.held == "empty"


def test_drives_off_a_crab(tmp_path):
    """The crab hangs on the upper railing until it has been hit five times."""

    class Crab(Deck):
        hits, down = 0, False

        def apply(self, action):
            self.action = action
            fire = "fire" in action.buttons
            if fire and not self.down and abs(self.x - 330) < 45 and self.y < 185:
                self.hits += 1
            self.down = fire

        def grab(self, wait=None):
            frame = super().grab()
            frame.rgb[:42] = np.where(frame.rgb[:42] == 255, 255, 120)
            if self.hits < 5:
                frame.rgb[100:125, 300:360] = (120, 60, 75)
            return frame

    deck = Crab()
    deck.plank = None
    learner = make(tmp_path, deck)
    assert learner.find(learner.sailors[0])
    learner.fight()
    assert deck.hits == 5
    assert sum(good for good, _ in learner.lessons.counts.values()) == 2
    deck.hits = 0
    assert crab(deck.grab().rgb) and not crab(Deck().grab().rgb)


def test_leaves_a_red_thing_alone_that_never_does_anything(tmp_path):
    class Dock(Deck):
        def grab(self, wait=None):
            frame = super().grab()
            frame.rgb[100:125, 300:360] = (120, 60, 75)
            return frame

    dock = Dock()
    learner = make(tmp_path, dock)
    assert learner.find(learner.sailors[0]) and learner._crab(dock.grab().rgb)
    learner.fight()
    assert learner._crab(dock.grab().rgb) is None
    assert not any("fight" in key for key in learner.lessons.counts)


def label(rgb, x, y, side):
    """The key's symbol, with a beige bar and a dark word on one side of it."""
    rgb[y - 4 : y + 5, x - 4 : x + 5] = (245, 243, 215)
    start = x + 5 if side == "right" else x - 31
    rgb[y - 5 : y + 6, start : start + 27] = (208, 191, 176)
    rgb[y - 2 : y + 3, start + 4 : start + 22 : 4] = (120, 105, 95)


def test_reads_which_button_a_label_is_for():
    deck = np.full((360, 640, 3), (214, 197, 193), np.uint8)
    assert labels(deck, (0.5, 0.5)) == []
    label(deck, 330, 185, "right")
    assert [f.command for f in labels(deck, (0.5, 0.5))] == ["interact"]
    label(deck, 312, 160, "left")
    assert {f.command for f in labels(deck, (0.5, 0.5))} == {"interact", "pick_up"}
    assert labels(deck, (0.8, 0.5)) == []


def test_presses_what_the_label_says_and_learns_where_there_is_none(tmp_path):
    class Labelled(Deck):
        def grab(self, wait=None):
            frame = super().grab()
            if self.plank and abs(self.x - self.plank[0]) < 30:
                label(frame.rgb, int(self.x) + 22, int(self.y), "left")
            return frame

        def apply(self, action):
            if "carry_cannon" in action.buttons:  # what "Pick Up" stands for
                action = Action(action.move, frozenset({"interact"}))
            super().apply(action)

    deck = Labelled()
    learner = make(tmp_path, deck)
    learner._labelled = True
    learner.run(90)
    assert deck.plank is None
    assert any("use plank" in key for key in learner.lessons.counts)
    assert not any("pick_up" in key for key in learner.lessons.counts)


def test_sees_holes_and_planks_at_once():
    deck = np.full((360, 640, 3), (214, 197, 193), np.uint8)
    assert not any(on_deck(deck).values())
    deck[152:166, 318:334] = (70, 65, 78)
    deck[172:182, 376:394] = (160, 135, 128)
    seen = on_deck(deck)
    (hx, hy), (px, py) = seen["hole"][0], seen["plank"][0]
    assert abs(hx * 640 - 326) < 4 and abs(hy * 360 - 159) < 4
    assert abs(px * 640 - 385) < 5 and abs(py * 360 - 177) < 4
    assert len(seen["hole"]) == len(seen["plank"]) == 1


def ring(rgb, x, y):
    for a in np.linspace(0, 2 * np.pi, 200):
        rgb[y + round(8 * np.sin(a)), x + round(11.3 * np.cos(a))] = (250, 236, 236)


def test_sees_the_ring_where_something_lands():
    deck = np.full((360, 640, 3), (203, 188, 184), np.uint8)
    deck[152:166, 340:356] = (70, 65, 78)
    assert landing(deck) is None
    ring(deck, 267, 163)
    x, y = landing(deck)
    assert abs(x * 640 - 267) < 5 and abs(y * 360 - 163) < 5


def test_learns_when_to_send_the_ball_back(tmp_path):
    """The crab throws a ball that lands 3.7 s after the ring appears. A held swing sends it back if
    let go within 0.4 to 0.15 s before it lands. After that it only goes out."""

    class Battle(Deck):
        thrown, hit, back, since = 0.0, None, False, None

        def clip(self, count, gap):
            times = [self.now - gap * n for n in range(count)]
            return [Frame(self.picture(t), t) for t in times[::-1]]

        def grab(self, wait=None):
            return Frame(self.picture(self.now), self.now)

        def picture(self, now):
            rgb = BOARDS.copy()
            rgb[110:230, 150:490] = (203, 188, 184)
            rgb[20:30, 20:60] = rgb[20:60, 600:620] = 255
            age, land = now - self.thrown, 3.7
            pale = self.back and 0.2 < now - self.hit < 0.5
            rgb[55:80, 280:320] = (225, 185, 200) if pale else (150, 108, 118)
            if 0 <= age < land:
                ring(rgb, 300, 185)
                if age > land - 0.6 and self.hit is None:
                    y = int(185 - 190 * (land - age))
                    rgb[y - 5 : y + 5, 295:305] = (240, 90, 130)
            elif land <= age < land + 2.75 and self.hit is None:
                rgb[176:195, 291:310] = (230, 40, 110)
            x, y = int(self.x), int(self.y)
            rgb[y - 12 : y + 12, x - 8 : x + 8] = (60, 160, 230)
            return rgb

        def apply(self, action):
            fire = "fire" in action.buttons
            if fire and self.since is None:
                self.since = self.now
            if not fire and self.since is not None:
                held, self.since = self.now - self.since, None
                early = self.thrown + 3.7 - self.now
                if self.hit is None and early < 0.4 and abs(self.x - 300) < 45:
                    self.hit, self.back = self.now, held > 0.9 and early > 0.15
            super().apply(action)

    battle = Battle()
    battle.plank = None
    learner = make(tmp_path, battle)
    learner._labelled = True
    me, log = learner.sailors[0], []
    learner.log = log.append
    for _ in range(30):
        battle.x, battle.y = 200.0, 170.0
        me.tracker = MoveTracker(battle.x / 640, battle.y / 360 - me.FEET)
        battle.sleep(1)
        battle.thrown, battle.hit, battle.back = battle.now + 0.001, None, False
        battle.sleep(0.01)
        learner.parry(learner._ring())
    counts = {k: v for k, v in learner.lessons.counts.items() if "it lands" in k}
    assert max(counts, key=lambda k: counts[k][0]) == "swing 0.3 s before it lands", log
    assert sum("HIT THE CRAB" in line for line in log[-10:]) >= 8, log

    # Noticed late, it still knows when the ring showed, and drops what it's doing.
    battle.sleep(5)
    battle.thrown, battle.hit, battle.back = battle.now + 0.001, None, False
    battle.sleep(1.5)
    battle.x = 200.0  # not on top of the ring
    assert abs(learner._ring_since(learner._ring()) - battle.thrown) < 0.15
    learner._aboard, before = True, battle.now
    assert not learner._wait(me, 1.5) and battle.now - before < 0.2
    battle.sleep(8)
    assert learner._wait(me, 0.5)


def test_sees_both_sailors_on_the_ship_without_moving(tmp_path):
    deck = np.full((360, 640, 3), (203, 188, 184), np.uint8)
    assert sailors(deck) == {}
    deck[150:166, 300:318] = (150, 205, 140)  # the green fish
    deck[150:172, 380:394] = (222, 254, 254)  # the pale blue one
    seen = sailors(deck)
    assert abs(seen["green"][0] * 640 - 309) < 5 and abs(seen["blue"][0] * 640 - 387) < 5
    deck[150:166, 300:318] = (130, 80, 145)  # the fish from behind
    assert abs(sailors(deck)["green"][0] * 640 - 309) < 5

    learner = make(tmp_path, Deck())
    learner._labelled = learner._aboard = True
    me = learner.sailors[0]
    learner._know(deck)
    assert me.tracker is None, "one glimpse isn't enough"
    learner._know(deck)
    assert abs(me.at[0] * 640 - 387) < 5


def test_sees_the_crab_at_the_bow_too():
    ship = np.full((360, 640, 3), (120, 180, 193), np.uint8)
    assert crab(ship) is None
    ship[100:125, 440:480] = (150, 108, 118)
    x, y = crab(ship)
    assert abs(x * 640 - 460) < 6 and abs(y * 360 - 112) < 6
    ship[100:125, 440:480] = (120, 180, 193)
    ship[232:256, 470:510] = (150, 108, 118)  # in the water, where nobody can reach it
    assert crab(ship) is None
    ship[100:125, 440:480] = (150, 118, 100)  # a plank
    assert crab(ship) is None


def test_knows_the_generator_and_whether_it_stands_on_a_pedestal():
    deck = np.full((360, 640, 3), (203, 188, 184), np.uint8)
    assert on_deck(deck)["generator"] == on_deck(deck)["shells"] == []
    deck[144:153, 185:197] = (90, 160, 145)
    x, y = on_deck(deck)["generator"][0]
    assert abs(x * 640 - 191) < 5 and abs(y * 360 - 159) < 6
    deck[144:153, 185:197] = (203, 188, 184)
    deck[158:167, 309:321] = (90, 160, 145)
    assert on_deck(deck)["shells"] and not on_deck(deck)["generator"]


def test_knows_which_stand_has_a_cannon():
    deck = np.full((360, 640, 3), (150, 165, 200), np.uint8)
    assert len(stands(deck)["stand"]) == 4 and not stands(deck)["cannon"]
    deck[205:225, 343:360] = (60, 75, 100)
    ((x, y),) = stands(deck)["cannon"]
    assert abs(x * 640 - 351) < 2 and abs(y * 360 - 200) < 2 and len(stands(deck)["stand"]) == 3


def test_takes_from_the_generator_rather_than_lifting_it(tmp_path):
    class Both(Deck):
        def grab(self, wait=None):
            frame = super().grab()
            label(frame.rgb, int(self.x) + 22, int(self.y), "right")
            label(frame.rgb, int(self.x) - 18, int(self.y), "left")
            return frame

    learner = make(tmp_path, Both())
    me = learner.sailors[0]
    me.tracker = MoveTracker(200 / 640, 170 / 360 - me.FEET + 0.05)
    for thing, command in (("shells", "interact"), ("generator", "pick_up")):
        idea = Try("use", thing, me.at, "k")
        assert learner._read_label(me, idea) and idea.command == command


def test_carries_the_cannon_across_and_shoots_the_crab(tmp_path):
    """The cannon points down, and the crab stands above the ship."""

    class Gun(Deck):
        gun, carried, manned, shots = 3, False, False, 0
        places = ((281, 143), (351, 143), (281, 211), (351, 211))
        was = frozenset()

        def near(self):
            spots = [(x, 152 if y < 177 else 200) for x, y in self.places]
            far = [math.hypot(self.x - x, self.y - y) for x, y in spots]
            return far.index(min(far)) if min(far) < 22 else None

        def grab(self, wait=None):
            rgb = BOARDS.copy()
            rgb[110:230, 150:490] = (203, 188, 184)
            rgb[20:30, 20:60] = rgb[20:60, 600:620] = 255
            rgb[60:84, 290:330] = (150, 108, 118)
            for i, (x, y) in enumerate(self.places):
                rgb[y - 14 : y + 14, x - 10 : x + 10] = (150, 165, 200)
                if i == self.gun and not self.carried:
                    top = y - 29 if y < 177 else y - 8  # over the water, on the upper side
                    rgb[top : top + 22, x - 10 : x + 10] = (60, 75, 100)
                    rgb[top - 5 : top - 1, x - 9 : x + 9] = (50, 160, 140)
            x, y = int(self.x), int(self.y)
            rgb[y - 12 : y + 12, x - 8 : x + 8] = (60, 160, 230)
            if self.near() is not None and not self.manned:
                label(rgb, x + 22, y, "right")
                if not self.carried and self.near() == self.gun:
                    label(rgb, x - 18, y, "left")
            return Frame(rgb, self.now)

        def apply(self, action):
            new, self.was = action.buttons - self.was, action.buttons
            here = self.near()
            if "carry_cannon" in new and here == self.gun:
                self.carried = True
            elif "interact" in new and here is not None:
                if self.carried:
                    self.gun, self.carried = here, False
                elif here == self.gun:
                    self.manned = True
            elif "drop" in new:
                self.manned = False
            elif self.manned and action.move != (0.0, 0.0):
                self.manned = False  # walking is stepping away
            elif "fire" in new and self.manned and self.gun < 2:
                self.shots += 1
            self.action = Action() if self.manned else action

        def release_all(self):
            self.was = frozenset()
            super().release_all()

    deck = Gun()
    deck.plank = None
    learner = make(tmp_path, deck)
    learner._labelled = learner._aboard = True
    me = learner.sailors[0]
    me.tracker = MoveTracker(deck.x / 640, deck.y / 360 - me.FEET)
    assert loaded(deck.grab().rgb, (351 / 640, 200 / 360))
    for _ in range(4):
        if target := learner._target():
            learner.shoot(me, *target)
    assert deck.gun in (0, 1) and deck.shots > 5 and not deck.manned


def test_knows_where_it_is_after_stepping_off_the_ship(tmp_path):
    """On deck the scrolling isn't counted, so it must not be used as a place on the island."""
    learner = make(tmp_path, Deck())
    learner.island.goal, learner._aboard = (48, 22), True
    me = learner.sailors[0]
    me.tracker = MoveTracker(0.5, 0.5)
    learner.stepped_off()
    assert me.tracker is None and me.before is None
    me.tracker = MoveTracker(0.5, 0.5)
    learner.place(me)
    assert learner.placed and math.dist(learner.cell(me), (48, 22)) <= 1


def test_heads_for_the_wheel_at_the_dock_before_the_model_answers(tmp_path):
    learner = make(tmp_path, Deck())
    learner._labelled = learner._aboard = learner._docked = True
    learner.sailors[0].tracker = MoveTracker(0.5, 0.5)
    learner.spotter.frame = None
    assert {idea.thing for idea in learner.ideas(learner.sailors[0])} == {"wheel"}


def test_sees_a_cannon_on_the_upper_side():
    deck = np.full((360, 640, 3), (120, 195, 205), np.uint8)
    deck[130:230, 150:490] = (203, 188, 184)
    at = (281 / 640, 152 / 360)
    assert not stands(deck)["cannon"] and not loaded(deck, at)
    deck[114:134, 276:286] = (60, 75, 100)
    assert len(stands(deck)["cannon"]) == 1 and not loaded(deck, at)
    deck[109:113, 266:296] = (50, 170, 140)
    assert loaded(deck, at)


def test_a_badly_damaged_ship_is_no_menu():
    rgb = np.full((360, 640, 3), 90, np.uint8)
    rgb[20:26, 20:30] = 255  # the ship is left of the marks, all of which are gone
    assert screen(rgb) != "game"
    rgb[20:60, 600:604] = 255
    assert screen(rgb) == "game"
    rgb[20:26, 20:30] = 90
    assert screen(rgb) == "unknown"


def test_a_plank_belongs_to_the_nearer_sailor(tmp_path):
    learner = make(tmp_path, Deck())
    learner._labelled = learner._aboard = True
    learner.sailors.append(copy.copy(learner.sailors[0]))
    near, far = learner.sailors
    far.name = "other"
    near.tracker, far.tracker = MoveTracker(0.5, 0.4), MoveTracker(0.54, 0.4)
    learner._loose = lambda: [Thing("plank", 0.5, 0.45)]
    learner._see_hands(far)
    assert far.held == "empty"
    learner._lay = []
    learner._see_hands(near)
    assert near.held == "plank"


def test_reads_the_short_label_at_a_cannon():
    deck = np.full((360, 640, 3), (120, 195, 205), np.uint8)
    deck[126:135, 366:375] = (245, 243, 215)
    deck[125:136, 375:388] = (208, 191, 176)
    deck[128:133, 377:387:4] = (120, 105, 95)
    assert [f.command for f in labels(deck, (0.56, 0.37))] == ["interact"]


def test_the_glow_of_a_damaged_ship_is_nobody():
    deck = np.full((360, 640, 3), (120, 195, 205), np.uint8)
    deck[205:235, 240:460] = (60, 45, 70)
    deck[205:235, 240:460:6] = (240, 50, 110)
    deck[206:226, 300:330] = (140, 100, 140)
    assert "green" not in sailors(deck)
    deck[110:130, 350:372] = (148, 120, 162)
    x, y = sailors(deck)["green"]
    assert abs(x * 640 - 361) < 8 and abs(y * 360 - 120) < 8


def test_harpoons_only_what_two_looks_agree_on(tmp_path, monkeypatch):
    learner = make(tmp_path, Deck())
    sea = np.full((360, 640, 3), (120, 180, 193), np.uint8)
    sea[95:105, 505:515] = (200, 250, 235)
    prey = Thing("tendril", 510 / 640, 100 / 360)

    learner.spotter = SimpleNamespace(looks=0, frame=None, things=[])

    def look(*things):
        learner.spotter.things, learner.spotter.frame = list(things), Frame(sea, 0.0)
        learner.spotter.looks += 1
        return learner._catch()

    assert look(prey) is None, "one look isn't enough"
    assert look(prey) == prey[1:]
    assert look(Thing("tendril", 0.4, 0.3)) is None, "nothing glitters there"
    assert look(prey) is None

    monkeypatch.setattr(fools_eyes, "stands", lambda *_: {"cannon": [(0.44, 0.42)], "stand": []})
    # It's caught if the glitter has gone once our own crosshair, which is as bright, is away.
    for caught in (True, False):
        learner = make(tmp_path / str(caught), Harpooned(caught))
        me, log = learner.sailors[0], []
        learner.log = log.append
        learner.lessons.counts = {"harpoon: both buttons": [50, 0]}
        learner._man = lambda *_: (0.44, 0.42)
        learner.harpoon(me, prey[1:])
        good, bad = learner.lessons.counts["harpoon: both buttons"]
        assert (good, bad) == ((54, 0) if caught else (50, 1)), log


class Harpooned(Deck):
    """A glittering thing in the water, a cannon, and the crosshair of whoever aims it."""

    def __init__(self, works):
        super().__init__()
        self.works, self.there, self.cross = works, True, (0.5, 0.03)

    def grab(self, wait=None):
        rgb = np.full((360, 640, 3), (120, 180, 193), np.uint8)
        rgb[20:30, 20:60] = rgb[20:60, 600:620] = 255
        for shown, (x, y) in ((self.there, (510, 100)), (True, self.cross)):
            if shown:
                x, y = (int(x), int(y)) if x > 1 else (int(x * 640), int(y * 360))
                rgb[max(0, y - 5) : y + 5, x - 5 : x + 5] = (200, 250, 235)
        return Frame(rgb, self.now)

    def apply(self, action):
        self.cross = action.point or self.cross
        if self.works and {"roll", "fire"} <= action.buttons:
            self.there = False


def test_undoes_the_light_of_strange_waters(monkeypatch):
    monkeypatch.setattr(fools_eyes, "_known_deck", None)
    sea = np.full((360, 640, 3), (60, 60, 20), np.uint8)
    sea[130:205, 195:440] = (149, 169, 100)  # the deck, which is pale gray in plain light
    assert ship_shift(sea) is None, "without the round plates it could be anything"
    sea = sea.copy()  # a picture is only looked at once
    for x, y in ((248, 177), (315, 177), (384, 177)):
        sea[y - 7 : y + 8, x - 11 : x + 12] = (93, 110, 67)
    assert ship_shift(sea.copy()) is None, "a ship has places for cannons"
    for x, y in fools_eyes.STANDS:
        sea[y - 8 : y + 9, x - 8 : x + 9] = (75, 125, 85)
    picture, strange = plain(sea)
    assert strange and np.abs(picture[160, 262].astype(int) - (190, 181, 182)).max() < 6
    assert ship_shift(sea) == (0, 0)
    assert sailors(sea) == {}, "the deck is green here, but it isn't the fish"
    sea = sea.copy()
    sea[140:156, 295:313] = (127, 198, 95)
    assert abs(sailors(sea)["green"][0] * 640 - 304) < 5
    assert on_deck(sea)["plank"] == on_deck(sea)["hole"] == []

    # What lives there: a frog on the deck and a big spider with a water lily on its back.
    assert fools_eyes.frogs(sea) == fools_eyes.spiders(sea) == []
    sea = sea.copy()
    light = np.array((149, 169, 100)) / (190, 181, 182)
    sea[165:175, 345:361] = np.array((155, 122, 72)) * light
    sea[60:76, 300:318] = np.array((150, 126, 152)) * light
    sea[76:100, 294:324] = np.array((108, 104, 62)) * light
    ((x, y),) = fools_eyes.frogs(sea)
    assert abs(x * 640 - 353) < 6 and abs(y * 360 - 170) < 6
    ((x, y),) = fools_eyes.spiders(sea)
    assert abs(x * 640 - 309) < 8 and abs(y * 360 - 105) < 10


def test_knows_the_sea_map():
    rgb = np.zeros((360, 640, 3), np.uint8)
    rgb[60:300, 80:560] = (222, 208, 190)
    rgb[20:30, 20:32] = rgb[20:60, 600:620] = 255
    assert screen(rgb) == "game"
    rgb[327:341, 19:33], rgb[327:341, 527:541] = (221, 70, 125), (110, 235, 203)
    assert screen(rgb) == "map"


def test_tries_other_ways_on_the_sea_map_until_one_works():
    """Here only holding the button for a second works."""

    class Map:
        now, since, sailing = 0.0, None, False

        def grab(self):
            rgb = np.zeros((360, 640, 3), np.uint8)
            if not self.sailing:
                rgb[60:300, 80:560] = (222, 208, 190)
                rgb[327:341, 19:33], rgb[327:341, 527:541] = (221, 70, 125), (110, 235, 203)
            return Frame(rgb, self.now)

        def apply(self, action):
            if "interact" in action.buttons:
                self.since = self.now
            elif self.since is not None:
                self.sailing, self.since = self.now - self.since > 1, None

        def sleep(self, seconds):
            self.now += seconds

    game, idle, log = Map(), Map(), []
    way = WayIn({"green": game, "blue": idle}, game.grab, game.sleep, log.append)
    way._way = 1
    for _ in range(2):
        assert not game.sailing
        way.step(screen(game.grab().rgb))
    assert game.sailing and way._way == 2, log


def test_finds_the_button_a_paused_game_waits_for(tmp_path):
    class Lesson(Deck):
        """Black bars above and below, and nothing moves until someone rolls."""

        learned = False

        def grab(self, wait=None):
            rgb = np.full((360, 640, 3), (60, 90, 40), np.uint8)
            if not self.learned:
                rgb[:40] = rgb[-40:] = 0
            return Frame(rgb, self.now)

        def apply(self, action):
            self.learned = self.learned or "roll" in action.buttons

    game = Lesson()
    learner = make(tmp_path, game)
    assert screen(game.grab().rgb) == "talk"
    for _ in range(6):
        if screen(game.grab().rgb) == "talk":
            learner.turn(learner.sailors[0])
    assert game.learned


def test_resumes_a_paused_game_and_nothing_else():
    pressed = []

    class Pad:
        def apply(self, action):
            pressed.append(action)

    rgb = np.zeros((360, 640, 3), np.uint8)
    rgb[26:29, 0:96] = 255
    assert screen(rgb) == "pause"
    way = WayIn({"green": Pad(), "blue": Pad()}, lambda: Frame(rgb, 0.0), lambda _: None, print)
    way.step("pause")
    assert not any(a.buttons for a in pressed), "Resume isn't chosen, so press nothing"
    assert pressed[0].move == (0.0, -1.0)
    rgb[[246, 258], 292:350] = 255
    way.step("pause")
    assert "interact" in pressed[-2].buttons


def test_gives_up_a_voyage_only_when_it_is_hopeless():
    class Pause:
        """Resume, Give Up and Return to Menu, one below the other."""

        line, chosen, looks, sure = 0, None, 0, False

        def grab(self):
            rgb = np.zeros((360, 640, 3), np.uint8)
            if self.chosen == 1:  # "Are you sure?" takes a while to be written
                self.looks += 1
                rgb[154:206, 186:453] = (238, 232, 215)
                if self.looks > 30:
                    rgb[199:212, 252:266] = (221, 70, 125)
                    rgb[199:212, 357:371] = (110, 235, 203)
                return Frame(rgb, 0.0)
            rgb[26:29, 0:96] = 255
            top = 246 + 20 * self.line
            rgb[[top, top + 12], 292:350] = 255
            return Frame(rgb, 0.0)

        def apply(self, action):
            if action.move[1]:
                self.line = max(0, self.line + int(action.move[1]))
            if "interact" in action.buttons:
                self.sure = self.looks > 30
                self.chosen = self.line

    for hopeless, line in ((False, 0), (True, 1)):
        game = Pause()
        way = WayIn({"green": game, "blue": Pause()}, game.grab, lambda _: None, print)
        way.hopeless = hopeless
        way.step("pause")
        assert game.chosen == line and not way.hopeless and game.sure == hopeless


def test_says_no_to_questions_it_did_not_ask():
    pressed = []

    class Pad:
        def apply(self, action):
            pressed.extend(action.buttons)

    rgb = np.zeros((360, 640, 3), np.uint8)
    rgb[154:206, 186:453] = (238, 232, 215)
    rgb[199:212, 252:266], rgb[199:212, 357:371] = (221, 70, 125), (110, 235, 203)
    assert screen(rgb) == "question"
    way = WayIn({"green": Pad(), "blue": Pad()}, lambda: Frame(rgb, 0.0), lambda _: None, print)
    way.step("question")
    assert pressed == ["drop"]


def test_does_not_take_the_ground_in_town_for_a_deck(monkeypatch):
    """It once did, remembered the ground's color as the deck's, and stayed "aboard" in town."""
    monkeypatch.setattr(fools_eyes, "_known_deck", None)
    town = np.full((360, 640, 3), (25, 30, 45), np.uint8)
    town[130:205, 195:440] = (65, 104, 119)
    for x, y in ((248, 177), (315, 177), (384, 177)):
        town[y - 7 : y + 8, x - 11 : x + 12] = (30, 45, 60)
    assert ship_shift(town) is None and fools_eyes._known_deck is None


def test_forgets_the_light_after_a_voyage(monkeypatch):
    monkeypatch.setattr(fools_eyes, "_known_deck", np.array((145.0, 166.0, 98.0)))
    fools_eyes.forget_light()
    assert fools_eyes._known_deck is None


def test_an_unknown_view_is_the_sea_only_after_sailing(tmp_path):
    for sailing, aboard in ((False, False), (True, True)):
        learner = make(tmp_path / str(sailing), Deck())
        learner.on_deck = lambda: False
        learner.views.locate = lambda *_, **__: None
        learner._aboard, learner._sailing, learner._docked = True, sailing, False
        learner.turn(learner.sailors[0])
        assert learner._aboard is aboard


def test_leaves_the_shop_and_learns_the_way_out(tmp_path):
    class Stall(Deck):
        """Only walking off to the left leads out."""

        left = 0.0

        def grab(self):
            frame = super().grab()
            if self.left < 1.0:
                for a, b in ((148, 233), (238, 318), (325, 405), (411, 493)):
                    frame.rgb[45:148, a:b] = (250, 243, 220)
            return frame

        def sleep(self, seconds):
            super().sleep(seconds)
            pushed = self.action and self.action.move[0] < -0.99 and self.left < 1.0
            self.left = self.left + seconds if pushed or self.left >= 1.0 else 0.0

    good = "leave the shop: the bridge on the left"
    for seed in range(4):
        stall = Stall()
        assert shop(stall.grab().rgb) and not shop(Deck().grab().rgb)
        learner = make(tmp_path, stall)
        learner.lessons.rng.seed(seed)
        for _ in range(12):
            if shop(stall.grab().rgb):
                learner.leave_shop()
        assert not shop(stall.grab().rgb)
    assert learner.lessons.counts[good][0] == 4


def swamp(down=0):
    """The ship in green waters, seen from a view that may lie lower than usual."""
    sea = np.full((360, 640, 3), (60, 65, 20), np.uint8)
    sea[130 + down : 205 + down, 195:440] = (145, 166, 98)
    for x, y in fools_eyes.PEDESTALS:
        sea[y - 7 + down : y + 8 + down, x - 11 : x + 12] = (70, 85, 50)
    for x, y in fools_eyes.STANDS:
        sea[y - 8 + down : y + 9 + down, x - 8 : x + 9] = (75, 125, 85)
    return sea


def test_finds_the_ship_when_the_view_lies_lower(monkeypatch):
    monkeypatch.setattr(fools_eyes, "_known_deck", None)
    assert ship_shift(swamp()) == (0, 0)
    low = swamp(64)
    dx, dy = ship_shift(low)
    assert abs(dx) <= 8 and abs(dy - 64) <= 8
    assert plain(low)[1], "or everything else on deck would go unseen"
    low = low.copy()
    low[171:180, 270:292] = (60, 170, 130)  # the lights of the upper cannon on the left
    assert fools_eyes.loaded(low, (281 / 640, 216 / 360), (0, 64))
    assert ship_shift(np.full((360, 640, 3), (60, 65, 20), np.uint8)) is None


def test_sees_what_flies_and_what_sits_on_lily_pads(monkeypatch):
    monkeypatch.setattr(fools_eyes, "_known_deck", None)
    sea = swamp()
    assert fools_eyes.flies(sea) == fools_eyes.red_frogs(sea) == []
    sea = sea.copy()
    sea[60:70, 300:316] = (100, 70, 35)
    sea[54:62, 292:302] = sea[54:62, 314:324] = (150, 165, 110)
    sea[290:304, 380:416] = (140, 45, 25)
    sea[288:292, 382:414] = (160, 170, 100)
    seen = fools_eyes.flies(sea)
    assert seen and all(abs(x * 640 - 308) < 22 and abs(y * 360 - 60) < 12 for x, y in seen)
    ((x, y),) = fools_eyes.red_frogs(sea)
    assert abs(x * 640 - 398) < 12 and abs(y * 360 - 297) < 10


def test_knows_when_the_wheel_waits():
    sea = swamp()
    assert not fools_eyes.wheel_waits(sea)
    sea[128:131, 464:468] = 255
    assert fools_eyes.wheel_waits(sea)


def test_does_not_take_a_beach_for_a_deck(monkeypatch):
    monkeypatch.setattr(fools_eyes, "_known_deck", None)
    beach = np.full((360, 640, 3), (90, 150, 165), np.uint8)
    beach[:250, 140:480] = (150, 125, 135)
    for x, y in fools_eyes.PEDESTALS:  # stones, where the plates would be
        beach[y - 7 : y + 8, x - 11 : x + 12] = (70, 70, 95)
    assert ship_shift(beach) is None and fools_eyes._known_deck is None


def test_a_false_boarding_does_not_move_the_ship_on_the_map(tmp_path):
    learner = make(tmp_path, Deck())
    learner.placed, learner.chart = True, learner.island
    learner._labelled = True
    learner.island.goal, learner._last_cell = (47, 22), (26, 24)
    learner.boarded()
    assert learner.island.goal == (47, 22), "we're at sea, so that isn't where the ship lies"
    learner._boarded, learner._docked = False, True
    learner.boarded()
    assert learner.island.goal == (26, 24)
    learner.stepped_off()
    assert learner.island.goal == (47, 22)


def test_the_gunner_keeps_to_one_enemy_and_gets_shells(tmp_path, monkeypatch):
    learner = make(tmp_path, Deck())
    learner._labelled = learner._aboard = True
    left, right, gun = (0.3, 0.2), (0.6, 0.2), (0.44, 0.42)
    looks = [0]

    def flies(rgb, shift=(0, 0)):
        looks[0] += 1
        return [left, right] if looks[0] % 2 else [right, left]

    for name, sees in (("flies", flies), ("red_frogs", lambda *_: []), ("spiders", lambda *_: [])):
        monkeypatch.setattr(fools_eyes, name, sees)
    monkeypatch.setattr(fools_eyes, "loaded", lambda *_: False)
    rgb = learner.feed.grab().rgb
    assert {learner._enemy(rgb, gun, near=(0.55, 0.2)) for _ in range(4)} == {right}

    monkeypatch.setattr(learner, "_quick", lambda rgb: [Thing("shells", 0.5, 0.5)])
    learner._foe_seen = learner.clock()
    assert learner._empty_gun() is None, "no cannon in sight"
    learner._gunner, learner._dry = learner.sailors[0], (gun, 0.0)
    assert learner._empty_gun() == (gun, (0.5, 0.5))


def test_known_waters_are_recognized_only_if_all_is_tinted(monkeypatch):
    monkeypatch.setattr(fools_eyes, "_known_deck", None)
    low = swamp(64)
    assert ship_shift(low) is not None, "these waters are known, wherever the view is"
    for known in (None, fools_eyes.GREEN_WATERS):
        monkeypatch.setattr(fools_eyes, "_known_deck", known)
        shop = low.copy()
        shop[..., 2] = 130  # laid out alike, but blue
        assert not plain(shop)[1] and ship_shift(shop) is None


def test_knows_the_first_player_as_someone_else():
    ship = np.full((360, 640, 3), (190, 181, 182), np.uint8)
    assert "green" not in sailors(ship)
    ship[135:145, 300:316] = (215, 110, 85)
    assert "green" not in sailors(ship), "only something red"
    ship[146:158, 302:314] = 250
    x, y = sailors(ship)["green"]
    assert abs(x * 640 - 308) < 6 and abs(y * 360 - 140) < 6


def test_puts_the_shells_down_when_loading_fails(tmp_path, monkeypatch):
    learner = make(tmp_path, Deck())
    pressed = []
    monkeypatch.setattr(learner, "press", lambda sailor, command, *_: pressed.append(command))
    monkeypatch.setattr(learner, "_do_there", lambda sailor, spot, *_: spot == "shells")
    assert not learner.reload(learner.sailors[0], "gun", "shells")
    assert pressed == ["drop"]


def test_does_not_learn_the_light_from_a_picture_that_fades_in(monkeypatch):
    monkeypatch.setattr(fools_eyes, "_known_deck", None)
    dark = (swamp() * 0.6).astype(np.uint8)
    ship_shift(dark)
    assert fools_eyes._known_deck is None
    ship_shift(swamp())
    assert tuple(fools_eyes._known_deck) == (145, 166, 98)


def test_makes_room_for_the_gunner_after_loading(tmp_path, monkeypatch):
    learner = make(tmp_path, Deck())
    walked = []
    monkeypatch.setattr(learner, "_do_there", lambda *_: True)
    monkeypatch.setattr(learner, "hold", lambda sailor, action, seconds: walked.append(action.move))
    learner._gunner = object()  # someone else
    assert learner.reload(learner.sailors[0], (0.44, 0.42), (0.5, 0.5))
    assert walked[-1][1] > 0, "away from the upper railing"
    assert learner.reload(learner.sailors[0], (0.44, 0.56), (0.5, 0.5))
    assert walked[-1][1] < 0


def test_whoever_is_at_the_cannon_uses_it_and_the_other_after_a_failure(tmp_path, monkeypatch):
    learner = make(tmp_path, Deck())
    here, there = SimpleNamespace(x=0.45, y=0.45), SimpleNamespace(x=0.75, y=0.5)
    near = SimpleNamespace(name="blue", tracker=here, at=(0.45, 0.45), held="empty")
    far = SimpleNamespace(name="green", tracker=there, at=(0.75, 0.5), held="empty")
    near.output = far.output = learner.sailors[0].output
    learner.sailors = [far, near]
    gun = (0.44, 0.42)
    assert learner._shooter(gun) is near
    monkeypatch.setattr(learner, "_man", lambda *_: None)
    learner.shoot(near, gun, (0.5, 0.1))
    assert learner._shooter(gun) is far
    learner._gunner = far
    assert learner._shooter(gun) is near, "the other one is busy"


def test_knows_itself_ashore_by_its_looks(tmp_path):
    town = np.full((360, 640, 3), (60, 90, 120), np.uint8)
    town[95:105, 400:416] = (215, 110, 85)
    assert fools_eyes.redhead(town) is None, "only something red"
    town[106:118, 402:414] = 250
    learner = make(tmp_path, Deck())
    me = learner.sailors[0]
    me.tracker = SimpleNamespace(x=0.1, y=0.9)
    learner._see_myself(me, town)
    assert me.tracker.x == 0.1, "it may be a stranger, as we never saw ourselves on deck"
    learner._red = 10
    learner._see_myself(me, town)
    assert abs(me.tracker.x * 640 - 408) < 8 and abs(me.tracker.y * 360 - 112) < 8


@pytest.mark.parametrize("tinted", [True, False])
def test_a_ball_is_no_reason_to_leave_the_cannon_to_the_flies(tmp_path, monkeypatch, tinted):
    learner = make(tmp_path, Deck())
    learner._labelled = learner._aboard = True
    monkeypatch.setattr(fools_eyes, "plain", lambda rgb: (rgb, tinted))
    monkeypatch.setattr(learner, "_ring", lambda *_: (0.5, 0.5))
    monkeypatch.setattr(learner, "_crab", lambda *_: None)
    monkeypatch.setattr(learner, "_know", lambda *_: None)
    me = learner.sailors[0]
    me.tracker = MoveTracker(200 / 640, 170 / 360)
    arrived = []
    monkeypatch.setattr(
        learner, "_man", lambda who, gun, _: arrived.append(learner.walk(who, gun, 0.05))
    )
    learner.shoot(me, (0.45, 170 / 360), (0.5, 0.1))
    assert arrived == [tinted]
    assert not learner._manning


def test_a_view_known_from_elsewhere_is_not_saved_again(tmp_path):
    rng = np.random.default_rng(5)
    world = np.zeros((720, 1440, 3), np.uint8)
    for _ in range(500):  # irregular, as a regular pattern looks alike in many places
        y, x, high, wide = rng.integers((0, 0, 10, 10), (700, 1420, 90, 90))
        world[y : y + high, x : x + wide] = rng.integers(0, 255, 3)
    views = Views(tmp_path / "views")
    assert views.add(world[0:360, 0:640], (0.0, 0.0)) is None
    assert views.add(world[0:360, 300:940], (-300 / 640, 0.0)) is None, "it fits the first"
    assert len(views.views) == 2
    known = views.add(world[0:360, 40:680], (2.0, 1.5))
    assert known and math.dist(known, (-40 / 640, 0.0)) < 0.03
    assert len(views.views) == 2 and len(list((tmp_path / "views").glob("*.npz"))) == 2


def test_the_red_edge_of_a_damaged_ship_is_still_the_game():
    dim = np.full((360, 640, 3), (60, 70, 20), np.uint8)
    dim[20:25, 600:606] = 250  # a bit of the purse, and the ship's mark is gone
    assert screen(dim) == "unknown"
    dim[:, :12] = dim[:, -12:] = dim[-12:] = (150, 25, 80)
    assert screen(dim) == "game"
    dim[20:25, 600:606] = 60
    assert screen(dim) != "game", "nothing left of the marks, so it's over"
