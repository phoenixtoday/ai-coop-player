"""Finding the way on ground that scrolls, on a made-up island."""

import random

import numpy as np

from coop_player.capture import Frame
from coop_player.explore import Atlas, Chart, MoveTracker, scrolled
from coop_player.games.base import Thing
from coop_player.learner import Learner, Lessons

GROUND = np.random.default_rng(5).integers(60, 160, (75, 150, 3), np.uint8)
GROUND = GROUND.repeat(16, 0).repeat(16, 1)  # 1200 x 2400 pixels


class Island:
    """The view follows the sailor. A rock blocks the straight way to where the story goes on."""

    GOAL = (1500, 600)

    def __init__(self):
        self.now, self.action, self.talk_until = 0.0, None, -1.0
        self.x, self.y, self.arrived = 1000.0, 600.0, None

    def apply(self, action):
        self.action = action

    def release_all(self):
        self.action = None

    def rock(self, x, y):
        return 1180 < x < 1230 and 480 < y < 680 or not (700 < x < 1650 and 350 < y < 850)

    def sleep(self, seconds):
        for _ in range(4):
            if self.action:
                dx, dy = (v * 140 * seconds / 4 for v in self.action.move)
                if not self.rock(self.x + dx, self.y):
                    self.x += dx
                if not self.rock(self.x, self.y + dy):
                    self.y += dy
        self.now += seconds
        if self.arrived is None and np.hypot(self.x - self.GOAL[0], self.y - self.GOAL[1]) < 45:
            self.arrived, self.talk_until = self.now, self.now + 3

    def grab(self, wait=None):
        left, top = int(self.x) - 320, int(self.y) - 180
        rgb = GROUND[top : top + 360, left : left + 640].copy()
        rgb[168:192, 312:328] = (60, 200, 255)
        rgb[20:30, 20:60] = rgb[20:60, 600:620] = 255
        if self.arrived is not None and self.now < self.arrived + 0.8:
            rgb[:] = 0  # the game fades before it talks
        elif self.now < self.talk_until:
            rgb[:42] = rgb[-42:] = 0
        return Frame(rgb, self.now)


class Blind:
    looks, things, frame = 0, [], None


def play(tmp_path, seed, start=(1000.0, 600.0)):
    island = Island()
    island.x, island.y = start
    learner = Learner(
        island, Blind(), {"green": island}, Lessons(tmp_path / "l.json", random.Random(seed)),
        log=lambda _: None, clock=lambda: island.now, sleep=island.sleep,
    )  # fmt: skip
    learner.on_deck = lambda: island.arrived is not None
    learner.new_game()
    learner.run(300, stop=lambda: learner._aboard)
    return island, learner


def test_measures_scrolling():
    a, b = GROUND[300:660, 500:1140], GROUND[280:640, 560:1200]
    assert scrolled(a, b) == (-60, 20)
    assert scrolled(a, a) == (0, 0)
    assert scrolled(a, np.random.default_rng(1).integers(0, 255, a.shape, np.uint8)) is None


def test_knows_where_it_is_while_the_view_scrolls():
    island = Island()
    tracker = MoveTracker(0.5, 0.5)
    tracker.update(island.grab().rgb)
    from coop_player.controls import Action

    island.apply(Action((1.0, 0.0)))
    for _ in range(12):
        island.sleep(0.08)
        tracker.update(island.grab().rgb)
    walked = (tracker.x - tracker.scroll[0] - 0.5) * 640
    assert abs(walked - (island.x - 1000)) < 12 and abs(tracker.x - 0.5) < 0.03


def test_finds_the_way_and_goes_straight_there_next_time(tmp_path):
    first, learner = play(tmp_path, 1)
    assert first.arrived is not None, "never found where the story goes on"
    assert learner.progress == 1
    second, _ = play(tmp_path, 2)
    assert second.arrived is not None and second.arrived < max(12, 0.7 * first.arrived)
    assert len(Atlas(tmp_path / "ship_of_fools_maps.json").chart("island").seconds) == 2
    # Dropped somewhere else on the same island, it knows the place and still goes there.
    third, learner = play(tmp_path, 3, start=(900.0, 720.0))
    assert learner.placed and third.arrived is not None and third.arrived < 25


def test_goes_round_a_wall():
    chart = Chart()
    chart.walls = {(1, y) for y in range(-2, 2)}
    route = chart.route((0, 0), (3, 0), (1, 0))
    assert route[-1] == (3, 0) and not chart.walls & set(route)


def test_walks_to_a_landmark_seen_twice(tmp_path):
    """Eyes that see the pier, and once something that isn't there."""
    island = Island()

    class Eyes:
        looks, kinds, frame = 0, (), None

        @property
        def things(self):
            return [] if self.frame is None else self.found

        def look(self):
            self.frame, self.looks = island.grab(), self.looks + 1
            x = 0.5 + (island.GOAL[0] - island.x) / 640
            y = 0.5 + (island.GOAL[1] - island.y) / 360
            self.found = [Thing("pier", x, y)] if 0 < x < 1 and 0 < y < 1 else []
            if self.looks == 1:
                self.found = [Thing("ship", 0.1, 0.5)]

    eyes, said = Eyes(), []

    def sleep(seconds):
        island.sleep(seconds)
        if int(island.now / 3) >= eyes.looks:
            eyes.look()

    learner = Learner(
        island, eyes, {"green": island}, Lessons(tmp_path / "l.json", random.Random(1)),
        log=said.append, clock=lambda: island.now, sleep=sleep,
    )  # fmt: skip
    learner.on_deck = lambda: island.arrived is not None
    learner.new_game()
    learner.run(300, stop=lambda: learner._aboard)
    assert any("walking to a pier" in line for line in said)
    assert not any("walking to a ship" in line for line in said)
    assert island.arrived is not None and learner.lessons.counts["walk to pier"][0] == 1


def test_the_map_holds_after_losing_itself(tmp_path):
    from coop_player.controls import Action

    island = Island()
    learner = Learner(
        island, Blind(), {"green": island}, Lessons(tmp_path / "l.json"),
        log=lambda _: None, clock=lambda: island.now, sleep=island.sleep,
    )  # fmt: skip
    me = learner.sailors[0]
    assert learner.find(me)
    first = learner.cell(me)[0]
    start = island.x
    for _ in range(3):
        for _ in range(8):
            island.apply(Action((-1.0, 0.0)))
            island.sleep(0.08)
            me.tracker.update(island.grab().rgb)
        island.release_all()
        me.tracker = None
        assert learner.find(me)
    assert abs(learner.cell(me)[0] - first - (island.x - start) / 28.8) <= 1.2
