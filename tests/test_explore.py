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


def pier_game(folder, seed):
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
        if int(island.now) >= eyes.looks:
            eyes.look()

    learner = Learner(
        island, eyes, {"green": island}, Lessons(folder / "l.json", random.Random(seed)),
        log=said.append, clock=lambda: island.now, sleep=sleep,
    )  # fmt: skip
    learner.on_deck = lambda: island.arrived is not None
    learner.new_game()
    learner.run(300, stop=lambda: learner._aboard)
    assert island.arrived is not None
    assert not any("walking to a ship" in line for line in said)
    return any("walking to a pier" in line for line in said), learner.lessons.counts


def test_walks_to_a_landmark_seen_twice(tmp_path):
    went = 0
    for seed in range(6):  # now and then it gets there by luck, before a second look
        walked, counts = pier_game(tmp_path / str(seed), seed)
        went += walked
        if walked:
            good, bad = counts["walk to pier"]
            assert good > bad
    assert went >= 4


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


class Two(Island):
    """Both sailors have to fit in the picture, so one who stays behind holds the other back."""

    def __init__(self):
        super().__init__()
        self.mate = Mate(self)

    def sleep(self, seconds):
        was, mate_was = (self.x, self.y), (self.mate.x, self.mate.y)
        now = self.now
        super().sleep(seconds)
        self.now = now
        if self.mate.action:
            dx, dy = (v * 140 * seconds for v in self.mate.action.move)
            if not self.rock(self.mate.x + dx, self.mate.y):
                self.mate.x += dx
            if not self.rock(self.mate.x, self.mate.y + dy):
                self.mate.y += dy
        if abs(self.x - self.mate.x) > 580 or abs(self.y - self.mate.y) > 300:
            (self.x, self.y), (self.mate.x, self.mate.y) = was, mate_was
        self.now += seconds

    def grab(self, wait=None):
        x, y = (self.x + self.mate.x) / 2, (self.y + self.mate.y) / 2
        left, top = int(x) - 320, int(y) - 180
        rgb = GROUND[top : top + 360, left : left + 640].copy()
        for one, color in ((self.mate, (255, 200, 220)), (self, (60, 200, 255))):
            u, v = int(one.x) - left, int(one.y) - top
            rgb[max(0, v - 12) : v + 12, max(0, u - 8) : u + 8] = color
        rgb[20:30, 20:60] = rgb[20:60, 600:620] = 255
        return Frame(rgb, self.now)


class Mate:
    def __init__(self, island):
        self.island, self.action, self.x, self.y = island, None, 860.0, 640.0

    def apply(self, action):
        self.action = action

    def release_all(self):
        self.action = None


def test_the_other_sailor_comes_along(tmp_path):
    world = Two()
    learner = Learner(
        world, Blind(), {"green": world, "blue": world.mate},
        Lessons(tmp_path / "l.json", random.Random(1)), tmp_path / "pictures",
        log=lambda _: None, clock=lambda: world.now, sleep=world.sleep,
    )  # fmt: skip
    learner.on_deck = lambda: False
    learner.new_game()
    learner.run(40, stop=lambda: world.x > 1480)
    assert np.hypot(world.x - world.mate.x, world.y - world.mate.y) < 330
    assert world.mate.x > 1000
    assert list((tmp_path / "pictures").glob("ashore-*.jpg"))


def test_prefers_ground_it_has_never_seen():
    chart = Chart()
    chart.walked = {(x, 0) for x in range(-1, 12)}
    chart.walls = {(x, y) for x in range(-2, 11) for y in (-1, 1)}
    near, far = (
        chart.route((0, 0), None, (-1, 0), worth=w)[-1] for w in (None, lambda c: 4.0 * c[0])
    )
    assert near == (-2, 0) and far[0] >= 11


def test_remembers_where_a_landmark_led_to_nothing(tmp_path):
    atlas = Atlas(tmp_path / "maps.json")
    atlas.chart("island").duds.append(("ship", (5, 5)))
    atlas.save()
    chart = Atlas(tmp_path / "maps.json").chart("island")
    chart.sight("ship", (6, 5))
    assert not chart.sights
    chart.sight("ship", (20, 5))
    chart.sight("pier", (6, 5))
    assert len(chart.sights) == 2


def test_a_few_mistakes_do_not_shut_it_in():
    chart = Chart()
    chart.walked = {(x, 0) for x in range(8)}
    for x, y in ((1, 0), (1, 1), (1, -1), (0, 1), (0, -1), (-1, 0), (-1, 1), (-1, -1)):
        chart.bump((x, y))
    route = chart.route((0, 0), (7, 0), (1, 0))
    assert route[-1] == (7, 0)
    chart.passed(route[0])
    assert route[0] not in chart.walls


def test_notices_going_in_circles(tmp_path):
    island = Island()
    learner = Learner(
        island, Blind(), {"green": island}, Lessons(tmp_path / "l.json", random.Random(1)),
        log=lambda _: None, clock=lambda: island.now, sleep=island.sleep,
    )  # fmt: skip
    me = learner.sailors[0]
    me.tracker = MoveTracker(0.5, 0.5)
    learner.chart.walked = {(x, 6) for x in range(40)}
    assert not learner._in_circles(me)
    island.now += 41
    assert learner._in_circles(me) and learner._wander and me.tracker is None
