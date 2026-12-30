"""The whole agent on the practice ship: pixels in, player 2 actions out, on a fake clock."""

import pytest
from helpers import Sim, SimulatedModel

from coop_player.agent import Agent
from coop_player.brains.live import ScriptedBrain
from coop_player.controls import IDLE, Action
from coop_player.feed import FeedStalled
from coop_player.games.practice import CREW, HEIGHT, WIDTH, PracticeAdapter
from coop_player.outputs import SafeOutput


def pacing(t):
    """A partner who keeps walking up and down through the shared space."""
    return Action((0.0, 1.0 if int(t / 0.9) % 2 else -1.0))


@pytest.mark.parametrize("human", [lambda t: IDLE, pacing])
def test_finds_its_own_sailor_and_not_the_partner(human):
    sim = Sim(human)
    with SafeOutput(sim.out, timeout=60) as out:
        me = Agent(
            PracticeAdapter(), ScriptedBrain(), sim.feed, out, clock=sim.clock, sleep=sim.sleep
        ).find_myself()
    mine = sim.game.crew[1]
    assert abs(me.x * WIDTH - mine.x) < 0.8 and abs(me.y * HEIGHT - mine.y) < 0.5
    assert max(abs(a - b) for a, b in zip(me.color, CREW[1], strict=True)) < 25


def test_does_not_guess_when_input_goes_nowhere():
    sim = Sim(pacing)
    sim.out.apply = lambda action: None  # the game isn't listening
    rep = sim.play(ScriptedBrain(), 5)
    assert rep.stopped == "couldn't tell which character is mine"
    assert rep.goals == []


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("human", [lambda t: IDLE, pacing])
def test_keeps_the_ship_afloat(human, seed):
    sim = Sim(human, seed)
    sim.play(ScriptedBrain(), 45)
    did = sim.game.score[1]
    assert did.sunk >= 2 and did.swatted >= 2 and did.loaded >= 2 and did.repaired >= 2
    assert not sim.game.lost
    assert sim.out.current == IDLE  # nothing left held down


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_ship_sinks_when_nobody_helps(seed):
    sim = Sim(seed=seed)
    sim.sleep(50)
    assert sim.game.lost


def test_walks_around_a_partner_who_blocks_the_way():
    sim = Sim()
    sim.game.crew[0].x, sim.game.crew[0].y = 9.5, 2.5  # parked in front of a right cannon
    sim.play(ScriptedBrain(), 30)
    assert sim.game.score[1].loaded >= 2


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_slow_model_can_be_the_eyes_and_give_the_commands(seed):
    sim = Sim(pacing, seed)
    rep = sim.play(SimulatedModel(sim), 36)
    did = sim.game.score[1]
    assert did.sunk >= 2 and did.loaded >= 2 and did.repaired >= 1 and not sim.game.lost
    assert rep.chosen_by["model"] >= 3
    # Commands come 0.6 s after the picture. Some then wait for the last job to end.
    assert 0.6 <= sorted(rep.seen_to_pressed)[len(rep.seen_to_pressed) // 2] < 2.5


@pytest.mark.parametrize("first", [0.1, 99], ids=["bad advice", "no answer"])
def test_keeps_playing_when_the_model_is_no_help(first):
    sim = Sim()
    model = SimulatedModel(sim, first, full=0.8, choose=lambda prompt, seen: "wait")
    sim.play(model, 36)
    did = sim.game.score[1]
    assert did.sunk >= 2 and did.loaded >= 2 and not sim.game.lost


def test_notices_when_it_holds_something_it_forgot():
    sim = Sim()
    sim.game.crew[1].held = "plank"  # with full hands, hitting does nothing
    sim.game.foes, sim.game._next_foe = [], 99
    sim.game._next_boarder = 0.5
    sim.play(SimulatedModel(sim, choose=lambda prompt, seen: "swat"), 14)
    assert sim.game.score[1].swatted >= 1


def test_lets_go_of_everything_when_the_picture_stops():
    sim = Sim()
    real, held = sim.grab, []

    def grab():
        if 10 < sim.t < 14:
            sim.sleep(0.05)
            held.append(sim.out.current)
            raise FeedStalled("the picture has stopped")
        return real()

    sim.grab = grab
    rep = sim.play(ScriptedBrain(), 25)
    assert rep.stalls == 1 and set(held[1:]) == {IDLE}
    assert rep.stopped == "time is up" and any(ok for *_, ok in rep.goals)
