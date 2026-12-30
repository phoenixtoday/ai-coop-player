"""Names, memory, conversation, spoken orders and the real voice and ears."""

import json

import numpy as np
import pytest
from helpers import Sim, SimulatedModel
from stand_in import StandIn, pictures

from coop_player.agent import Agent
from coop_player.brains.live import ScriptedBrain
from coop_player.brains.model import VisionModel
from coop_player.companion.downloads import File, fetch, have_voice
from coop_player.companion.memory import Memory
from coop_player.companion.mind import NAMES, Companion, mentions
from coop_player.games.practice import PracticeAdapter
from coop_player.outputs import SafeOutput


@pytest.fixture
def memory(tmp_path):
    return Memory(tmp_path / "memory.json")


@pytest.fixture
def said():
    return []


def test_names_itself_asks_yours_and_can_be_renamed(memory, said):
    mind = Companion(memory, said.append)
    mind.greet()
    assert memory.name in NAMES and memory.name in said[0] and "AI" in said[0]
    mind.answer("Name is Sam.")  # the recognizer lost the first word
    assert memory.partner == "Sam"
    mind.answer("I'll call you captain pickles from now on.")
    assert memory.name == "Captain Pickles" and "Captain Pickles" in said[-1]
    again = Companion(Memory(memory.path), said.append)  # the next session
    again.greet()
    assert again.memory.name == "Captain Pickles"
    assert "Sam" in said[-1]


@pytest.mark.parametrize("text", ["Your name is so funny.", "What is your name?", "Call me later."])
def test_does_not_mistake_chatter_for_a_name(memory, said, text):
    memory.rename("Biscuit")
    Companion(memory, said.append).answer(text)
    assert (memory.name, memory.partner) == ("Biscuit", "")


def test_remembers_and_forgets_when_told(memory, said):
    memory.rename("Biscuit")
    mind = Companion(memory, said.append)
    mind.answer("Remember that I like the left cannon.")
    mind.answer("What do you remember?")
    assert "left cannon" in said[-1] and "left cannon" in Memory(memory.path).summary()
    mind.answer("Forget about the left cannon")
    assert memory.facts == []
    mind.answer("Forget everything")
    assert memory.path.exists()  # it asks first
    mind.answer("no")
    assert memory.name == "Biscuit"
    memory.remember("Your partner likes tea.")
    mind.answer("Forget everything")
    mind.answer("Yes")
    assert memory.facts == [] and memory.partner == ""


def test_a_damaged_memory_is_kept_aside(tmp_path):
    path = tmp_path / "memory.json"
    path.write_text("{oops")
    assert Memory(path).facts == []
    assert path.with_suffix(".damaged").read_text() == "{oops"


def test_only_answers_when_spoken_to(memory, said):
    now = [0.0]
    memory.rename("Biscuit")
    mind = Companion(memory, said.append, clock=lambda: now[0])
    assert not mind.addressed("Prepare to be boarded!")  # the game's own voices
    assert mind.addressed("Hey biscuits, how are you?") and mind.addressed("Player 2, help!")
    mind.say("How are you?")
    assert mind.addressed("Fine.")
    now[0] = 16.0
    assert not mind.addressed("Fine.")
    assert mentions("Captain Noodle", "noodle, load it")
    assert not mentions("Captain Noodle", "The sea is rough, captain.")
    assert not mentions("Pip", "pull up")


def test_the_time_to_answer_starts_when_it_stops_speaking_and_it_never_cuts_in(memory, said):
    now = [0.0]
    memory.rename("Biscuit")
    mind = Companion(memory, said.append, clock=lambda: now[0])
    mind.say("A very long story.")
    now[0] = 20.0
    mind.spoke()
    now[0] = 34.0
    assert mind.addressed("Fine.")
    now[0] = 60.0
    mind.remark("leak", ["We're leaking!"], now[0])
    mind.spoke()
    assert len(said) == 2 and not mind.addressed("Fine.")  # a remark isn't a question
    now[0] = 90.0
    mind.partner_talking = lambda: True
    mind.remark("leak", ["We're leaking!"], now[0])
    assert len(said) == 2


def test_chat_goes_to_the_model_with_the_picture_and_the_memory(memory, said):
    reply = {"say": "Looks stormy!", "order": "repair", "remember": ["Your partner likes storms."]}
    memory.rename("Biscuit")
    memory.meet("Sam")
    sim, asked = Sim(), []

    class Ears:
        ask = staticmethod(asked.append)

    with StandIn(reply=json.dumps(reply)) as server:
        mind = Companion(
            memory, said.append, VisionModel(server.url),
            game=PracticeAdapter(), feed=sim.feed, agent=Ears,
        )  # fmt: skip
        mind.answer("How does the sea look to you?")
    request = server.requests[0]
    assert said == ["Looks stormy!"] and asked == ["repair"]
    assert memory.facts == ["Your partner likes storms."]
    assert len(pictures(request)) == 1
    prompt = request["messages"][0]["content"][-1]["text"]
    assert "Sam" in prompt and "Biscuit" in prompt


def test_a_model_that_is_not_running_or_breaks_the_rules_does_no_harm(memory, said):
    memory.rename("Biscuit")
    Companion(memory, said.append).answer("How are you?")
    Companion(memory, said.append, VisionModel("http://127.0.0.1:9/v1", timeout=1)).answer("Hi")
    bad = json.dumps({"say": "Ha", "order": "delete everything", "remember": []})
    with StandIn(reply=bad) as server:
        Companion(memory, said.append, VisionModel(server.url)).answer("Hi")
    assert len(said) == 3 and memory.facts == []


@pytest.mark.parametrize(
    "text, order",
    [
        ("Biscuit, load the left cannon.", "load_left"),
        ("Can you reload the right one please?", "load_right"),
        ("Shoot them!", "shoot"),
        ("Could you deal with the monsters on the left?", "shoot_left"),
        ("fix the holes", "repair"),
        ("grab some wood", "fetch_plank"),
        ("Wait, stay there.", "wait"),
        ("Why did you shoot left?", None),
        ("Don't shoot!", None),
        ("I'll load the left one.", None),
        ("Nice weather today.", None),
    ],
)
def test_understands_plain_orders(text, order):
    assert PracticeAdapter().understand(text) == order


def play_with_order(memory, order, seconds=16, brain=None):
    """Plays the practice ship, with one order after 6 seconds. Returns the goals after it."""
    sim, said, log = Sim(), [], []
    game = PracticeAdapter(brain(sim) if brain else None)
    mind = Companion(memory, said.append, game=game, clock=sim.clock)
    with SafeOutput(sim.out, timeout=60) as out:
        agent = Agent(game, game.eyes if brain else ScriptedBrain(), sim.feed, out, clock=sim.clock,
                      sleep=sim.sleep, log=lambda s: log.append((sim.t, s)))  # fmt: skip
        sim.live = game.eyes if brain else None
        agent.partner = mind
        mind.agent = agent
        real, asked = mind.notice, []

        def notice(view):
            real(view)
            if sim.t > 6 and not asked:
                asked.append(sim.t)
                mind.answer(order)

        mind.notice = notice
        rep = agent.run(seconds)
    return sim, rep, said, [s for t, s in log if asked and t >= asked[0]]


@pytest.mark.parametrize("brain", [None, SimulatedModel], ids=["rules", "model"])
def test_a_spoken_order_is_carried_out_first(memory, brain):
    memory.rename("Biscuit")
    sim, rep, said, log = play_with_order(memory, "Load the right cannon", brain=brain)
    assert rep.chosen_by["partner"] >= 1
    done = [g for g, who, ok in rep.goals if who == "partner" and ok]
    assert done[-1] == "load_right"
    assert not any("couldn't" in s for s in said)


def test_says_so_when_an_order_can_not_be_done(memory):
    memory.rename("Biscuit")
    sim, rep, said, log = play_with_order(memory, "repair it", seconds=30)
    fixed = sim.game.score[1].repaired > 0
    assert fixed or any("couldn't" in s for s in said)


def test_reacts_to_the_game_without_nagging(memory):
    memory.rename("Biscuit")
    sim, rep, said, log = play_with_order(memory, "be quiet", seconds=5)  # ends before the order
    assert len(said) <= 1
    sim, rep, said, log = play_with_order(memory, "you can talk", seconds=45)
    assert 1 <= len(said) <= 9 and not sim.game.lost


def test_a_download_that_is_not_what_we_expected_is_thrown_away(tmp_path):
    source = tmp_path / "source"
    source.write_text("not a model")
    with pytest.raises(RuntimeError, match="isn't the file"):
        fetch(File(source.as_uri(), "0" * 64, "model", 1), tmp_path / "models")
    assert list((tmp_path / "models").iterdir()) == []


@pytest.mark.skipif(not have_voice(), reason="needs `coop-player download voice`")
def test_it_hears_what_its_own_voice_says():
    from coop_player.companion.voice import BLOCK, RATE, Ears, Voice

    lines = {
        "Biscuit, load the left cannon.": "load_left",
        "Shoot the enemies on the right!": "shoot_right",
        "Please repair the ship now.": "repair",
        "Biscuit, get some more ammo.": "fetch_ammo",
    }
    tape = [np.zeros(RATE, np.float32)]

    def record(sound, rate):
        at = np.arange(0, len(sound) / rate, 1 / RATE)
        tape.append(np.interp(at, np.arange(len(sound)) / rate, sound).astype(np.float32))
        tape.append(np.zeros(RATE, np.float32))

    voice = Voice(play=record, steady=True)
    for line in lines:
        voice.say(line)
    voice.close(20)
    sound = np.concatenate(tape)
    blocks = [sound[i : i + BLOCK] for i in range(0, len(sound) - BLOCK, BLOCK)]

    heard = []
    ears = Ears(heard.append, source=lambda: iter(blocks))
    ears._thread.join(20)
    understood = [PracticeAdapter().understand(text) for text in heard]
    # One may be misheard: this tests the path, not the recognizer.
    assert ears.error == "" and len(set(understood) & set(lines.values())) >= 3, heard
    assert any(mentions("Biscuit", text) for text in heard), heard

    class Speaking:
        speaking = True

    heard.clear()
    Ears(heard.append, Speaking(), source=lambda: iter(blocks))._thread.join(20)
    assert heard == []  # it never answers itself
