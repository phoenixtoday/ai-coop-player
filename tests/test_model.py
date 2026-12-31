"""The live feed, the model behind it and how its answers turn into commands."""

import json
import re
import time

import numpy as np
import pytest
from stand_in import StandIn, pictures

from coop_player.brains.live import LiveModel
from coop_player.brains.model import VisionModel, is_local, parse_json
from coop_player.capture import Frame
from coop_player.cli import main
from coop_player.feed import Feed, FeedStalled
from coop_player.games.base import Thing
from coop_player.games.practice import COLORS, PracticeShip
from coop_player.vision import Follower

QUIET = {"command": "wait", "holding": "unsure", "enemies": [], "boarders": [], "holes": []}


def picture(x, y=100, kind="enemy"):
    rgb = np.full((200, 400, 3), 90, np.uint8)
    rgb[y - 8 : y + 8, x - 8 : x + 8] = COLORS[kind]
    return rgb


class Moving:
    """A camera on an enemy that swims 40 pixels a second to the right."""

    def __init__(self):
        self.start, self.stuck = time.monotonic(), False

    def x(self, t):
        return 60 + 40 * (t - self.start)

    def grab(self):
        if self.stuck:
            raise RuntimeError("the game closed")
        t = time.monotonic()
        return Frame(picture(round(self.x(t))), t)


@pytest.fixture
def feed():
    feed = Feed(Moving(), fps=30, max_age=0.2)
    feed.grab(wait=2)
    yield feed
    feed.close()


def test_the_feed_gives_the_newest_picture_and_a_spaced_clip(feed):
    time.sleep(0.7)
    assert time.monotonic() - feed.grab().t < 0.1
    clip = feed.clip(3, 0.2)
    gaps = [b.t - a.t for a, b in zip(clip, clip[1:], strict=False)]
    assert len(clip) == 3 and all(0.17 < g < 0.32 for g in gaps)
    assert feed.age() < 0.1 and 10 < feed.rate() < 35


def test_the_feed_refuses_to_hand_out_an_old_picture(feed):
    feed.capture.stuck = True
    time.sleep(0.3)
    with pytest.raises(FeedStalled, match="the game closed"):
        feed.grab()


def test_a_slow_answer_is_used_early_and_followed_to_where_things_are_now(feed):
    with StandIn(first=0.3, full=0.8) as server:
        time.sleep(0.8)  # a full clip needs about half a second of pictures
        live = LiveModel(feed, VisionModel(server.url), "A game.", keep=5)
        while live.command is None:
            time.sleep(0.005)
        first = live.command
        assert first.goal == "fetch_ammo" and live.look(feed.grab()) == []  # still being written
        while not live.model.seconds:
            time.sleep(0.005)
        time.sleep(0.1)
        frame = feed.grab()
        seen = live.look(frame)
        live.close()
    assert 0.3 <= first.answered - first.seen < 0.6
    # The model saw the enemy 0.9 s ago. It has swum 36 pixels since, and we know.
    assert [t.kind for t in seen] == ["enemy"]
    assert abs(seen[0].x * 400 - feed.capture.x(frame.t)) < 8
    asked = server.requests[0]
    assert len(pictures(asked)) == 3 and asked["stream"]
    assert asked["chat_template_kwargs"] == {"enable_thinking": False}
    assert max(pictures(asked)[0].shape) <= 512


def test_always_asks_about_the_newest_picture(feed):
    with StandIn(first=0.2, full=0.2) as server:
        live = LiveModel(feed, VisionModel(server.url), "A game.")
        time.sleep(1.1)
        live.close()
    assert len(live.picture_age) >= 3 and max(live.picture_age) < 0.15  # nothing queued up


@pytest.mark.parametrize(
    "reply",
    ["no idea", "[1]", json.dumps(QUIET | {"command": "fly"}), json.dumps(QUIET | {"holes": [1]})],
)
def test_nonsense_becomes_an_error_and_nothing_else(reply):
    feed = Feed(Moving(), threaded=False)
    feed.grab()
    with StandIn(reply=reply) as server:
        live = LiveModel(feed, VisionModel(server.url), "A game.", start=False)
        assert live.think()
    assert live.errors and live.look(feed.grab()) == []
    assert live.command is None or live.command.goal == "wait"


def test_a_server_that_is_not_running_is_an_error_not_a_crash():
    feed = Feed(Moving(), threaded=False)
    feed.grab()
    live = LiveModel(feed, VisionModel("http://127.0.0.1:9/v1", timeout=1), "", start=False)
    assert live.think() and live.errors and live.command is None


def test_a_follower_says_when_it_lost_the_thing():
    follower = Follower(Frame(picture(100), 0.0), Thing("enemy", 0.25, 0.5))
    follower.update(Frame(picture(110), 0.1))
    assert abs(follower.thing.x * 400 - 110) < 3
    for i in range(10):
        follower.update(Frame(np.full((200, 400, 3), 90, np.uint8), 0.2 + i))
    assert follower.lost


def test_pictures_stay_on_this_computer():
    with pytest.raises(ValueError):
        VisionModel("https://api.example.com/v1")
    assert is_local("http://[::1]:80/v1") and is_local("http://127.0.0.1:1/v1")
    assert not is_local("http://localhost.example.com/v1")
    assert not is_local("http://192.168.1.5:1234/v1")
    VisionModel("http://192.168.1.5:1234/v1", allow_remote=True)


def test_parse_json_skips_thinking_and_fences():
    assert parse_json('<think>{"goal": "x"}</think>```json\n{"goal": "y"}\n```') == {"goal": "y"}


def test_feed_and_map_commands(tmp_path, capsys):
    from PIL import Image

    shot = tmp_path / "shot.png"
    Image.fromarray(PracticeShip().render()).save(shot)
    with StandIn(first=0.1, full=0.2) as server:
        args = ["--url", server.url, "--image", str(shot)]
        out = str(tmp_path / "feed")
        assert main(["feed", *args, "--out", out, "--seconds", "0.7", "--ask", "2"]) == 0
        said = capsys.readouterr().out
        assert "Video: 600x360" in said
        assert 0.1 <= float(re.search(r"a command ([\d.]+) s", said)[1]) < 0.6
        assert len(list((tmp_path / "feed").glob("*.png"))) == 2  # the picture and seen.png
        server.reply = json.dumps({"things": [{"kind": "ammo", "x": 500, "y": 100}]})
        assert main(["map", *args, "--out", str(tmp_path / "deck")]) == 0
    assert json.loads((tmp_path / "deck.json").read_text()) == [
        {"kind": "ammo", "x": 0.5, "y": 0.1}
    ]
    assert (tmp_path / "deck.png").exists()
