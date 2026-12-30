from stand_in import see, sensible

from coop_player.agent import Agent
from coop_player.brains.live import LiveModel
from coop_player.capture import Frame
from coop_player.controls import IDLE
from coop_player.feed import Feed
from coop_player.games.practice import PracticeAdapter, PracticeShip
from coop_player.outputs import RecordingOutput, SafeOutput


class Sim:
    """Runs the practice ship on a simulated clock and plays the person's part."""

    def __init__(self, human=lambda t: IDLE, seed=1):
        self.game, self.out, self.t, self.human = PracticeShip(seed), RecordingOutput(), 0.0, human
        self.feed = Feed(self, threaded=False, clock=self.clock)
        self.live = None

    def clock(self):
        return self.t

    def sleep(self, seconds):
        for _ in range(max(1, round(seconds / 0.0125))):
            self.game.step([self.human(self.t), self.out.current], 0.0125)
            self.t += 0.0125
        if self.live:
            self.live.step()

    def grab(self):
        return Frame(self.game.render(), self.t)

    def play(self, brain, seconds):
        self.live = brain if isinstance(brain, SimulatedModel) else None
        with SafeOutput(self.out, timeout=60) as out:
            agent = Agent(
                PracticeAdapter(self.live), brain, self.feed, out,
                clock=self.clock, sleep=self.sleep,
            )  # fmt: skip
            return agent.run(seconds)


class SimulatedModel(LiveModel):
    """A model that sees the practice ship well, but answers late by the simulated clock."""

    def __init__(self, sim, first=0.6, full=1.2, choose=sensible):
        super().__init__(sim.feed, None, "", start=False)
        self.first, self.full, self.choose, self.clip = first, full, choose, None

    def step(self):
        now = self.feed.clock()
        if self.clip is None:
            self.clip = self.next_clip()
            if self.clip is None:
                return
            seen = see(self.clip[-1].rgb)
            goal = self.choose(self.prompt(self.clip), seen)
            self.began, self.said = now, {"command": goal, "holding": "unsure", **seen}
        if self.command is None or self.command.seen < self.clip[-1].t:
            if now >= self.began + self.first:
                self.order(self.clip, self.said["command"], self.said["holding"])
        if now >= self.began + self.full:
            self.learn(self.clip, self.said)
            self.clip = None
