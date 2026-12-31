"""The companion's side of the conversation: names, orders, memory, chat and remarks.

Names and plain orders are understood by simple rules, so they work at once and without a model.
Everything else goes to the same local model that watches the game. What the model may do is
limited: say something, remember something, or pick an order from the game's fixed list.
"""

from __future__ import annotations

import queue
import random
import re
import threading
import time
from collections import deque
from difflib import SequenceMatcher

from ..brains.model import ERRORS
from .memory import LONGEST_FACT, Memory

# Each of these was recognized 9 times out of 9 in three voices. "Pepper" was only 4 of 9.
NAMES = ["Biscuit", "Captain Noodle", "Maverick", "Ziggy", "Jasper", "Rocket", "Ginger"]
TITLES = {"captain", "doctor", "mister", "player", "first", "sailor"}  # too common on their own
LISTENING = 15.0  # after it speaks, you can answer for this long without saying its name
REST, SAME_REST = 6.0, 20.0  # seconds between remarks, and before repeating one

RENAME = re.compile(
    r"\b(?:your (?:new )?name(?: is|'s)(?: now)?|call yourself|rename yourself(?: to)?|"
    r"change your name to|(?:i'll|i will|i want to|i'm going to|let me|can i) call you)\s+(.+)",
    re.I,
)
PARTNER = re.compile(r"\b(?:my name is|my name's|call me)\s+(.+)", re.I)
JUST_A_NAME = re.compile(
    r"^(?:(?:hi|hey|hello)[,. ]+)?(?:i'm|i am|it's|it is|name is|name's)\s+(.+)", re.I
)
NOT_NAMES = set(
    "a an the not very so really too good great nice cool funny silly weird bad stupid cute "
    "terrible awesome when if later back what something anything".split()
)
FORGET_ALL = re.compile(r"\bforget (?:everything|all of it|me)\b", re.I)
FORGET = re.compile(r"\bforget (?:about |that )(.+)", re.I)
REMEMBER = re.compile(r"\b(?:remember|don't forget) that (.+)", re.I)
RECALL = re.compile(r"\bwhat (?:do|can) you (?:remember|know about me)\b", re.I)
QUIET = re.compile(r"\b(?:be quiet|shut up|stop talking|shush)\b", re.I)
TALK = re.compile(r"\byou can (?:talk|speak)\b|\bstart talking\b", re.I)
YES = re.compile(r"^\W*(?:yes|yeah|yep|sure|do it)\b", re.I)

PROMPT = """You are {name}, an AI who plays co-op games as player 2, next to your partner on the \
sofa. You're friendly, playful and brief. You're an AI and never claim to be human.
{game}
What you remember:
{memory}

The conversation so far:
{history}
{partner} just said: "{text}"

Answer as JSON. "say" is what you say out loud, in one or two short sentences. Talk about the \
picture only if there is one, and only about what you can see. "order" is what your partner told \
you to do in the game, or "none". "remember" lists lasting facts about your partner worth knowing \
next time, such as likes or habits, each a short sentence, usually none."""


def clean_name(text: str) -> str:
    """The name at the start of what was said, or nothing if it isn't one."""
    text = re.split(r"[.,!?;]|\b(?:and|but|from now|please|okay|ok|now|instead)\b", text)[0]
    words = re.sub(r"[^\w' -]", "", text).split()
    if not words or len(words) > 3 or words[0].lower() in NOT_NAMES:
        return ""
    return " ".join(w[:1].upper() + w[1:] for w in words)[:24]


def mentions(name: str, text: str) -> bool:
    """Is the name in there, allowing for a speech recognizer that spells it differently?"""
    words, parts = re.findall(r"\w+", text.lower()), re.findall(r"\w+", name.lower())
    if not parts:
        return False
    wanted = [parts] + [[p] for p in parts if len(p) >= 5 and p not in TITLES]
    for want in wanted:
        for i in range(len(words) - len(want) + 1):
            heard = "".join(words[i : i + len(want)])
            if SequenceMatcher(None, heard, "".join(want)).ratio() >= 0.75:
                return True
    return False


class Companion:
    """`say` speaks or prints a line. `model` may be None: then only the rules answer."""

    def __init__(self, memory: Memory, say, model=None, *, game=None, feed=None, live=None,
                 agent=None, always_listen=False, clock=time.monotonic) -> None:  # fmt: skip
        self.memory, self._say, self.model = memory, say, model
        self.game, self.feed, self.live, self.agent = game, feed, live, agent
        self.always_listen, self.clock = always_listen, clock
        self.quiet = False
        self.partner_talking = lambda: False  # the ears replace this
        self._chatting = False  # was our last line part of a conversation, or just a remark?
        self.errors: list[str] = []
        self.history: deque[tuple[str, str]] = deque(maxlen=12)
        self._heard: queue.Queue[str | None] = queue.Queue()
        self._open_until = float("-inf")
        self._asking = ""  # what our own last question was about: "name", "forget" or nothing
        self._scene, self._noticed = "", set()
        self._remarked: dict[str, float] = {}
        self._last_remark = float("-inf")

    # Talking -----------------------------------------------------------------------------

    def say(self, line: str) -> None:
        self.history.append((self.memory.name or "You", line))
        self._chatting = True
        self._open_until = self.clock() + LISTENING
        self._say(line)

    def spoke(self) -> None:
        """Our voice just finished a line. The time to answer starts now, not when it began."""
        if self._chatting:
            self._open_until = self.clock() + LISTENING

    def greet(self) -> None:
        m = self.memory
        if not m.name:
            m.rename(random.choice(NAMES))
            self._asking = "name"
            self.say(
                f"Hi! I'm your player two, and I'm an AI. I'll go by {m.name}, unless you'd "
                "rather call me something else. What's your name?"
            )
            return
        who = f", {m.partner}" if m.partner else ""
        self.say(random.choice([f"Hey{who}! {m.name} here, ready to go.", f"Welcome back{who}!"]))

    def addressed(self, text: str) -> bool:
        """Was that for us? Otherwise the game's own voices would get answers too."""
        return (
            self.always_listen
            or self.clock() < self._open_until
            or mentions(self.memory.name, text)
            or mentions("player two", text.replace("2", "two"))
        )

    def hear(self, text: str) -> None:
        """Something was said or typed. Answered in the background, one at a time."""
        if text.strip() and self.addressed(text):
            self._heard.put(text.strip())

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while (text := self._heard.get()) is not None:
            try:
                self.answer(text)
            except Exception as exc:  # a slip in conversation must never end the game
                self.errors.append(f"{type(exc).__name__}: {exc}")

    def close(self) -> None:
        self._heard.put(None)

    def answer(self, text: str) -> None:
        reply = self._by_rule(text)
        if reply is None:
            reply = self._by_model(text)
        self.history.append((self.memory.partner or "Partner", text))
        if reply and not self.quiet:
            self.say(reply)

    def _by_rule(self, text: str) -> str | None:
        m, asking = self.memory, self._asking
        self._asking = ""
        if asking == "forget":
            if YES.search(text):
                m.forget_everything()
                m.rename(random.choice(NAMES))
                self.history.clear()
                return f"All gone. Nice to meet you! I'm {m.name}."
            return "Okay, I'll keep my memories."
        replies = []
        if (found := RENAME.search(text)) and (name := clean_name(found[1])):
            m.rename(name)
            replies.append(f"I like it. I'm {name} now.")
        found = PARTNER.search(text) or (asking == "name" and JUST_A_NAME.search(text))
        if not found and asking == "name" and len(text.split()) <= 2:
            found = re.match(r"\W*(.+)", text)  # a bare "Sam."
        if found and (name := clean_name(found[1])):
            m.meet(name)
            replies.append(f"Nice to meet you, {name}!")
        if replies:
            return " ".join(replies)
        if TALK.search(text):
            self.quiet = False
            return "I'm back!"
        if QUIET.search(text):
            self.quiet = True  # it still listens and plays
            return ""
        if FORGET_ALL.search(text):
            self._asking = "forget"
            return "Forget everything, even our names? Say yes if you're sure."
        if found := FORGET.search(text):
            gone = m.forget(found[1].strip(" .!?"))
            return "Forgotten." if gone else "I didn't have anything about that."
        if found := REMEMBER.search(text):
            m.remember(f"Your partner said: {found[1].strip()}")
            return "Got it, I'll remember."
        if RECALL.search(text):
            known = [f"you're {m.partner}"] if m.partner else []
            known += [f.removeprefix("Your partner said: ").strip(". ") for f in m.facts[-3:]]
            return "I remember this: " + "; ".join(known) + "." if known else "Nothing yet!"
        if self.agent and self.game and (order := self.game.understand(text)):
            self.agent.ask(order)
            return random.choice(["On it!", "Sure!", "Okay, going!"])
        return None

    def _by_model(self, text: str) -> str:
        if self.model is None:
            return "I heard you, but the part of me that chats isn't running."
        m = self.memory
        orders = ["none", *(self.game.orders if self.agent and self.game else [])]
        schema = {
            "type": "object",
            "properties": {
                "say": {"type": "string", "maxLength": 240},
                "order": {"type": "string", "enum": orders},
                "remember": {
                    "type": "array",
                    "items": {"type": "string", "maxLength": LONGEST_FACT},
                    "maxItems": 2,
                },
            },
            "required": ["say", "order", "remember"],
            "additionalProperties": False,
        }
        pictures = []
        if self.feed:
            try:
                pictures = [self.feed.grab().rgb]
            except RuntimeError:
                pass  # no fresh picture; we can still talk
        game = "You aren't in a game right now."
        if self.game:
            game = f"{self.game.briefing} The picture shows it now.\n{self._scene}"
        prompt = PROMPT.format(
            name=m.name or "player two",
            game=game,
            memory=m.summary(),
            history="\n".join(f"{who}: {line}" for who, line in self.history) or "(just started)",
            partner=m.partner or "Your partner",
            text=text,
        )
        if self.live:
            self.live.hold.set()  # one model does both, so the person goes first
        try:
            said = self.model.ask(prompt, pictures, schema, 200, temperature=0.7)
            say, order, facts = str(said["say"]), said["order"], list(said["remember"])
        except ERRORS as exc:
            self.errors.append(f"{type(exc).__name__}: {exc}")
            return "Sorry, I lost my train of thought."
        finally:
            if self.live:
                self.live.hold.clear()
        for fact in facts:
            if not re.search(r"\bname is\b|\bis called\b", str(fact)):  # we have those already
                m.remember(str(fact))
        if order != "none" and order in orders:
            self.agent.ask(order)
        return say

    # Reacting to the game ----------------------------------------------------------------

    def notice(self, view) -> None:
        """Called on every tick, so it only compares and never waits."""
        self._scene = self.game.describe(view)
        now, remarks = self.clock(), self.game.remarks(view)
        for key in remarks.keys() - self._noticed:
            self.remark(key, remarks[key], now)
        self._noticed = set(remarks)

    def remark(self, key: str, lines: list[str], now: float) -> None:
        rested = now - self._last_remark > REST
        if self.partner_talking():  # we can't hear while we speak, so never cut in
            return
        if self.quiet or not rested or now - self._remarked.get(key, float("-inf")) < SAME_REST:
            return
        self._last_remark = self._remarked[key] = now
        window = self._open_until
        self.say(random.choice(lines))
        # A remark isn't a question, so it doesn't start a conversation.
        self._open_until, self._chatting = window, window > now

    def order_ended(self, order: str, ok: bool) -> None:
        if not ok:
            self.remark(
                f"failed {order}",
                ["I couldn't do that one. Maybe it's done already?"],
                self.clock(),
            )
