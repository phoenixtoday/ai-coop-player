"""Command line for the AI player 2."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

from .controls import Action, Bindings, press
from .outputs import KINDS, SafeOutput, make_output

PID_FILE = Path(tempfile.gettempdir()) / "coop-player.pid"


def _region(text: str) -> tuple[int, int, int, int]:
    parts = [int(p) for p in text.split(",")]
    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
        raise argparse.ArgumentTypeError("use left,top,width,height")
    return tuple(parts)


def _gamescope_is_running() -> bool:
    """True in SteamOS Gaming Mode, also when we were started over SSH."""
    for name in Path("/proc").glob("[0-9]*/comm"):
        try:
            if name.read_text(encoding="utf-8").startswith("gamescope"):
                return True
        except OSError:
            continue
    return False


def _capture(args):
    from .capture import FileCapture, ScreenCapture

    if getattr(args, "image", None):
        return FileCapture(args.image)
    kind = args.capture
    if kind == "auto":
        kind = "gamescope" if _gamescope_is_running() else "screen"
    if kind == "gamescope":
        from .camera import GamescopeCapture

        return GamescopeCapture()
    return ScreenCapture(args.region)


def _feed(args):
    from .feed import Feed

    feed = Feed(_capture(args))
    feed.grab(wait=5.0)  # say what's wrong now rather than later
    return feed


def _model(args, timeout: float = 8.0):
    from .brains.model import VisionModel

    return VisionModel(
        args.url, args.model, timeout, long_edge=args.size, allow_remote=args.allow_remote
    )


def _live(args, feed, briefing: str, timeout: float = 8.0):
    from .brains.live import LiveModel

    return LiveModel(feed, _model(args, timeout), briefing, frames=args.frames, gap=args.gap)


def _bindings(args) -> Bindings:
    if args.game == "practice":
        from .games.practice import BINDINGS

        return BINDINGS
    from .games.ship_of_fools import CONTROLS

    return Bindings.load(args.controls or CONTROLS)


def _output(args, bindings: Bindings):
    out = make_output(args.output, bindings, args.region)
    kind = "keyboard" if "Keyboard" in type(out).__name__ else "gamepad"
    if missing := bindings.missing(kind):
        out.close()
        raise SystemExit(
            f"The {kind} controls for {', '.join(missing)} aren't filled in yet. Copy them from "
            "the game's controls menu into src/coop_player/data/ship_of_fools_controls.json."
        )
    if not bindings.checked:
        print("Note: nobody has compared these controls with the game's own menu yet.")
    return out


def _game(args, bindings, feed):
    """The game's adapter and whoever gives the commands."""
    from .brains.live import ScriptedBrain

    scripted = args.brain == "scripted"
    if args.game == "practice":
        from .games.practice import PracticeAdapter

        live = None if scripted else _live(args, feed, PracticeAdapter.briefing)
        if args.eyes == "model" or live is None:
            return PracticeAdapter(live), live or ScriptedBrain(), live
        game = PracticeAdapter()  # its own eyes are quick, so the model only gives commands
        game.commander = live
        return game, live, live
    from .games.ship_of_fools import ShipOfFoolsAdapter
    from .layout import Layout

    if not args.layout:
        raise SystemExit("ship_of_fools needs --layout; see docs/SHIP_OF_FOOLS.md")
    live = _live(args, feed, ShipOfFoolsAdapter.briefing)
    game = ShipOfFoolsAdapter(Layout.load(args.layout), live, bindings)
    return game, ScriptedBrain() if scripted else live, live


def _countdown(seconds: int) -> None:
    for n in range(seconds, 0, -1):
        print(f"Switch to the game now. Starting in {n}...", flush=True)
        time.sleep(1)


def cmd_doctor(args) -> int:
    """Check what works on this computer, without pressing anything."""
    ok = True

    def check(name, fn):
        nonlocal ok
        try:
            print(f"  ok    {name}: {fn()}")
        except Exception as exc:
            ok = False
            print(f"  FAIL  {name}: {exc}")

    def screen():
        cap = _capture(args)
        cap.grab()
        t = time.perf_counter()
        frames = [cap.grab() for _ in range(10)]
        ms = (time.perf_counter() - t) * 100
        rgb = frames[-1].rgb
        if int(rgb.max()) - int(rgb.min()) < 3:
            raise RuntimeError(
                "the picture is blank; on a Mac, allow Screen Recording, and in Gaming Mode see "
                "'A black picture' in docs/STEAMOS.md"
            )
        return f"{type(cap).__name__}, {rgb.shape[1]}x{rgb.shape[0]}, {ms:.0f} ms a frame"

    def output(kind):
        out = make_output(kind, _bindings(args), args.region)
        out.close()
        if sys.platform == "darwin" and kind == "keyboard":
            import ctypes

            lib = ctypes.cdll.LoadLibrary(
                "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
            )
            lib.AXIsProcessTrusted.restype = ctypes.c_bool
            if not lib.AXIsProcessTrusted():
                raise RuntimeError("allow this terminal under Privacy & Security > Accessibility")
        return type(out).__name__

    def model():
        import numpy as np

        t = time.perf_counter()
        schema = {
            "type": "object",
            "properties": {"color": {"type": "string"}},
            "required": ["color"],
        }
        red = np.full((64, 64, 3), (220, 20, 20), np.uint8)
        prompt = 'What color is this? Answer as JSON: {"color": "..."}'
        color = str(_model(args, timeout=60).ask(prompt, [red], schema, 20).get("color", ""))
        if "red" not in color.lower():
            raise RuntimeError(f"the model called a red square {color!r}; does it take images?")
        return f"sees red as {color!r}, {time.perf_counter() - t:.1f} s including any loading"

    check("screen", screen)
    check("keyboard and mouse", lambda: output("keyboard"))
    check("controller", lambda: output("gamepad"))
    check("local model", model)
    return 0 if ok else 1


def cmd_press(args) -> int:
    """Prove that the game hears player 2: join, walk in a square, press interact."""
    bindings = _bindings(args)
    inner = _output(args, bindings)
    _countdown(args.delay)
    with SafeOutput(inner) as out:
        for action, seconds in [
            (press("interact"), 0.1), (Action(), 1.5),
            (Action((1, 0)), 0.5), (Action((0, 1)), 0.5),
            (Action((-1, 0)), 0.5), (Action((0, -1)), 0.5),
            (Action(), 0.3), (press("interact"), 0.1),
        ]:  # fmt: skip
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                out.apply(action)
                time.sleep(0.03)
    if hasattr(inner, "asked"):
        print(f"The game read the controller {inner.asked} times.")
    print("Done. Player 2 should have joined and walked in a square.")
    return 0


def _middle(values, digits: int = 2):
    values = sorted(values)
    return round(values[len(values) // 2], digits) if values else None


def cmd_feed(args) -> int:
    """Check the live video: save a few pictures, show the delay, and try the model on it."""
    from PIL import Image, ImageDraw

    from .games.ship_of_fools import ShipOfFoolsAdapter

    feed, folder = _feed(args), Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    ages, end = [], time.monotonic() + args.seconds
    while time.monotonic() < end:
        ages.append(time.monotonic() - feed.grab().t)
        time.sleep(0.02)
    clip = feed.clip(args.frames, args.gap)
    for i, frame in enumerate(clip):
        Image.fromarray(frame.rgb).save(folder / f"feed-{i}.png")
    height, width = clip[-1].rgb.shape[:2]
    print(f"Video: {width}x{height}, {feed.rate():.0f} pictures a second, ", end="")
    print(f"{_middle(ages, 3) * 1000:.0f} ms old when used. Saved {len(clip)} in {folder}.")
    if int(clip[-1].rgb.max()) - int(clip[-1].rgb.min()) < 3:
        print("The picture is blank. See 'A black picture' in docs/STEAMOS.md.")
        return 1
    if not args.ask:
        feed.close()
        return 0

    live = _live(args, feed, ShipOfFoolsAdapter.briefing, timeout=120)
    done, waiting = 0, time.monotonic() + 180  # the first answer includes loading the model
    while done < args.ask + 1 and not live.errors and time.monotonic() < waiting:
        time.sleep(0.02)
        if len(live.model.seconds) > done:
            done = len(live.model.seconds)
            note = " (loading, not counted)" if done == 1 else ""
            print(f"  {live.command.goal}, {live.delays[-1]:.2f} s after the picture{note}")
    frame = feed.grab()
    things = live.look(frame)
    live.close()
    feed.close()
    if live.errors:
        print(f"The model failed: {live.errors[0]}")
        return 1
    if done < 2:
        print("The model took too long to answer.")
        return 1
    img = Image.fromarray(frame.rgb)
    draw = ImageDraw.Draw(img)
    for thing in things:
        x, y = thing.x * width, thing.y * height
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], outline="red", width=2)
        draw.text((x + 8, y - 6), thing.kind, fill="red")
    img.save(folder / "seen.png")
    print(
        f"Model: a command {_middle(live.delays[1:])} s after the picture it's about, and ", end=""
    )
    print(f"everything it sees in {_middle(live.model.seconds[1:])} s.")
    print(f"It pointed at {len(things)} things. Check them in {folder}/seen.png.")
    return 0


def _typed(heard) -> None:
    """Passes on what's typed in this terminal."""

    def read():
        for line in sys.stdin:
            heard(line)

    threading.Thread(target=read, daemon=True).start()


class _Talk:
    """A companion with a way to hear and speak: typing, or a microphone and a voice."""

    def __init__(self, args, **about) -> None:
        from .companion.downloads import have_voice
        from .companion.memory import Memory
        from .companion.mind import Companion

        self.voice = self.ears = None
        if args.talk == "voice":
            if not have_voice():
                raise SystemExit(
                    "The voice isn't here yet. Get it with: coop-player download voice"
                )
            from .companion.voice import Ears, Voice

            self.voice = Voice()
        model = None if args.no_model else _model(args, timeout=20)
        if model:
            model.long_edge = 512  # a smaller picture is enough to talk about, and quicker
        listen = args.talk == "text" or args.always_listen
        self.mind = Companion(Memory(), self.say, model, always_listen=listen, **about)
        if self.voice:
            self.voice.finished = self.mind.spoke
        self.mind.greet()  # before listening, so an early answer comes after it
        self.mind.start()
        if self.voice:
            self.ears = Ears(self.heard, None if args.headset else self.voice)
            self.mind.partner_talking = lambda: self.ears.hearing
        else:
            _typed(self.mind.hear)

    def say(self, line: str) -> None:
        print(f"{self.mind.memory.name}: {line}", flush=True)
        if self.voice:
            self.voice.say(line)

    def heard(self, text: str) -> None:
        note = "" if self.mind.addressed(text) else "  (not for me)"
        print(f"I heard: {text}{note}", flush=True)
        self.mind.hear(text)

    def close(self) -> None:
        self.mind.close()
        if self.ears:
            self.ears.close()
        if self.voice:
            self.voice.close()


def cmd_talk(args) -> int:
    """Talk with your companion, without a game."""
    talk = _Talk(args)
    print("Ctrl+C ends the conversation.", flush=True)
    try:
        end = time.monotonic() + args.seconds if args.seconds else float("inf")
        while time.monotonic() < end:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    talk.close()
    for error in talk.mind.errors[:3]:
        print(f"Problem: {error}")
    return 0


def cmd_memory(args) -> int:
    """Show what your companion remembers, or make it forget."""
    from .companion.memory import Memory

    memory = Memory()
    if args.forget:
        memory.forget_everything()
        print("Everything is forgotten.")
        return 0
    print(f"{memory.path}\nIts name: {memory.name or 'none yet'}\n{memory.summary()}")
    return 0


def cmd_download(args) -> int:
    """Get the models: the voice, the vision model or both. They go into this project's folder."""
    from .companion.downloads import download

    download(args.what)
    return 0


def cmd_run(args) -> int:
    """Play as player 2."""
    from .agent import Agent

    bindings = _bindings(args)
    inner = _output(args, bindings)
    feed = _feed(args)
    game, brain, live = _game(args, bindings, feed)
    _countdown(args.delay)
    listener, over, talk = None, threading.Event(), None
    with SafeOutput(inner) as out:
        agent = Agent(game, brain, feed, out, log=print)
        for name in (signal.SIGINT, signal.SIGTERM):
            signal.signal(name, lambda *_: agent.stop.set())
        PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
        if args.talk != "off":
            talk = _Talk(args, game=game, feed=feed, live=live, agent=agent)
            agent.partner = talk.mind
        began = time.monotonic()
        try:
            from pynput import keyboard

            def on_press(key):
                if key == keyboard.Key.f12:
                    agent.stop.set()

            listener = keyboard.Listener(on_press=on_press)
            listener.start()
            print("Press F12 to stop.")
        except Exception:
            print("To stop: press Ctrl+C here, or run `coop-player stop`.")

        def report():
            while not over.wait(5):
                print(live.status(), flush=True)

        if live:
            threading.Thread(target=report, daemon=True).start()
        try:
            rep = agent.run(args.seconds)
        finally:
            over.set()
            PID_FILE.unlink(missing_ok=True)
            if listener:
                listener.stop()
            if live:
                live.close()
            if talk:
                talk.mind.memory.played(args.game, time.monotonic() - began)
                talk.close()
    ms = sorted(rep.tick_ms) or [0.0]
    summary = {
        "stopped": rep.stopped,
        "goals_done": sum(ok for *_, ok in rep.goals),
        "goals_failed": sum(not ok for *_, ok in rep.goals),
        "chosen_by": dict(rep.chosen_by),
        "pictures_per_second": round(feed.rate(), 1),
        "times_the_picture_stopped": rep.stalls,
        "reflex_ms_median": round(ms[len(ms) // 2], 1),
        "reflex_ms_p95": round(ms[int(len(ms) * 0.95)], 1),
    }
    if live:
        summary |= {
            "model_answers": len(live.model.seconds),
            "picture_to_command_s": _middle(live.delays),
            "picture_to_press_s": _middle(rep.seen_to_pressed),
            "full_answer_s": _middle(live.model.seconds),
            "model_errors": live.errors[:5],
        }
    feed.close()
    print(json.dumps(summary, indent=2))
    return 0 if rep.goals else 1


def cmd_learn(args) -> int:
    """Play both sailors without any help, keeping what works for next time."""
    from .companion.memory import default_path
    from .learner import Learner, Lessons, Spotter
    from .outputs.gamescope import GamescopeKeyboardMouse
    from .outputs.uinput import UInputGamepad

    args.game = "ship_of_fools"
    bindings, feed, stop = _bindings(args), _feed(args), threading.Event()
    lessons = Lessons()
    folder = default_path().parent / "learning" / time.strftime("%Y%m%d-%H%M%S")
    with (
        SafeOutput(GamescopeKeyboardMouse(bindings)) as green,
        SafeOutput(UInputGamepad(bindings, own_name=True)) as blue,
    ):
        time.sleep(3)  # the game needs a moment to notice a new controller
        for name in (signal.SIGINT, signal.SIGTERM):
            signal.signal(name, lambda *_: stop.set())
        PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
        print(f"Playing. To stop: `coop-player stop`. Notes go to {folder}", flush=True)
        spotter = Spotter(feed, _model(args, timeout=20))
        began = time.monotonic()  # so that the log fits the names of the film's pictures
        learner = Learner(
            feed, spotter, {"green": green, "blue": blue}, lessons, folder,
            log=lambda line: print(f"{time.monotonic() - began:7.1f} {line}", flush=True),
        )  # fmt: skip
        try:
            learner.run(args.seconds, stop.is_set)
        finally:
            spotter.stop.set()
            PID_FILE.unlink(missing_ok=True)
    feed.close()
    summary = {
        "tries": learner.done,
        "changed_something": learner.changed,
        "could_not_get_there": learner.no_way,
        "ships_lost": learner.lost,
        "seconds_from_start_to_ship": learner.island.seconds,
        "times_the_goal_moved_on": learner.progress,
        "looks": spotter.looks,
        "seconds_a_look": _middle(spotter.model.seconds),
        "errors": spotter.errors[:5],
        "lessons": lessons.words(),
    }
    print(json.dumps(summary, indent=2))
    return 0 if learner.done or learner.progress else 1


def cmd_stop(args) -> int:
    """Stop a running player from another terminal."""
    if args.camera:
        from .camera import stop_camera

        print("The camera is off." if stop_camera() else "The camera wasn't on.")
        return 0
    try:
        os.kill(int(PID_FILE.read_text(encoding="utf-8")), signal.SIGTERM)
    except (FileNotFoundError, ProcessLookupError):
        print("Nothing is running.")
        return 1
    print("Stopped.")
    return 0


def cmd_map(args) -> int:
    """Ask the model to point at the ship's stations, then save them for a person to check."""
    from PIL import Image, ImageDraw

    from .brains.live import point_at
    from .games.ship_of_fools import STATIONS, ShipOfFoolsAdapter

    frame = _capture(args).grab()
    found = point_at(_model(args, timeout=120), frame.rgb, STATIONS, ShipOfFoolsAdapter.briefing)
    img = Image.fromarray(frame.rgb)
    draw = ImageDraw.Draw(img)
    for s in found:
        x, y = s.x * img.width, s.y * img.height
        draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill="red")
        draw.text((x + 9, y - 6), s.kind, fill="red")
    img.save(args.out + ".png")
    things = [s._asdict() for s in found]
    Path(args.out + ".json").write_text(json.dumps(things, indent=2), encoding="utf-8")
    print(f"{len(found)} stations. Look at {args.out}.png, then write the layout file from it.")
    return 0


def cmd_record(args) -> int:
    """Save a screenshot every few seconds while you play, to train the detector."""
    from PIL import Image

    capture, folder = _capture(args), Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    _countdown(args.delay)
    first = len(list(folder.glob("*.png")))
    for i in range(args.count):
        Image.fromarray(capture.grab().rgb).save(folder / f"{first + i:05d}.png")
        time.sleep(args.every)
    print(f"Saved {args.count} screenshots in {folder}.")
    return 0


def cmd_practice(args) -> int:
    """Open the practice ship. You get the controller, or the arrow keys without one."""
    from .practice_window import play

    print(json.dumps(play(args.ai, args.seconds, args.log)))
    return 0


def main(argv: list[str] | None = None) -> int:
    from .brains.model import DEFAULT_MODEL, DEFAULT_URL

    p = argparse.ArgumentParser(prog="coop-player", description=__doc__)
    sub = p.add_subparsers(required=True)

    screen = argparse.ArgumentParser(add_help=False)
    screen.add_argument("--region", type=_region, help="left,top,width,height of the game window")
    screen.add_argument("--capture", choices=["auto", "screen", "gamescope"], default="auto")
    model = argparse.ArgumentParser(add_help=False)
    model.add_argument("--url", default=DEFAULT_URL, help="where the model runs")
    model.add_argument("--model", default=DEFAULT_MODEL)
    model.add_argument(
        "--size", type=int, default=768, help="longest side of the pictures, in pixels"
    )
    model.add_argument(
        "--allow-remote", action="store_true", help="let screenshots go to another computer"
    )
    clip = argparse.ArgumentParser(add_help=False)
    clip.add_argument("--frames", type=int, default=1, help="pictures in each clip for the model")
    clip.add_argument("--gap", type=float, default=0.25, help="seconds between those pictures")
    game = argparse.ArgumentParser(add_help=False)
    game.add_argument("--game", choices=["practice", "ship_of_fools"], default="practice")
    game.add_argument("--controls", help="controls file, instead of the built-in one")
    game.add_argument("--output", choices=KINDS, default="auto")
    talk = argparse.ArgumentParser(add_help=False)
    talk.add_argument(
        "--always-listen", action="store_true", help="answer everything, not only its name"
    )
    talk.add_argument(
        "--headset",
        action="store_true",
        help="you wear headphones, so it can listen while it speaks without hearing itself",
    )
    talk.add_argument(
        "--no-model", action="store_true", help="only names, memory and plain orders, no chat"
    )
    wait = argparse.ArgumentParser(add_help=False)
    wait.add_argument("--delay", type=int, default=5, help="seconds to switch to the game")
    image = argparse.ArgumentParser(add_help=False)
    image.add_argument("--image", help="use a saved screenshot")

    def add(name, fn, *parents):
        s = sub.add_parser(name, parents=list(parents), help=fn.__doc__, description=fn.__doc__)
        s.set_defaults(fn=fn)
        return s

    add("doctor", cmd_doctor, screen, model, game)
    s = add("feed", cmd_feed, screen, model, clip, image)
    s.add_argument("--seconds", type=float, default=3)
    s.add_argument("--ask", type=int, default=0, metavar="N", help="also ask the model N times")
    s.add_argument("--out", default="feed", help="folder for the pictures")
    add("press", cmd_press, screen, game, wait)
    s = add("run", cmd_run, screen, model, clip, game, wait, talk)
    s.add_argument("--talk", choices=["off", "text", "voice"], default="off")
    s.add_argument("--brain", choices=["model", "scripted"], default="model")
    s.add_argument(
        "--eyes",
        choices=["fast", "model"],
        default="fast",
        help="who finds things on the practice ship; other games have only the model for now",
    )
    s.add_argument("--layout", help="layout file of the ship's deck, for ship_of_fools")
    s.add_argument("--seconds", type=float, default=600)
    s = add("learn", cmd_learn, screen, model)
    s.add_argument("--controls", help="controls file, instead of the built-in one")
    s.add_argument("--seconds", type=float, default=600)
    s = add("talk", cmd_talk, model, talk)
    s.add_argument("--talk", choices=["text", "voice"], default="voice")
    s.add_argument("--seconds", type=float)
    s = add("memory", cmd_memory)
    s.add_argument("--forget", action="store_true", help="forget everything, names included")
    s = add("download", cmd_download)
    s.add_argument("what", nargs="?", choices=["voice", "vision", "all"], default="all")
    s = add("stop", cmd_stop)
    s.add_argument("--camera", action="store_true", help="the camera instead; close the game first")
    s = add("map", cmd_map, screen, model, image)
    s.add_argument("--out", default="deck")
    s = add("record", cmd_record, screen, wait)
    s.add_argument("--every", type=float, default=2.0)
    s.add_argument("--count", type=int, default=150)
    s.add_argument("--out", default="screenshots")
    s = add("practice", cmd_practice)
    s.add_argument("--ai", choices=["keyboard", "gamepad", "bridge"], default="keyboard")
    s.add_argument("--seconds", type=float)
    s.add_argument("--log")

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except RuntimeError as exc:
        raise SystemExit(f"Stopped: {exc}") from None


if __name__ == "__main__":
    sys.exit(main())
