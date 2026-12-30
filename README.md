# AI co-op player

An AI player 2 for local co-op games. It watches the game live, thinks on your own machine and
plays with an ordinary controller, or a keyboard and mouse. No game mods, no memory reading, no
cloud.

It also listens and talks. It picks its own name (or you do), does what you ask and remembers you
next time.

It runs on SteamOS (Steam Machine, Steam Deck) and macOS. The first game is **Ship of Fools**.
This is an early starter: the AI crews the built-in practice ship with the real models, and hasn't
been run against the real game yet.

## How it works

```
            ┌─ newest picture, 20 times a second ─> reflexes ────────> controller or keys ─> game
live video ─┤                                          ▲
            └─ newest, when ready ─> vision model ─────┤
                                  a command, then where things are
your voice ───> words ───> orders and chat ────────────┘ ───> its voice
```

- **Live video.** On SteamOS it comes straight from Gaming Mode, with no permission prompt.
  Pictures never queue up. Whoever is ready takes the newest, and an old picture is never used.
- **Vision model.** Qwen3.5-4B runs on the machine itself. It writes its command first, and
  that's used before the answer is finished. `--frames 3` shows it a short clip instead of one
  picture, which is slower.
- **Following.** What the model pointed at is tracked from picture to picture, so an answer that's
  a second late still leads to where the enemy is now.
- **Reflexes** walk, aim, fire and step aside for the partner. They never wait for the model. If
  it's slow, silent or wrong, plain rules carry on.
- **Finding itself:** it wiggles the stick at the start and sees which sailor moves with it.
- **Safety:** it can only press the game's own controls, and lets go of everything if the video
  stops, or if it stalls, crashes or is stopped. Pictures stay on this computer unless you add
  `--allow-remote`.

## Talk with it

```bash
.venv/bin/coop-player download voice             # once, about 130 MB
.venv/bin/coop-player talk                       # just talk, without a game
.venv/bin/coop-player run --talk voice           # talk while playing (or --talk text to type)
.venv/bin/coop-player memory                     # what it remembers; --forget wipes it
```

- **Its name.** It picks one and asks yours. "Your name is Captain Pickles" changes it.
- **Orders.** "Biscuit, load the left cannon", "fix the holes", "wait". These come before its own
  ideas, and it fetches what it needs first.
- **Chat.** Anything else goes to the vision model, which also sees the game.
- **Memory.** Names, games played and things you tell it, in one small file in your home folder:
  `~/.local/share/coop-player/memory.json`. "Remember that...", "forget about..." and "forget
  everything" work too.
- **Privacy.** Listening and speaking happen on this computer. Sound is never saved or sent.

Say its name, or answer within 15 seconds of it speaking. Otherwise it would answer the game's own
voices. Through speakers it can't listen while it speaks, or it would hear
itself. With headphones, add `--headset` and you can talk over it. English only for now.

## Set up

```bash
git clone https://github.com/phoenixtoday/ai-coop-player.git
cd ai-coop-player
bash setup.sh
```

Then see [docs/STEAMOS.md](docs/STEAMOS.md), [docs/MAC.md](docs/MAC.md) and
[docs/SHIP_OF_FOOLS.md](docs/SHIP_OF_FOOLS.md).

| | Controller | Keyboard and mouse |
| --- | --- | --- |
| SteamOS, Linux | Virtual Xbox controller | Virtual keyboard and mouse |
| macOS | For games in CrossOver or Wine (experimental) | Real key and mouse events |

## Add a game

Write an adapter in `src/coop_player/games/`: the controls, a `look` that turns a picture into
facts and sensible goals, and `skills` that turn a goal into moves. `practice.py` is the complete
example. The model's commands are listed in `brains/live.py`.

## License

Apache-2.0. The models are downloaded separately and have their own licenses: Qwen3.5 (Apache-2.0),
Moonshine and Silero VAD (MIT), and a Piper voice made from public domain recordings. The speech
package, sherpa-onnx, is Apache-2.0 and includes espeak-ng, which is GPL-3.0. Ship of Fools belongs to its owners. This project isn't affiliated with them and
contains none of the game's files.
