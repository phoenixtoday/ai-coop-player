# Handoff notes

## What the owner asked for

An open source AI companion that sends controller or keyboard signals as player 2 in desktop co-op
games. Their choices so far, newest first:

- The AI must play by itself, using the vision model and some helper code, and learn and improve.
  **Don't steer the game by hand.** It plays both sailors for now (December 30, 2026).
- It must listen and speak, react like a real player, name itself or be renamed, and remember.
- The Steam Machine must stream live video to the vision model, so the model can give commands.
- The Steam Machine is the machine to play and test on. They also have a Steam Deck, which may not
  be fast enough. The Mac is for writing code.
- SteamOS and Mac first. The target game is Ship of Fools. Support both controller and keyboard.
- Embedded AI, running on the player's machine, with good vision.

The owner said yes to a public GitHub repository on December 29, 2026:
`phoenixtoday/ai-coop-player`. **Ask before installing anything on their system or changing a system
setting.** Keep screenshots of the game out of the repository.

PLAN.md has the full plan and the reasons.

## State

On the owner's Mac (Python 3.14): the quick tests pass, `doctor` can make the
keyboard and controller outputs, and the practice window opens. With the real Qwen3.5-4B, on a live
practice ship in memory, the AI kept the ship afloat for 45 seconds, chatted, remembered a name and
carried out orders. Speech was tested with synthetic voices fed straight to the recognizer.
The whole `run` command also worked with the real practice window, voice and controller bridge, but
with the window's own pictures, because Terminal had no Screen Recording permission. The ship still
sank before the end of those runs, so play needs work.
**Not tried yet:** screen capture with that permission, a real microphone, a real person's voice.

Works, tested on Linux only (Python 3.13):

- **The live path, end to end:** a PipeWire video stream named `gamescope`, the camera, clips to a
  model over HTTP, and its commands back out through a virtual controller that a simulated game
  reads. The model there is a stand-in that finds practice-ship colors, and the stream is an
  imitation of gamescope's.
- The agent on the practice ship with a model that answers 1.2 seconds late, gives bad advice or
  never answers. The ship sinks within 50 seconds without it.
- A real window, real screen capture, real keys and a real mouse, with the plain rules.
- The virtual controller and keyboard for SteamOS: the numbers match the kernel's headers, and the
  events are right. No real device has been made, because the test machine had no `/dev/uinput`.
- The Mac controller bridge: the C code answers correctly when built for Linux with stand-in
  headers. It builds for Windows but hasn't been loaded by Wine.

**On the real Steam Machine with the real game** (December 30, 2026, Desktop Mode, game started with
`gamescope -f -- %command%`):

- Video is 640x360, 20 pictures a second, about 30 ms old. A command comes 1.3 s after the picture.
  Finding everything on the deck (`point_at`) takes about 5 s.
- `coop-player learn` plays both sailors: Todd by `outputs/gamescope.py` (keys only the game gets),
  Hink by a controller with its own name, because Proton hides Xbox ones. **It has finished the
  whole tutorial once** (December 31, 2026), over several runs of the program in one game: walk to
  the ship (51 to 89 s, no clear trend), sail, mend the hole, beat the crab, place the generator,
  load the cannon, shoot, harpoon the tendril. One finish is not a rate. After it the game saves
  and puts both in the harbor town, where a cook sells ship upgrades for tendrils. In its first try
  there the AI found the ship in 78 s, set sail to the Forgotten Waters and opened the sea map.
- **It keeps playing by itself now:** town, ship, sea map, battle, and after a loss back to town.
  It has not won a battle in the Forgotten Waters yet. The first was lost within half a minute of
  meeting the enemy, a later one after about a minute.
- Those waters tint everything green. `fools_eyes.plain` undoes that, going by the deck, and
  remembers the light when the deck is too crowded to recognize. The enemies there: big spiders with
  a water lily on their back (`spiders`), which shoot and climb aboard, and brown frogs (`frogs`).
  Also flies (`flies`) and red frogs on lily pads (`red_frogs`). A totem with a beam has no eyes.
- In some battles the view lies 56 pixels lower for the whole fight. `_tinted_shift` finds the ship
  there. Always pass the shift on: whatever forgot to was blind in those fights.
- Broken boards there are dark brown, and nothing sees them yet. No planks lie about on deck, so
  mending needs planks from elsewhere. Shooting matters more.
- A cannon holds 8 shots, gone in 4 s, and seems to freeze its aim when empty. So Hink's main job is
  to keep the manned one loaded. Hands that stay full after a failed try can't take shells.
- A small white arrow over the wheel (`wheel_waits`) means that nothing is left to do but sail on.
- In town, a press next to someone can swap the first player for that character. `sailors` knows
  Todd and a white one with red hair, both as "green".
- Test new eyes on the `ashore-*.jpg` pictures as well. The beach, the town and the cook's shop have
  each been taken for the ship once, and the AI then stood there for up to half an hour.
- `plain` once took the ground in town for a deck and remembered its color, so the AI spent half an
  hour "aboard" in the cook's shop. Now the deck may not be bluer than it is red, and the light is
  forgotten after each voyage. If waters with blue light come up, that rule needs another look.
- The cook's shop hides sailors behind its price cards. `leave_shop` tries the ways out and learns
  which works. The steps below worked the first time they were tried.
- Roles there: Todd shoots, Hink reloads, swats frogs and mends. "0 hits" in the log means little,
  because `struck` knows only how the crab flashes; damage numbers did show on film.
- Sea map: a neighbor is chosen already. A press by Todd alone often did nothing until Hink held A.
- The game can stop to teach something ("Roll"). `_wake` goes through the buttons. Once the lesson
  came while Todd was knocked over, and no button helped, so the AI gives up such a voyage as a last
  resort. It never answers Yes to a question it didn't bring up itself.
- The pause menu shows the controller's buttons. Rolling is on a shoulder button, not yet seen to
  work for Hink.
- How the crab fight goes: three rounds of hitting it on deck, then it stands off the ship and
  throws glowing balls. The ball lands 3.6 to 3.9 s after its ring shows. A swing held for a second
  and let go **before it lands** sends it back; three hits end the fight. Over all runs up to then,
  swings in time hit 16 of 42, late ones 3 of 114. So everything is dropped for a ring, and the
  landing is timed from when the ring first showed (`_ring_since`).
- "Shoot it": carry the cannon to a stand on the crab's side, press "Use", aim with the mouse only
  (walking keys step off). One sailor stays at the gun in a thread of his own while the other
  reloads and answers balls. Code that loops over `self.sailors` in a fight should use `self.crew`.
- Harpoon: man the cannon, hold the right mouse button and click the left. The harpoons are used up.
- What's logged isn't always what happened. Checks have been fooled by splashes, by the glow of a
  damaged hull and by our own crosshair. Look at the `film` folder of a run before believing a
  result. Only the last few films are kept.
- A ship lost in the tutorial starts it over. Later it only leads back to town.
- `games/fools_eyes.py` sees the sailors, crab, holes, planks, ring and ball by color, in
  milliseconds. The model takes about 6 s a look on deck, too slow for a fight.
- What's logged isn't always what happened: "HIT THE CRAB" misses some real hits, and earlier checks
  counted splashes. Look at the `film` folder of a run before believing a result.
- The model finds things well if asked in plain words ("black broken gap in the deck", not "hole").
  It can't judge whether a try worked: it said yes 18 of 18 times while nothing moved.
- The ship lies sideways, with cannon places along the top and bottom. `games/ship.py` assumes left
  and right, so `run` doesn't fit the real game yet.
- Between two runs the game went back to its main menu. Nobody knows why.

Never run: Gaming Mode with the game, a Steam Deck, speech on Linux with real sound. On the
practice ship it finds enemies well but misses most holes, and with `--eyes model` the ship sinks.

Known oddity: the imitation stream in the tests stopped after one picture in about 1 start in 12,
whichever way it was read. I think that's the imitation (GStreamer's `pipewiresink`), not the
camera, but haven't proved it. If the real stream does it too, look at `camera.py` first.

## Next steps, in order

1. The practice ship by hand on the Mac (docs/MAC.md). `setup.sh` is done there.
2. `bash send.sh deck@ADDRESS --setup`, `bash model.sh` on the Steam Machine, then with a game
   running `coop-player feed --capture gamescope --ask 5` (docs/STEAMOS.md). **This settles the two
   biggest unknowns:** whether the video arrives, and how long the model takes.
3. `coop-player press --game ship_of_fools`, as a controller, then as a keyboard. The game has a
   known fault where it ignores a second controller.
4. Fill in the controls and the deck layout (docs/SHIP_OF_FOOLS.md).
5. Win a battle in the Forgotten Waters: see shots hit there, mend holes during the fight, dodge,
   and let Hink man the second cannon. Then choose on the map with a purpose. Also several fresh
   games, to see how often it gets through the tutorial.
6. Record 300 or more screenshots, label them, train a small detector (RF-DETR Nano, Apache-2.0)
   and add it as another kind of eyes. The model then only gives commands.

**First working version:** on the Steam Machine, with the owner playing, the pair wins 4 of 5
ordinary battles, and the AI loads, fires, repairs and swats without being told. No mod and no
network.

## Working on the code

- Checks: `.venv/bin/python -m pytest` (about 35 s on 4 cores; `-m "not slow"` about 20 s).
  `.venv/bin/ruff check . && .venv/bin/ruff format --check .`
- `companion/`: `mind.py` is the conversation, `memory.py` the file in the person's home folder,
  `voice.py` the ears and voice, `downloads.py` the models, each with a checksum.
- sherpa-onnx stays below version 2, which skips words outside its dictionary.
- `camera.py` reads gamescope, `feed.py` keeps the newest pictures, `brains/live.py` streams them
  to the model and turns answers into commands, `agent.py` is the loop, `skills.py` the reflexes,
  `games/ship.py` what a crew member does, `outputs/` one file per way to press things.
- **Never connect to and leave gamescope's stream repeatedly**, and don't ask it for a particular
  format. Both are reported to crash it or switch its stream off. Only `camera.py` may read it.
- `learner.py` is the self-playing loop, `games/fools_screens.py` knows the screens. It presses
  nothing on a screen it doesn't know, and never chooses Online. Keep it that way.
- Lessons and pictures from `learn` are in `~/.local/share/coop-player/`, outside the repository.
- Never act on an old picture. `Feed.grab` raises instead of returning one.
- `PracticeAdapter` may only use pixels. It must never read `PracticeShip`.
- The model only gives a command from a fixed list and points at things. It never presses a button.
- Keep Linux free of packages that need a compiler. SteamOS doesn't have one.
