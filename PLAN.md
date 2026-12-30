# AI co-op player: plan for the first version

December 29, 2026

An open source AI that plays Ship of Fools as your second player. It watches the game live, thinks
on your Steam Machine and presses an ordinary controller or keyboard. Your Mac is for the code.

## The setup

- **Play on the Steam Machine.** Ship of Fools only has a Windows version on Steam, and SteamOS
  runs it through Proton. Its needs are small (6 to 8 GB of memory and an old graphics card), which
  leaves room for the AI.
- **Think on the Steam Machine.** It has 8 GB of video memory of its own, and the model needs about
  3.4 GB plus working memory. That keeps it an embedded AI, with nothing leaving the box.
- **Write code on the Mac.** The practice ship runs there too. The game itself can probably run in
  CrossOver, where one tester rated it "Runs Great".
- **The Steam Deck comes second.** It shares 16 GB of slower memory between the game and the model.
  A similar laptop chip took about a second to start answering and wrote 7 tokens a second, so a
  full answer would take many seconds.

## From live video to a command

1. **Watch.** SteamOS offers the game's picture as a live video stream, with no permission prompt.
   One small camera process reads it and always keeps the newest picture.
2. **Think.** The model gets the newest picture, enlarged to 768 pixels. That was quicker and more
   accurate than three small ones. It writes its command first, like "load the left cannon", then where it sees enemies,
   creatures on deck and holes.
3. **Keep up.** The command is used before the answer is finished. Everything the model pointed at
   is then followed in each new picture, so a late answer still leads to the right place.
4. **Act.** Quick reflexes walk, aim, fire and repair 20 times a second. If the model is slow or
   wrong, plain rules carry on. If the video stops, the AI lets go of everything.

**How fast it should be.** I expect a command 0.5 to 1 second after the picture, and everything it
sees in 1.5 to 2.5 seconds. That's my estimate: the closest PC card, an RX 7600, writes 45 tokens a
second with a larger model. One command on your machine prints the real numbers.

## The model

| Model | Sees motion | Size | Verdict |
| --- | --- | --- | --- |
| Qwen3.5-4B | Several pictures or video | 3.4 GB | **First choice.** Good vision, free to ship (Apache-2.0). |
| Gemma 4 E2B | Several pictures | from 2.6 GB | Fallback if the first is too slow. Weaker on vision tests. |
| Qwen3.5-9B | Several pictures or video | from 5.7 GB | Too tight beside a game in 8 GB. |
| MiniCPM-o 4.5 | True live video | 11 to 12 GB | Best fit for live video, but too big. |
| RF-DETR Nano | One picture | Tiny | Only finds things, but in milliseconds. Add it later as the eyes. |

Models that turn video straight into controller moves exist, but the open one I found (NitroGen)
is for non-commercial use only and pauses the game while it thinks.

**Measured on the Mac (M2 Max) on December 29, 2026,** on four pictures of the practice ship: a
command after 1.3 seconds, everything it sees in about 2.9. It found 13 of 14 enemies, 3 of 6
boarders and 7 of 23 holes. As the only eyes, that sinks the ship. With quick eyes for the reflexes
and the model giving commands, the ship stays afloat. So step 6 below matters more than I thought.

## A companion, not just a player

It listens, talks, has a name and remembers you. Speech runs on the processor, so it doesn't slow
the vision model down: 0.05 seconds to understand a sentence and about 0.3 to say one. Plain orders
and names work by simple rules, at once. Chat uses the vision model, takes 2 to 4 seconds, and
pauses the model's game commands meanwhile. The reflexes keep playing.

## Player 2's controls

- **SteamOS:** a virtual Xbox controller, or a virtual keyboard and mouse. Both use a part of Linux
  that SteamOS already opens to you, so there's no driver to install.
- **Mac:** real key and mouse events. A controller only works for games in CrossOver, through a
  small bridge that's experimental.

You play with a controller and the AI is the second one. The game has a fault that sometimes makes
it ignore a second controller. Then you can give the AI the keyboard and mouse instead, which
players say works.

## What's ready and what isn't

**Works here:** the whole path from a live video stream to the model's commands and back into a
simulated game, using a stand-in for the model. The practice ship stays afloat with the AI and
sinks within 50 seconds without it.

**Needs your machines:** the real game, SteamOS's own video stream, the real model and its speed,
and whether the game hears the second controller.

## Steps

1. **Mac:** run `bash setup.sh` and watch the AI play the practice ship.
2. **Steam Machine:** copy the project over, start the model and run the live video check with the
   game open. This settles the two biggest unknowns.
3. **Controls:** check that the game hears player 2.
4. **The deck:** fill in the game's keys and a small map of the ship's deck.
5. **First battle.**
6. **Faster eyes:** collect 300 or more screenshots and train the small detector.
7. **Promote** the project, once a real battle works. The code is already public.

**The first version works when** you and the AI win 4 of 5 ordinary battles on the Steam Machine,
and it loads, fires, repairs and hits boarders without being told.

## Risks

- **The model may not read this game well.** It has never seen it as far as I know. The live video
  check shows what it pointed at. The small detector is the way out.
- **Reading the video can crash the game.** People report this on SteamOS when a program leaves the
  stream. So the camera connects once and stays connected.
- **Steam's rules.** Steam's agreement bars bots and other automated control in very broad words. I
  suggest asking the game's studio before you promote the project, and never using it online.
- **Mac play** depends on CrossOver, and Apple is phasing out part of what it relies on after
  macOS 27.

## What it costs

The software and models are free, and there's no cloud bill. The game lists at $21.99. CrossOver
is only for playing on the Mac, and has a 14-day trial.

## Sources

Read on December 29, 2026: the game's Steam page and players' posts there, Steam's subscriber
agreement, Gamers Nexus on the Steam Machine's parts, the models' own pages on Hugging Face,
llama.cpp's docs and an RX 7600 speed report there, and fault reports on gamescope, the part of
SteamOS that shows the game. Nobody I found has timed a small vision model on a Steam Machine.
