# On the Steam Machine

This is the machine to play on. Ship of Fools is a Windows game that SteamOS runs through Proton.
A Steam Deck works the same way, with a slower model (see the end).

## Set up once

1. **Let your Mac in.** On the Steam Machine: Steam menu > Power > **Switch to Desktop**. Open
   Konsole, run `passwd` to choose a password, then `sudo systemctl enable --now sshd`. `ip a`
   shows its address, like 192.168.0.50. Anyone on your network who has the password can then log
   in, so make it a good one. `sudo systemctl disable --now sshd` turns this off again.
2. **Copy the project over.** On the Mac, in this folder:
   `bash send.sh deck@THE-ADDRESS --setup`
3. **Start the vision model.** On the Mac: `ssh deck@THE-ADDRESS`, then `cd ai-coop-player` and
   `bash model.sh`. The first time, it downloads a program and about 3.4 GB of model. It runs in a
   container, so nothing on the system changes, and only the Steam Machine itself can reach it.

## Check the live video

Go back to Gaming Mode and start Ship of Fools. Over `ssh`, in `ai-coop-player`:

```bash
.venv/bin/coop-player feed --capture gamescope --ask 5
```

It saves a few pictures of the game in `feed/`, then has the model watch and give five commands.
You should see something like this, with your own numbers:

```
Video: 640x360, 20 pictures a second, 30 ms old when used. Saved 1 in feed.
Model: a command 0.7 s after the picture, everything it sees in 1.6 s.
It pointed at 4 things. Check them in feed/seen.png.
```

To look at the pictures, on the Mac: `scp -r deck@THE-ADDRESS:ai-coop-player/feed .`

| The command comes | What to do |
| --- | --- |
| Within 1 second | Good. Go on. |
| 1 to 2 seconds | Playable. Try `--size 512`, then the graphics queue tip below. |
| Later than 2 seconds | Try a smaller model, or run it on the Mac for now (both below). |

## Play

```bash
.venv/bin/coop-player press --game ship_of_fools                  # does the game hear player 2?
.venv/bin/coop-player run --game ship_of_fools --layout deck.json --capture gamescope
.venv/bin/coop-player stop                                        # from another terminal
```

To talk with it, run `.venv/bin/coop-player download voice` once and add `--talk voice`. It uses
SteamOS's default microphone and speakers. Nobody has tried that on SteamOS yet. `--talk text` lets
you type over `ssh` instead.

While it plays, it prints how live the video is and how far behind the commands are.

You use your controller and the AI is a second one. The game has a known fault where it ignores a
second controller. If that happens, give the AI the keyboard and mouse with `--output keyboard`.
Players report that this gets around it. Both are made through `/dev/uinput`, which Steam's own
rules open to the logged-in user.

## How the video gets to the model

Gamescope draws every game in Gaming Mode and offers the picture as a video stream named
`gamescope`. There's no permission prompt, and Steam's menus aren't in it. One small camera
process connects to it once and shares the newest pictures with every command.

**Leave the camera on while a game runs.** On SteamOS 3.9.8, someone reported that gamescope can
crash, and close the game, when a program disconnects from the stream. That's why the camera stays
connected after `coop-player` ends. It ends by itself with the session. To end it sooner, close
the game first, then run `.venv/bin/coop-player stop --camera`.

In **Desktop Mode**, start the game inside gamescope so there's a stream to read. In the game's
launch options in Steam: `gamescope -f -- %command%`

There, give the AI the keyboard with `--output gamescope`. Its keys go only to the game, whichever
window has focus. The usual virtual controller doesn't reach the game in Desktop Mode: Proton hides
Xbox controllers and leaves them to Steam, which used its desktop layout instead.

### No picture, or a black picture

- **"there's no gamescope picture"** while a game runs: something made gamescope stop offering it.
  Restart the machine once.
- **A black picture:** reported in October 2026 with some Proton games, then closed. Update SteamOS
  and restart. If it stays, try `ENABLE_GAMESCOPE_WSI=0 %command%` in the game's launch options.
  That's a guess from the report, not a known fix.
- **`gst-launch-1.0` is missing:** another project found it on SteamOS, but I couldn't check yours.
  That's the first thing to solve, because nothing works without a picture.

## The model

`model.sh` runs **Qwen3.5-4B** with llama.cpp, on the graphics chip through Vulkan. It takes about
3.4 GB plus working memory, out of the Steam Machine's 8 GB of video memory. Ship of Fools needs
very little.

- **Faster on this kind of chip, maybe:** on the RX 7600, a close relative, one setting made
  answers 24 to 29 percent faster. Add `-e GGML_VK_ALLOW_GRAPHICS_QUEUE=1` after `podman run` in
  `model.sh`. It shares the queue that games draw with, so check that the game stays smooth.
- **Smaller:** `COOP_MODEL=unsloth/Qwen3.5-4B-GGUF:Q3_K_M bash model.sh`, or another small vision
  model from Hugging Face in the same way.
- **On the Mac, as a fallback.** On the Mac: `bash model.sh`. In a second Mac window:
  `ssh -R 8080:localhost:8080 deck@THE-ADDRESS`, and run `coop-player` in that window. The Steam
  Machine then reaches the Mac's model as if it were its own, encrypted. Stop the model on the
  Steam Machine first. This isn't an embedded AI any more, since the pictures go to your Mac.

## On a Steam Deck

The same steps. The Deck shares 16 GB of slower memory between the game and the model, so expect
several seconds before each command. It's a place to try the controller and the video, until the
small detector in PLAN.md takes over the seeing.
