# On a Mac

The Mac is the place to write and test the code. It can probably run the game too.

## Set up

`bash setup.sh` in this folder. macOS then asks for two permissions for your terminal app, under
System Settings > Privacy & Security: **Screen Recording** and **Accessibility**. Restart the
terminal after allowing them, then run `.venv/bin/coop-player doctor`.

## The practice ship

In one terminal:

```bash
.venv/bin/coop-player practice
```

You're the blue sailor. Use a controller, or the arrow keys with right Shift to pick up or use,
right Ctrl to let go and Return to fire. Then in another terminal:

```bash
.venv/bin/coop-player run --brain scripted --region 0,33,600,360
```

`--region` is the window's left, top, width and height. The practice ship prints the right numbers
for your screen when it opens. The AI moves the real mouse, so take your hands off it.
F12 stops it.

**To keep your mouse,** give the AI a virtual controller instead: open the ship with
`coop-player practice --ai bridge`, and add `--output gamepad` to the second command.

**With the vision model:** `.venv/bin/coop-player download vision` (3.4 GB, and only into this
folder), then `bash model.sh` in a third terminal, and leave out `--brain scripted`. The model then
gives the commands. With `--eyes model` it's also the AI's only eyes, which isn't good enough to
keep the ship afloat yet. Add `--talk voice` to talk with it. macOS asks to use the microphone.
`.venv/bin/coop-player feed --region 0,33,600,360 --ask 5` times it first.

## Ship of Fools

There's no Mac version. CodeWeavers rates the Windows version "Runs Great" in CrossOver 26 on
macOS 26, from one test. CrossOver is paid, with a 14-day trial. The Steam Machine is the easier
place to start.

| You play with | The AI uses | Command | State |
| --- | --- | --- | --- |
| A controller | Keyboard and mouse | `--output keyboard` | The simple way. Uses your only pointer. |
| Keyboard and mouse | A controller | `--output gamepad` | Experimental. Needs the bridge below. |

**The controller bridge.** Apple doesn't let ordinary programs create a controller. The bridge
goes round the need for one: the game asks Wine's XInput library for controllers, and
`wine_bridge` replaces that library with one that asks `coop-player`.

1. Copy the three files from `wine_bridge/prebuilt` into the game's folder, next to its `.exe`.
2. In CrossOver, open the bottle's Wine Configuration > Libraries, and add `xinput1_3`,
   `xinput1_4` and `xinput9_1_0`, each as "native then builtin".
3. Run `coop-player press --game ship_of_fools --output gamepad`. At the end it says how often the
   game read the controller. If that's 0, the game reads controllers another way and this won't
   work.

To undo it, delete the three files and the three entries. `wine_bridge/build.sh` rebuilds them.
