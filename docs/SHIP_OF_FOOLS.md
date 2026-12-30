# Teaching it Ship of Fools

Nothing here has been run against the real game yet. Do these in order.

1. **Controls.** Open Options > Controls in the game. Compare it with
   `src/coop_player/data/ship_of_fools_controls.json`, fill in the empty keyboard lines and set
   `"checked": true`. The controller lines come from players' posts, and "leave" (let go of the
   cannon) is a guess. Key names are single letters, or `shift`, `ctrl`, `space`, `mouse_left`.
2. **Hearing.** On the character screen: `coop-player press --game ship_of_fools`.
3. **The deck.** In a battle, run `coop-player map --capture gamescope`. The
   model marks what it thinks are the ammo, wood and cannons. Then copy
   `data/ship_of_fools_deck_example.json`, draw your ship as a grid, give the grid's four corners as
   fractions of the picture and set `"checked": true`. `"aspect"` is 1.78 on a TV
   and 1.6 on a Steam Deck.
4. **First battle.** `coop-player run --game ship_of_fools --layout deck.json`. The vision model
   watches the live video, gives a command and points at enemies, boarders and holes. Between its
   answers, each of those is followed from picture to picture.
5. **Training pictures.** `coop-player record --every 2 --count 300` saves screenshots while you
   play. They show the studio's artwork, so keep them off the public project.

It doesn't yet: move cannons between stands, use the harpoon, deflect shots, use special ammo,
choose routes or shop. You do those.

Use it for local co-op with people who know they're playing with an AI. Don't use it online.
Steam's agreement has broad wording against automated play, so read it first.
