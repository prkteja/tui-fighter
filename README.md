# sf: terminal fighting game prototype

Two-player, Alpha-style 2D fighter rendered in ASCII. The simulation core is
deterministic and headless so it can be used as an RL environment.

```
cargo run --release              # 2 players, one keyboard
cargo run --release -- --cpu     # P2 is the CPU (--level 0|1|2)
cargo run --release -- --watch   # CPU vs CPU
cargo run --release -- --hitboxes
cargo run --release --example headless   # RL-style throughput benchmark
cargo test
```

**Terminal size:** the fighters are 30-row half-block sprites, so the game wants a
big terminal: at least 316x80, ideally 100 rows. On startup it asks the terminal to
resize itself (xterm window-ops escape). Most terminals ignore that, so you then get
a live prompt: maximise the window or zoom out (Ctrl+minus in alacritty/kitty/foot)
until it fits, or press Enter to play clipped.

**Use a terminal with the kitty keyboard protocol**
(kitty, foot, alacritty, wezterm, ghostty). Classic terminals don't report key
releases, and they only auto-repeat the most recently pressed key, so two
people holding directions at once can't work there. The game falls back to
guessing held keys and shows a warning.

## Controls

|            | P1      | P2         |
|------------|---------|------------|
| Move       | W A S D | Arrow keys |
| LP MP HP   | R T Y   | U I O      |
| LK MK HK   | F G H   | J K L      |

Esc quit, P pause, F1 hitbox overlay, F2 toggle CPU for P2, Enter rematch.

## Mechanics

60 fps fixed timestep with integer physics. 100 world units = 1 column/row.

- **Normals:** 6 buttons for standing, crouching and jumping (18 normals), each with startup/active/recovery,
  hitstun/blockstun and hitstop.
- **Blocking:** hold away from the attack. Crouch-block lows, stand-block overheads
  (all jump-ins). Block direction follows the attack's source, so cross-ups work.
  Proximity guard pose. **Air blocking** (Alpha) works against everything except ground normals.
- **Chain combos:** on contact, ground normals chain into any *stronger* normal (L→M→H).
- **Special cancels:** most normals cancel into specials/supers on contact; specials cancel into supers.
- **Specials** (strength = button):
  - Fireball: QCF+P (↓↘→). One on screen at a time; fireballs trade.
  - Rising Uppercut: →↓↘+P. Invincible startup on M/H; anti-air, knockdown.
  - Spin Kick: QCB+K (↓↙←). Travels, 3 hits.
- **Super combo gauge:** 3 levels, carries over between rounds. Super Fireball is QCF×2+P,
  and the punch strength picks the level (LP=1, MP=2, HP=3), Alpha-style. Superflash freeze,
  multi-hit, can juggle.
- **Alpha Counter:** while blocking, ←↙↓+P/K (costs 1 level). Invincible knockdown reversal.
- **Throws:** →/← + HP/HK up close. Tech with HP/HK within 7 frames.
- Counter hits (+25%), damage scaling in combos, pushback (transfers to the attacker at the wall),
  knockdown with invincible wake-up, juggle rules, 99s timer, best of 3 rounds.

## Sprites

The fighter is an original character drawn procedurally by `tools/gen_sprites.py`
(needs Pillow): a 2D skeleton with IK limbs, shaded, rasterised at a fixed scale and
converted to shaded half blocks (`▀`/`▄` for half-filled cells, `░▒▓█` by brightness).
It writes `assets/fighter.sprites`: glyphs plus a per-cell material class (skin,
vest, pants, hair, wraps), which the renderer uses to colour each player.
`include_str!` bakes the file into the binary.

```
python3 tools/gen_sprites.py --preview   # regenerate + print all frames
```

Poses live in the `POSES` dict (fists relative to the shoulder, ankles absolute).
The script also prints the striking-limb extents in sim units; the hitboxes in
`src/moves.rs` were taken from that output, so re-check them if you change an
attack pose.

Scale: 500 sim units (standing height) = 60 px = 30 rows, so 1 column = 25/3 units.
The stage is 4800 units wide. The camera follows the fighters' midpoint, and they
can't separate by more than `MAX_SEP` (1900 units, about 228 columns).

`cargo run --release -- --dump 60,330,420` renders CPU-vs-CPU frames at 300x100 as
plain text, which is handy for checking art without a big terminal.

## Layout

```
src/input.rs    Input bits, numpad directions, input buffer, motion detection
src/moves.rs    Frame data / hitboxes for every move
src/fighter.rs  Fighter state machine data, hurt/hit/push boxes
src/game.rs     Match simulation: step(), hit resolution, rounds
src/env.rs      RL wrapper: discrete actions, observation vector, reward
src/bot.rs      Scripted CPU (deterministic, seeded)
src/frontend/   crossterm renderer, sprite loader, keyboard handling (binary only)
tools/          sprite generator
assets/         generated sprite sheet
```

## Collaborating on RL

Training happens on other machines with GPUs. Coordination goes through GitHub:
issues are the task board, there's one branch and folder per experiment, and
checkpoints go in GitHub Releases. **Read [AGENTS.md](AGENTS.md)** (CLAUDE.md
imports it). Results: [experiments/LEADERBOARD.md](experiments/LEADERBOARD.md).

```bash
(cd python && maturin develop --release)                 # Python bindings
python rl/ppo.py --exp 2026-12-01-my-run                  # PPO vs bots + self-play
python rl/evaluate.py runs/2026-12-01-my-run/model.pt     # -> experiments/<id>/eval.json
python rl/ckpt.py publish 2026-12-01-my-run               # checkpoint -> GitHub release
cargo run --release -- --cpu --agent2 "python rl/serve_policy.py runs/2026-12-01-my-run/model.pt"
```

```python
import numpy as np, tui_fighter as tf
env = tf.VecEnv(256, opponent="bot", bot_level=1, frame_skip=4)   # or opponent="none" for self-play
obs = env.reset()                                                 # (256, OBS_SIZE)
obs, rew, done, result = env.step(np.zeros(256, dtype=np.int64))  # auto-resets finished matches
```

## Using it from Rust

```rust
use sf::{env::Env, Config};
let mut env = Env::new(Config::fast(), 4);        // no intro/outro, frame-skip 4
let obs = env.reset();                            // [Vec<f32>; 2], OBS_SIZE each
let r = env.step_discrete([a0, a1]);              // 63 actions = 9 dirs x (none + 6 buttons)
// r.obs, r.reward ([f32; 2]: dmg dealt - taken, ±1 per round), r.done
```

- Actions are relative to facing (forward/back), so one policy can play either side.
- Observations come from each player's own perspective (P2's view is mirrored).
- `Game` is `Clone`, so you get save/restore states for free. No floats or RNG in the sim.
- `Game::step` returns `Event`s (Hit, Block, Throw, RoundEnd, ...) if you want to shape rewards.
- Throughput: roughly 7M frames/s single-threaded in release builds.
