# 2026-11-29-ppo-small: small PPO baseline (2x128 MLP, 50M steps)

Issue: #1    Owner: rohit (laptop, CPU)    Checkpoint: release `ckpt-2026-11-29-ppo-small`

## Hypothesis
A small MLP policy (2x128, about 50k params) trained with the default PPO setup
(half the envs vs scripted bots at levels 0-2, half vs a pool of past snapshots)
should learn to beat the scripted bots on a CPU-only budget. That gives the
leaderboard a first reference point and a model small enough to run anywhere.

## Setup
```
python rl/ppo.py --exp 2026-11-29-ppo-small --hidden 128 --layers 2 --num-envs 512 \
  --rollout 128 --total-steps 50000000 --snapshot-every 25 --log-every 5 --device cpu --seed 1
python rl/evaluate.py runs/2026-11-29-ppo-small/model.pt
```
- Commit 4c5f043 (clean), ENV_VERSION 1, frame skip 4.
- Hardware: Intel Core 5 320 laptop, 4 threads, CPU only. About 61k agent steps/s,
  13.6 min wall clock for 49.9M agent steps (about 58 hours of game time).
- Device choice: the integrated Intel GPU (PyTorch XPU) was *slower* for a model
  this small. At hidden 128: 28.6k vs 58.6k steps/s with 128 envs, and 60.1k vs
  69.0k with 512 envs (XPU vs CPU). The first XPU run also spent about 8 min
  compiling kernels. The NPU is inference-only, so it wasn't used for training.

## Results
`eval.json` (100 best-of-3 matches per level, sampled actions):

| vs bot 0 | vs bot 1 | vs bot 2 |
|---------:|---------:|---------:|
| 100% | 100% | 100% |

Learning curve (rolling training win rate vs bot0 / bot1 / bot2):

| agent steps | vs bots | entropy |
|---:|---|---:|
| 4.3M | 14% / 9% / 9% | 3.57 |
| 8.2M | 92% / 93% / 89% | 2.69 |
| 12.1M | 99% / 100% / 98% | 2.84 |
| 20.0M+ | 100% / 100% / 100% | ~2.7 |

Sanity checks (100 matches each):
- **No side bias:** final vs final gives P1/P2 wins of 46% / 54%.
- **Self-play progress is real:** final vs snapshot u100 and u300 wins 100% on both
  sides; vs u600, 82% / 67% depending on side; vs u750 (12 updates earlier), about 50%.
  The `win_self` column of about 100% in metrics.csv is inflated because most of the
  opponent pool is old snapshots.
- **How it wins vs bot 2:** varied, aggressive play rather than a one-move exploit.
  About 51% of actions are crouching or down-forward attacks, and forward+HP (throw
  input) is 7%. All buttons are used roughly evenly. A best-of-3 takes about 44 s of
  game time, and it ends with about 815/1000 health on average.

## Conclusion
The scripted bot is **saturated as a benchmark** after about 20M steps, even for a
tiny model on a laptop CPU. Future entries will all tie at 100% on the current
leaderboard. Next steps:
- Rank by head-to-head strength instead: Elo or win rate vs reference checkpoints
  such as this one (`rl/evaluate.py --vs`). That's a shared-tooling change, so it
  needs its own issue.
- A stronger scripted bot would be an env change (ENV_VERSION bump).
- This checkpoint is a good first frozen reference opponent.
