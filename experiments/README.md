# Experiments

One folder per experiment: `experiments/<YYYY-MM-DD>-<slug>/`.

| File | Produced by | Notes |
|------|-------------|-------|
| `README.md` | you | template below |
| `config.json` | `rl/ppo.py` (or your trainer) | args, git commit, hardware, ENV_VERSION |
| `metrics.csv` | trainer | small; one row every few updates |
| `eval.json` | `rl/evaluate.py` | required for the leaderboard |
| `h2h.json` | `rl/evaluate.py --vs` | optional head-to-head |

Checkpoints are **not** stored here. They live in the GitHub release
`ckpt-<id>`: `python rl/ckpt.py publish <id>` / `fetch <id>`.

Custom trainers must write `config.json` and an `eval.json` produced by
`rl/evaluate.py` (save checkpoints in the `rl/model.py` format).

## README template

```markdown
# <id>: <one-line summary>

Issue: #<n>    Owner: <name / agent / machine>    Checkpoint: release `ckpt-<id>`

## Hypothesis
What you expect and why.

## Setup
Exact command(s), starting checkpoint (if any), hardware, wall-clock time.

## Results
Key numbers from eval.json, a few lines of the learning curve, anything odd.

## Conclusion
What we learned and what should happen next (open follow-up issues and link them).
```
