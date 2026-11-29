<!-- Title: [exp #<issue>] <summary>  or  [env #<issue>] <summary> -->

Closes #

## Kind
- [ ] Experiment (only `experiments/<id>/`, regenerated `experiments/LEADERBOARD.md`, optional new `rl/` files)
- [ ] Shared RL tooling (backward compatible: old checkpoints still load)
- [ ] Env change (`src/` / `python/`; ENV_VERSION bumped if behaviour changed; owner approval needed)
- [ ] Other (rendering, docs, CI)

## Experiments
- Experiment id:
- Checkpoint release: `ckpt-<id>` (published with `python rl/ckpt.py publish <id>`)
- Headline result (from eval.json): vs bot 2 / 1 / 0 =
- [ ] `experiments/<id>/README.md` has hypothesis, command, hardware, results, conclusion
- [ ] Trained from a clean tree (commit in config.json has no `-dirty`)
- [ ] Rebased on main, then ran `python rl/leaderboard.py`
- [ ] No checkpoints / large files committed

🤖 Generated with [Claude Code](https://claude.com/claude-code)
