"""Evaluate a checkpoint against the scripted bots (and optionally another checkpoint).

    python rl/evaluate.py runs/<exp>/model.pt                # writes experiments/<exp>/eval.json
    python rl/evaluate.py A.pt --vs B.pt --out /tmp/h2h.json  # head-to-head

Each entry plays `--matches` full matches (best of 3 rounds, fast config).
The leaderboard ranks by win rate vs bot level 2, then level 1, then level 0.
"""

from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import torch

import tui_fighter as tf

import model as M
from common import EXPERIMENTS, git_commit, write_json


def play(env, p0, p1, matches, greedy, dev):
    """Run until every env has finished one match. p1=None -> built-in bot."""
    obs = env.reset()
    result = np.full(env.num_envs, 2, dtype=np.int8)  # 2 = not finished yet
    while (result == 2).any():
        with torch.no_grad():
            if p1 is None:
                a = p0.act(torch.as_tensor(obs, device=dev), greedy).cpu().numpy()
            else:
                a0 = p0.act(torch.as_tensor(obs[:, 0], device=dev), greedy).cpu().numpy()
                a1 = p1.act(torch.as_tensor(obs[:, 1], device=dev), greedy).cpu().numpy()
                a = np.stack([a0, a1], 1)
        obs, _, done, res = env.step(a.astype(np.int64))
        newly = done & (result == 2)
        result[newly] = res[newly]
    return {"win": float((result == 1).mean()), "loss": float((result == -1).mean()), "draw": float((result == 0).mean())}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--vs", help="second checkpoint for a head-to-head")
    p.add_argument("--matches", type=int, default=100)
    p.add_argument("--levels", default="0,1,2")
    p.add_argument("--greedy", action="store_true", help="argmax actions instead of sampling")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", help="output json (default experiments/<exp>/eval.json)")
    a = p.parse_args()

    dev = torch.device("cpu")
    net, meta = M.load(a.checkpoint, dev)
    if meta["env_version"] != tf.ENV_VERSION:
        print(f"WARNING: checkpoint ENV_VERSION {meta['env_version']} != current {tf.ENV_VERSION}")
    torch.manual_seed(a.seed)
    fs = meta.get("frame_skip", 4)

    out = dict(
        exp=meta.get("exp"),
        checkpoint=str(a.checkpoint),
        env_version=tf.ENV_VERSION,
        trained_env_version=meta["env_version"],
        agent_steps=meta.get("agent_steps"),
        git_commit=git_commit(),
        date=dt.date.today().isoformat(),
        matches=a.matches,
        greedy=a.greedy,
    )
    if a.vs:
        other, _ = M.load(a.vs, dev)
        half = a.matches // 2
        r1 = play(tf.VecEnv(half, opponent="none", frame_skip=fs, seed=a.seed), net, other, half, a.greedy, dev)
        r2 = play(tf.VecEnv(half, opponent="none", frame_skip=fs, seed=a.seed + 1), other, net, half, a.greedy, dev)
        out["vs"] = str(a.vs)
        out["head_to_head"] = {"win": (r1["win"] + r2["loss"]) / 2, "loss": (r1["loss"] + r2["win"]) / 2, "draw": (r1["draw"] + r2["draw"]) / 2}
    else:
        out["vs_bot"] = {}
        for lv in [int(x) for x in a.levels.split(",")]:
            env = tf.VecEnv(a.matches, opponent="bot", bot_level=lv, frame_skip=fs, seed=a.seed + lv)
            out["vs_bot"][str(lv)] = play(env, net, None, a.matches, a.greedy, dev)
            print(f"vs bot level {lv}: {out['vs_bot'][str(lv)]}")

    path = a.out or (EXPERIMENTS / meta["exp"] / ("eval.json" if not a.vs else "h2h.json"))
    write_json(type(EXPERIMENTS)(path), out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
