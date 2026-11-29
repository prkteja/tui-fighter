"""PPO baseline: trains player 0 against a mix of scripted bots and past
snapshots of itself (self-play league).

    python rl/ppo.py --exp 2026-11-29-ppo-baseline --total-steps 20_000_000

Writes:
  runs/<exp>/model.pt, runs/<exp>/snapshots/*.pt   (local; publish via rl/ckpt.py)
  experiments/<exp>/config.json, experiments/<exp>/metrics.csv  (commit these)
"""

from __future__ import annotations

import argparse
import copy
import csv
import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

import tui_fighter as tf

import model as M
from common import EXPERIMENTS, RUNS, git_commit, hardware, pick_device, write_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp", required=True, help="experiment id, e.g. 2026-11-29-ppo-baseline")
    p.add_argument("--total-steps", type=int, default=20_000_000, help="agent steps (frames / frame_skip)")
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--bot-levels", default="0,1,2", help="bot opponents, envs split evenly")
    p.add_argument("--selfplay-frac", type=float, default=0.5, help="fraction of envs vs past snapshots")
    p.add_argument("--frame-skip", type=int, default=4)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--snapshot-every", type=int, default=50, help="updates between self-play snapshots")
    p.add_argument("--pool-size", type=int, default=20)
    p.add_argument("--log-every", type=int, default=10, help="updates between metrics.csv rows")
    p.add_argument("--init", default=None, help="checkpoint to start from")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


class Group:
    """A VecEnv plus how its player-1 is controlled."""

    def __init__(self, name, env, selfplay):
        self.name, self.env, self.selfplay = name, env, selfplay
        self.results = deque(maxlen=200)


def main():
    a = parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = pick_device(a.device)

    run_dir = RUNS / a.exp
    exp_dir = EXPERIMENTS / a.exp
    (run_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    # ---- environments -------------------------------------------------
    n_self = int(a.num_envs * a.selfplay_frac)
    levels = [int(x) for x in a.bot_levels.split(",") if x != ""]
    n_bot = a.num_envs - n_self
    groups: list[Group] = []
    for i, lv in enumerate(levels):
        n = n_bot // len(levels) + (1 if i < n_bot % len(levels) else 0)
        if n:
            groups.append(Group(f"bot{lv}", tf.VecEnv(n, opponent="bot", bot_level=lv, frame_skip=a.frame_skip, seed=a.seed * 100 + i), False))
    if n_self:
        groups.append(Group("self", tf.VecEnv(n_self, opponent="none", frame_skip=a.frame_skip, seed=a.seed * 100 + 99), True))
    N = sum(g.env.num_envs for g in groups)

    # ---- model ----------------------------------------------------------
    meta = dict(
        arch="mlp",
        arch_kwargs=dict(hidden=a.hidden, layers=a.layers),
        obs_size=tf.OBS_SIZE,
        num_actions=tf.NUM_ACTIONS,
        env_version=tf.ENV_VERSION,
        frame_skip=a.frame_skip,
        exp=a.exp,
    )
    if a.init:
        net, old = M.load(a.init, dev)
        assert old["env_version"] == tf.ENV_VERSION, "checkpoint is from a different ENV_VERSION"
        net.train()
    else:
        net = M.build(meta).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    pool = [copy.deepcopy(net).eval()]
    opponent = pool[0]

    config = dict(vars(a), env_version=tf.ENV_VERSION, git_commit=git_commit(), hardware=hardware(), device=str(dev))
    write_json(exp_dir / "config.json", config)
    metrics_f = open(exp_dir / "metrics.csv", "w", newline="")
    metrics = csv.writer(metrics_f)
    cols = ["update", "agent_steps", "sps", "mean_reward", "pi_loss", "v_loss", "entropy", "approx_kl"] + [f"win_{g.name}" for g in groups]
    metrics.writerow(cols)

    # ---- rollout storage -------------------------------------------------
    T = a.rollout
    obs_buf = torch.zeros(T, N, tf.OBS_SIZE, device=dev)
    act_buf = torch.zeros(T, N, dtype=torch.long, device=dev)
    logp_buf = torch.zeros(T, N, device=dev)
    rew_buf = torch.zeros(T, N, device=dev)
    done_buf = torch.zeros(T, N, device=dev)
    val_buf = torch.zeros(T, N, device=dev)

    def p0_obs(group_obs):
        return [o[:, 0] if g.selfplay else o for g, o in zip(groups, group_obs)]

    cur = [g.env.reset() for g in groups]
    steps, update, t0 = 0, 0, time.time()
    num_updates = a.total_steps // (T * N)
    print(f"device={dev} envs={N} groups={[ (g.name, g.env.num_envs) for g in groups ]} updates={num_updates}")

    while update < num_updates:
        update += 1
        for t in range(T):
            o = torch.as_tensor(np.concatenate(p0_obs(cur)), device=dev)
            with torch.no_grad():
                logits, v = net(o)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
            obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = o, act, dist.log_prob(act), v
            acts = act.cpu().numpy()
            k = 0
            rews, dones = [], []
            for gi, g in enumerate(groups):
                n = g.env.num_envs
                a0 = acts[k : k + n]
                if g.selfplay:
                    with torch.no_grad():
                        a1 = opponent.act(torch.as_tensor(cur[gi][:, 1], device=dev)).cpu().numpy()
                    nobs, r, d, res = g.env.step(np.stack([a0, a1], 1).astype(np.int64))
                    r = r[:, 0]
                else:
                    nobs, r, d, res = g.env.step(a0.astype(np.int64))
                g.results.extend(res[d].tolist())
                cur[gi] = nobs
                rews.append(r)
                dones.append(d)
                k += n
            rew_buf[t] = torch.as_tensor(np.concatenate(rews), device=dev)
            done_buf[t] = torch.as_tensor(np.concatenate(dones), dtype=torch.float32, device=dev)
            steps += N

        # ---- GAE ---------------------------------------------------------
        with torch.no_grad():
            _, last_v = net(torch.as_tensor(np.concatenate(p0_obs(cur)), device=dev))
        adv = torch.zeros_like(rew_buf)
        gae = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else val_buf[t + 1]
            nonterm = 1.0 - done_buf[t]
            delta = rew_buf[t] + a.gamma * nv * nonterm - val_buf[t]
            gae = delta + a.gamma * a.lam * nonterm * gae
            adv[t] = gae
        ret = adv + val_buf

        # ---- PPO update ----------------------------------------------------
        b_obs, b_act, b_logp = obs_buf.reshape(-1, tf.OBS_SIZE), act_buf.reshape(-1), logp_buf.reshape(-1)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        B = b_obs.shape[0]
        mb = B // a.minibatches
        stats = []
        for _ in range(a.epochs):
            perm = torch.randperm(B, device=dev)
            for s in range(0, B, mb):
                idx = perm[s : s + mb]
                logits, v = net(b_obs[idx])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(b_act[idx])
                ratio = (logp - b_logp[idx]).exp()
                ad = b_adv[idx]
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                pi_loss = -torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad).mean()
                v_loss = F.mse_loss(v, b_ret[idx])
                ent = dist.entropy().mean()
                loss = pi_loss + a.vf * v_loss - a.ent * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), a.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - (logp - b_logp[idx])).mean()
                stats.append((pi_loss.item(), v_loss.item(), ent.item(), kl.item()))

        # ---- self-play league ----------------------------------------------
        if update % a.snapshot_every == 0:
            snap = copy.deepcopy(net).eval()
            pool.append(snap)
            pool[:] = pool[-a.pool_size :]
            M.save(run_dir / "snapshots" / f"u{update:06d}.pt", net, dict(meta, agent_steps=steps))
        opponent = random.choice(pool)

        if update % a.log_every == 0 or update == num_updates:
            sps = steps / (time.time() - t0)
            st = np.mean(stats, 0)
            wins = [np.mean([r == 1 for r in g.results]) if g.results else float("nan") for g in groups]
            row = [update, steps, round(sps), rew_buf.mean().item(), *st] + wins
            metrics.writerow([f"{x:.5g}" if isinstance(x, float) else x for x in row])
            metrics_f.flush()
            print(" ".join(f"{c}={v:.4g}" if isinstance(v, float) else f"{c}={v}" for c, v in zip(cols, row)), flush=True)
            M.save(run_dir / "model.pt", net, dict(meta, agent_steps=steps))

    M.save(run_dir / "model.pt", net, dict(meta, agent_steps=steps))
    metrics_f.close()
    print(f"done: {run_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
