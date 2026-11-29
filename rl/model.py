"""Policy network + checkpoint format shared by all RL scripts.

A checkpoint is a torch file: {"state_dict": ..., "meta": {...}}. `meta` must
contain enough to rebuild the network and to know which env it was trained on.
If you introduce a new architecture, add it to ARCHS (keep the old ones loadable).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MLPPolicy(nn.Module):
    def __init__(self, obs_size: int, num_actions: int, hidden: int = 256, layers: int = 2):
        super().__init__()
        mods: list[nn.Module] = []
        d = obs_size
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        self.body = nn.Sequential(*mods)
        self.pi = nn.Linear(d, num_actions)
        self.v = nn.Linear(d, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(obs)
        return self.pi(h), self.v(h).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, greedy: bool = False) -> torch.Tensor:
        logits, _ = self(obs)
        if greedy:
            return logits.argmax(-1)
        return torch.distributions.Categorical(logits=logits).sample()


ARCHS = {"mlp": MLPPolicy}


def build(meta: dict) -> nn.Module:
    arch = meta.get("arch", "mlp")
    return ARCHS[arch](meta["obs_size"], meta["num_actions"], **meta.get("arch_kwargs", {}))


def save(path, model: nn.Module, meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load(path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build(ck["meta"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["meta"]
