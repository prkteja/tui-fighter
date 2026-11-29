"""Serve a checkpoint over stdin/stdout so the terminal game can use it:

    cargo run --release -- --agent2 "python rl/serve_policy.py runs/<exp>/model.pt"

Protocol (one exchange per decision): the game writes one line of
space-separated floats (the observation from that player's perspective);
we reply with one line containing an action index in [0, 63).
"""

import sys

import torch

import model as M


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    net, _ = M.load(sys.argv[1])
    greedy = "--greedy" in sys.argv
    torch.set_num_threads(1)
    for line in sys.stdin:
        obs = torch.tensor([float(x) for x in line.split()], dtype=torch.float32)
        print(int(net.act(obs[None], greedy)[0]), flush=True)


if __name__ == "__main__":
    main()
