"""Share checkpoints through GitHub Releases (never commit .pt files).

    python rl/ckpt.py publish <exp>           # uploads runs/<exp>/model.pt as release ckpt-<exp>
    python rl/ckpt.py fetch <exp>             # downloads it to runs/<exp>/model.pt
    python rl/ckpt.py list

Needs the GitHub CLI (`gh`) authenticated with push access.
"""

from __future__ import annotations

import subprocess
import sys

from common import EXPERIMENTS, RUNS


def gh(*args, check=True):
    return subprocess.run(["gh", *args], check=check)


def publish(exp: str):
    ckpt = RUNS / exp / "model.pt"
    if not ckpt.exists():
        sys.exit(f"missing {ckpt}")
    tag = f"ckpt-{exp}"
    notes = EXPERIMENTS / exp / "README.md"
    exists = subprocess.run(["gh", "release", "view", tag], capture_output=True).returncode == 0
    if exists:
        gh("release", "upload", tag, str(ckpt), "--clobber")
    else:
        extra = ["--notes-file", str(notes)] if notes.exists() else ["--notes", f"Checkpoint for experiments/{exp}"]
        gh("release", "create", tag, str(ckpt), "--title", f"checkpoint: {exp}", "--prerelease", *extra)
    print(f"published {tag}")


def fetch(exp: str):
    out = RUNS / exp
    out.mkdir(parents=True, exist_ok=True)
    gh("release", "download", f"ckpt-{exp}", "--pattern", "model.pt", "--dir", str(out), "--clobber")
    print(f"fetched {out / 'model.pt'}")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in {"publish", "fetch", "list"}:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    if cmd == "list":
        gh("release", "list", "--limit", "100")
    elif len(sys.argv) != 3:
        sys.exit(__doc__)
    else:
        (publish if cmd == "publish" else fetch)(sys.argv[2])


if __name__ == "__main__":
    main()
