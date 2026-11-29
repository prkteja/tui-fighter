#!/usr/bin/env bash
# One-time GitHub setup for tui-fighter. Run `gh auth login` first.
#
#   tools/github_setup.sh [repo-name]      (default: tui-fighter)
#
# Safe to re-run: existing repo, labels and issues are left alone.
set -euo pipefail

NAME="${1:-tui-fighter}"
cd "$(git rev-parse --show-toplevel)"

gh auth status >/dev/null 2>&1 || { echo "Not logged in: run 'gh auth login' first." >&2; exit 1; }
OWNER="$(gh api user --jq .login)"
REPO="$OWNER/$NAME"

# --- warn before publishing a personal email in commits -----------------------
EMAIL="$(git log -1 --format=%ae)"
if [[ "$EMAIL" != *users.noreply.github.com ]]; then
  echo "Commits will publish the author email: $EMAIL"
  echo "To hide it: git config user.email '<id>+$OWNER@users.noreply.github.com'"
  echo "            git rebase --root --exec 'git commit --amend --no-edit --reset-author'"
  echo "  (GitHub Settings -> Emails shows your noreply address; only do this before the first push)"
  read -r -p "Continue with this email? [y/N] " ok
  [[ "$ok" == [yY]* ]] || exit 1
fi

# --- repo + push ------------------------------------------------------------------
if gh repo view "$REPO" >/dev/null 2>&1; then
  echo "repo $REPO already exists"
  git remote get-url origin >/dev/null 2>&1 || git remote add origin "https://github.com/$REPO.git"
  git push -u origin main
else
  gh repo create "$NAME" --public --source . --remote origin --push \
    --description "Terminal fighting game in Rust, built as an RL environment"
fi

# --- fill in the clone URL in AGENTS.md -----------------------------------------
if grep -q "github.com/<owner>/" AGENTS.md; then
  sed -i.bak "s#github.com/<owner>/tui-fighter#github.com/$REPO#" AGENTS.md && rm -f AGENTS.md.bak
  git add AGENTS.md
  git commit -q -m "AGENTS.md: set clone URL"
  git push -q origin main
fi

# --- labels -------------------------------------------------------------------------
label() { gh label create "$1" --repo "$REPO" --color "$2" --description "$3" --force >/dev/null && echo "label: $1"; }
label "experiment"          1D76DB "RL experiment"
label "env-change"          D93F0B "Changes game/obs/reward; bumps ENV_VERSION"
label "status: open"        C2E0C6 "Unclaimed"
label "status: in progress" FBCA04 "Claimed by someone; see comments"
label "needs-gpu"           5319E7 "Needs serious GPU time"

# --- starter issues (skipped if an issue with the same title exists) --------------
issue() {
  local title="$1" labels="$2" body="$3"
  if gh issue list --repo "$REPO" --state all --search "\"$title\" in:title" --json title --jq '.[].title' | grep -qxF "$title"; then
    echo "issue exists: $title"
  else
    gh issue create --repo "$REPO" --title "$title" --label "$labels" --body "$body" >/dev/null && echo "issue: $title"
  fi
}
issue "[exp] PPO baseline: first leaderboard entry" "experiment,status: open,needs-gpu" \
  "Run rl/ppo.py with defaults for ~200M agent steps. Evaluate, publish the checkpoint, add it to the leaderboard. Goal: a reference point everyone else compares against."
issue "[exp] Frame-skip ablation (2 / 4 / 8)" "experiment,status: open,needs-gpu" \
  "Same budget per run. Specials need multi-step motion inputs, so frame skip likely matters a lot. Report win rate vs bot 2 per setting."
issue "[exp] Recurrent policy (LSTM/GRU)" "experiment,status: open,needs-gpu" \
  "Add a recurrent arch to rl/model.ARCHS (new name, keep mlp loadable). Hypothesis: memory helps with motion inputs and reading the opponent's patterns."
issue "[exp] Self-play league tuning" "experiment,status: open,needs-gpu" \
  "Tune --selfplay-frac, --snapshot-every and --pool-size. Measure head-to-head vs the PPO baseline (rl/evaluate.py --vs) as well as vs the bots."
issue "[exp] Reward shaping study" "experiment,status: open" \
  "Compare the default reward (damage diff, +-1 per round) with variants (e.g. a match-win bonus, a time penalty), shaped in the trainer only, so it's not an env change. Always evaluate with the standard evaluate.py."

# --- protect main: changes go through PRs with passing CI (admins can still push) --
gh api -X PUT "repos/$REPO/branches/main/protection" --input - >/dev/null <<'EOF'
{"required_status_checks":{"strict":true,"contexts":["rust","python-rl"]},
 "enforce_admins":false,
 "required_pull_request_reviews":null,
 "restrictions":null}
EOF
echo "branch protection: main requires CI (rust, python-rl)"

echo
echo "Done: https://github.com/$REPO"
echo "Give another account push access: gh api -X PUT repos/$REPO/collaborators/<username> -f permission=push"
