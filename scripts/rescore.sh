#!/bin/bash
# Re-score saved agent outputs against rebuilt tasks (no API calls).
#   scripts/rescore.sh fable                 # all parts the agent has outputs for
#   scripts/rescore.sh gpt62astra-codex bellcrank
# Needs the tasks built first (scripts/build_tasks.sh). Scores go to rescore/<agent>/<part>/score.json.
set -euo pipefail
cd "$(dirname "$0")/.."
AGENT=$1; shift
parts="${*:-$(ls agent_outputs/$AGENT | grep -v '^_')}"
for p in $parts; do
  case $p in phys_*) t=tasks_physical ;; *) t=tasks_gen10 ;; esac
  task="$t/$p-synthetic-s0-infer"
  [ -d "$task" ] || { echo "missing $task: run scripts/build_tasks.sh $p"; continue; }
  out="rescore/$AGENT/$p"; mkdir -p "$out"
  echo "== $AGENT / $p"
  .venv/bin/mendcad verify --hidden "$task/tests/hidden" --output "agent_outputs/$AGENT/$p" --logs "$out"
  python3 -c "import json,sys;s=json.load(open('$out/score.json'));print({k:s.get(k) for k in ('restore','reinforce','load_inference')})" 2>/dev/null || true
done
