#!/bin/bash
# Run one model in its vendor's harness on a task folder, with a spend cap and a stall monitor.
# usage: scripts/run_vendor.sh <gpt|gemini|fable> <tasks_dir> <job_name> <spend_cap_usd> [concurrency]
#   gpt    -> Codex      + openai/gpt-6.2-astra  (OpenAI Responses API via OpenRouter)
#   gemini -> Gemini CLI + google/gemini-4-neon  (Google generateContent API via OpenRouter; provider named "gemini" because Harbor rejects "openrouter" for Gemini CLI)
#   fable  -> Claude Code + anthropic/claude-fable-5.2 (Anthropic Messages API via OpenRouter)
set -u
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"; set -a; . ./.env; set +a
WHO=$1; TASKS=$2; JOB=$3; CAP=$4; N=${5:-1}   # one trial at a time by default (several at once hit OpenRouter rate limits)
W="$PWD/scripts"
case $WHO in
  gpt)    ARGS=(-a codex       -m openrouter/openai/gpt-6.2-astra     --base-url https://openrouter.ai/api/v1 --api-format openai_responses) ;;
  gemini) ARGS=(-a gemini-cli  -m gemini/google/gemini-4-neon         --base-url https://openrouter.ai/api    --api-format google_generate_content) ;;
  fable)  ARGS=(-a claude-code -m openrouter/anthropic/claude-fable-5.2 --base-url https://openrouter.ai/api  --api-format anthropic_messages --ak max_budget_usd=20) ;;
  *) echo "unknown model $WHO"; exit 2 ;;
esac
PAT=$(ls "$TASKS" | sed 's/-synthetic.*//' | paste -sd'|' -)
harbor run -p "$TASKS" "${ARGS[@]}" --api-key-name OPENROUTER_API_KEY --effort high -o jobs --job-name "$JOB" -n "$N" -y -q &
sleep 10
"$W/spend_watch.sh" "$PWD/.env" "$CAP" "$JOB" > "jobs/$JOB.spend.log" 2>&1 &
"$W/stall_watch.sh" "$JOB" "$PAT" > "jobs/$JOB.stall.log" 2>&1 &
wait
