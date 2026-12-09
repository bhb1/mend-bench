#!/bin/bash
# Backstop: stop the Harbor job if OpenRouter spend since start exceeds a cap (USD).
# usage: spend_watch.sh <env_file> <cap_usd> <job_name>
set -u
set -a; . "$1"; set +a
CAP="$2"; JOB="$3"
usage() {
  curl -s https://openrouter.ai/api/v1/key -H "Authorization: Bearer $OPENROUTER_API_KEY" |
    python3 -c "import json,sys; print(json.load(sys.stdin)['data']['usage'])"
}
rescue() {  # copy agent outputs out of running trial containers before anything is stopped
  R="$(cd "$(dirname "$0")/.." && pwd)/jobs/rescued"; mkdir -p "$R"
  for C in $(docker ps --format '{{.Names}}' | grep env-main); do
    mkdir -p "$R/$C" && docker cp "$C:/app/output/." "$R/$C/" >/dev/null 2>&1 && echo "rescued outputs of $C -> $R/$C"
  done
}
START=$(usage)
echo "start usage: $START  cap: $CAP"
while pgrep -f "job-name $JOB" > /dev/null; do
  sleep 60
  NOW=$(usage) || continue
  SPENT=$(python3 -c "print(round($NOW - $START, 2))")
  echo "$(date +%H:%M:%S) spent since start: \$$SPENT"
  if python3 -c "import sys; sys.exit(0 if $NOW - $START > $CAP else 1)"; then
    echo "CAP EXCEEDED: stopping job $JOB"
    rescue
    pkill -INT -f "job-name $JOB"; sleep 20; pkill -f "job-name $JOB"
    docker ps --filter "name=l_bracket" -q | xargs -r docker stop
    exit 1
  fi
done
END=$(usage) && echo "job finished; final spend: \$$(python3 -c "print(round($END - $START, 2))")" || echo "job finished; final balance check failed (check the key's usage manually)"
